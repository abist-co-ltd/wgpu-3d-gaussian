use anyhow::{Context, Result, ensure};
use engine::gpu::{GpuBuffer, GpuContext};
use rand::Rng;

use crate::renderer::kernels::TileKernels;
use crate::training::{
    CloneResult, DensifyAndPruneResult, GpuDensificationStats, PruneResult, SplitResult,
    TrainingState, build_cloned_training_state, build_densification_plan,
    build_densified_training_state, build_pruned_training_state, build_split_training_state,
    reset_opacity_training_state, select_clone_candidates, select_prune_candidates,
    select_split_candidates,
};

use splat::model::Gaussian3d;

use super::{TrainingBackend, resources::TrainingResources};

impl TrainingBackend {
    /// Replaces parameters, moments, and population-dependent scratch together.
    ///
    /// Allocates all replacement buffers before committing them, then rebuilds bindings.
    /// Pair capacity is retained; empty or inconsistent states are rejected.
    pub fn replace_population(&mut self, gpu: &GpuContext, state: &TrainingState) -> Result<()> {
        let gaussian_count = state.gaussians.len();
        let gaussian_count_u32 = u32::try_from(gaussian_count)?;
        ensure!(gaussian_count > 0, "Gaussian population must not be empty");

        // No live buffers change if either renderer or training allocation fails.
        let prepared_renderer = crate::renderer::resources::TileResources::prepare_population(
            gpu,
            &state.gaussians,
            &state.sh_dc,
            self.renderer.resources.capacity.max_pairs,
        )?;
        let prepared_training = TrainingResources::prepare_population(gpu, state)?;
        self.renderer.resources.commit_population(prepared_renderer);
        self.resources.commit_population(prepared_training);

        // Rebuild bindings because they retain references to the replaced physical buffers.
        let kernels =
            TileKernels::new(gpu, &self.renderer.resources, self.renderer.surface_format)?;
        self.renderer.kernels = kernels;
        self.kernels =
            super::kernels::TrainingKernels::new(gpu, &self.renderer.resources, &self.resources)?;
        self.renderer.gaussian_count = gaussian_count_u32;
        Ok(())
    }

    /// Applies clone, split, and prune decisions from one GPU snapshot.
    ///
    /// Uses the thresholds and split count in `config`; scheduling and opacity reset are
    /// handled by `ColorTrainer`. With no candidates, preserves buffers, statistics, and RNG state.
    pub async fn densify_and_prune<R: Rng + ?Sized>(
        &mut self,
        gpu: &GpuContext,
        config: super::TrainingDensificationConfig,
        rng: &mut R,
    ) -> Result<DensifyAndPruneResult> {
        let super::TrainingDensificationConfig {
            gradient_threshold,
            percent_dense,
            scene_extent,
            min_opacity,
            split_count,
            ..
        } = config;
        ensure!(split_count >= 2, "split requires at least two children",);

        // Candidate selection and reconstruction must use the same GPU snapshot.
        let state = self.read_training_state(gpu).await?;

        let previous_count = state.gaussians.len();

        let plan = build_densification_plan(
            &state.gaussians,
            &state.densification_stats,
            gradient_threshold,
            percent_dense,
            scene_extent,
            min_opacity,
        )?;

        let clone_count = plan.clone_ids.len();

        let split_parent_count = plan.split_ids.len();

        let split_child_count = split_parent_count
            .checked_mul(split_count)
            .context("split child count overflow")?;

        let pruned_count = plan.prune_ids.len();

        // No mutation means no buffer replacement, statistics reset, or random sampling.
        if clone_count == 0 && split_parent_count == 0 && pruned_count == 0 {
            return Ok(DensifyAndPruneResult {
                plan,
                previous_count,
                clone_count,
                split_parent_count,
                split_child_count,
                pruned_count,
                new_count: previous_count,
            });
        }

        let densified_state =
            build_densified_training_state(state.as_ref(), &plan, split_count, rng)?;

        let new_count = densified_state.gaussians.len();

        self.replace_population(gpu, &densified_state)?;

        Ok(DensifyAndPruneResult {
            plan,
            previous_count,
            clone_count,
            split_parent_count,
            split_child_count,
            pruned_count,
            new_count,
        })
    }

    /// Splits candidates selected from the same snapshot as their parent parameters.
    ///
    /// An empty candidate set does not consume random samples or replace resources.
    pub async fn split_candidates<R: Rng + ?Sized>(
        &mut self,
        gpu: &GpuContext,
        gradient_threshold: f32,
        percent_dense: f32,
        scene_extent: f32,
        split_count: usize,
        rng: &mut R,
    ) -> Result<SplitResult> {
        ensure!(split_count >= 2, "split requires at least two children",);

        // Use one snapshot for candidate IDs and parent parameters.
        let state = self.read_training_state(gpu).await?;

        let previous_count = state.gaussians.len();

        let candidate_ids = select_split_candidates(
            &state.gaussians,
            &state.densification_stats,
            gradient_threshold,
            percent_dense,
            scene_extent,
        )?;

        let split_parent_count = candidate_ids.len();

        // An empty candidate set must preserve both state and RNG position.
        if candidate_ids.is_empty() {
            return Ok(SplitResult {
                candidate_ids,
                previous_count,
                split_parent_count: 0,
                child_count: 0,
                new_count: previous_count,
            });
        }

        let child_count = split_parent_count
            .checked_mul(split_count)
            .context("split child count overflow")?;

        let split_state =
            build_split_training_state(state.as_ref(), &candidate_ids, split_count, rng)?;

        let new_count = split_state.gaussians.len();

        self.replace_population(gpu, &split_state)?;

        Ok(SplitResult {
            candidate_ids,
            previous_count,
            split_parent_count,
            child_count,
            new_count,
        })
    }

    /// Caps sigmoid opacity and clears all opacity moments without replacing the population.
    ///
    /// Other optimizer moments and densification observations are preserved.
    pub async fn reset_opacity(&mut self, gpu: &GpuContext, max_opacity: f32) -> Result<usize> {
        let mut state = self.read_training_state(gpu).await?;

        let reset_count = reset_opacity_training_state(&mut state, max_opacity)?;

        // Opacity reset leaves population size unchanged; upload only the affected buffers.
        self.renderer.resources.gaussians.write(&state.gaussians)?;

        self.resources
            .opacity_adam_first_moment
            .write(&state.opacity_adam_first_moment)?;

        self.resources
            .opacity_adam_second_moment
            .write(&state.opacity_adam_second_moment)?;

        Ok(reset_count)
    }

    /// Reads parameters, moments, and observations from copies recorded in one submission.
    ///
    /// Waits for completion; the returned CPU snapshot owns its data.
    pub async fn read_training_state(&self, gpu: &GpuContext) -> Result<TrainingState> {
        let count = usize::try_from(self.renderer.gaussian_count)?;

        let gaussians = gpu
            .buffer("training state gaussians readback")
            .readback_for::<Gaussian3d>(count)?;

        let sh_dc = gpu
            .buffer("training state SH DC readback")
            .readback_for::<[f32; 4]>(count)?;

        let color_m = gpu
            .buffer("training state color Adam m readback")
            .readback_for::<[f32; 4]>(count)?;

        let color_v = gpu
            .buffer("training state color Adam v readback")
            .readback_for::<[f32; 4]>(count)?;

        let opacity_m = gpu
            .buffer("training state opacity Adam m readback")
            .readback_for::<f32>(count)?;

        let opacity_v = gpu
            .buffer("training state opacity Adam v readback")
            .readback_for::<f32>(count)?;

        let position_m = gpu
            .buffer("training state position Adam m readback")
            .readback_for::<[f32; 4]>(count)?;

        let position_v = gpu
            .buffer("training state position Adam v readback")
            .readback_for::<[f32; 4]>(count)?;

        let scale_m = gpu
            .buffer("training state scale Adam m readback")
            .readback_for::<[f32; 4]>(count)?;

        let scale_v = gpu
            .buffer("training state scale Adam v readback")
            .readback_for::<[f32; 4]>(count)?;

        let rotation_m = gpu
            .buffer("training state rotation Adam m readback")
            .readback_for::<[f32; 4]>(count)?;

        let rotation_v = gpu
            .buffer("training state rotation Adam v readback")
            .readback_for::<[f32; 4]>(count)?;

        let densification_stats = gpu
            .buffer("training state densification stats readback")
            .readback_for::<GpuDensificationStats>(count)?;

        // Copy all state in one submission so parameters and optimizer moments belong to one snapshot.
        {
            let mut encoder = gpu.create_command_encoder("read 3dgs training state");

            record_buffer_readback::<Gaussian3d>(
                &mut encoder,
                &self.renderer.resources.gaussians,
                &gaussians,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.renderer.resources.sh_dc,
                &sh_dc,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.color_adam_first_moment,
                &color_m,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.color_adam_second_moment,
                &color_v,
                count,
            )?;

            record_buffer_readback::<f32>(
                &mut encoder,
                &self.resources.opacity_adam_first_moment,
                &opacity_m,
                count,
            )?;

            record_buffer_readback::<f32>(
                &mut encoder,
                &self.resources.opacity_adam_second_moment,
                &opacity_v,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.position_adam_first_moment,
                &position_m,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.position_adam_second_moment,
                &position_v,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.scale_adam_first_moment,
                &scale_m,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.scale_adam_second_moment,
                &scale_v,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.rotation_adam_first_moment,
                &rotation_m,
                count,
            )?;

            record_buffer_readback::<[f32; 4]>(
                &mut encoder,
                &self.resources.rotation_adam_second_moment,
                &rotation_v,
                count,
            )?;

            record_buffer_readback::<GpuDensificationStats>(
                &mut encoder,
                &self.resources.densification_stats,
                &densification_stats,
                count,
            )?;

            gpu.queue().submit(Some(encoder.finish()));
        }

        let state = TrainingState {
            gaussians: gaussians.read::<Gaussian3d>(gpu).await?,

            sh_dc: sh_dc.read::<[f32; 4]>(gpu).await?,

            color_adam_first_moment: color_m.read::<[f32; 4]>(gpu).await?,

            color_adam_second_moment: color_v.read::<[f32; 4]>(gpu).await?,

            opacity_adam_first_moment: opacity_m.read::<f32>(gpu).await?,

            opacity_adam_second_moment: opacity_v.read::<f32>(gpu).await?,

            position_adam_first_moment: position_m.read::<[f32; 4]>(gpu).await?,

            position_adam_second_moment: position_v.read::<[f32; 4]>(gpu).await?,

            scale_adam_first_moment: scale_m.read::<[f32; 4]>(gpu).await?,

            scale_adam_second_moment: scale_v.read::<[f32; 4]>(gpu).await?,

            rotation_adam_first_moment: rotation_m.read::<[f32; 4]>(gpu).await?,

            rotation_adam_second_moment: rotation_v.read::<[f32; 4]>(gpu).await?,

            densification_stats: densification_stats
                .read::<GpuDensificationStats>(gpu)
                .await?,
        };
        Ok(state)
    }

    /// Appends selected clones with zero moments and resets the observation cycle.
    ///
    /// An empty candidate set leaves GPU state untouched.
    pub async fn clone_densification_candidates(
        &mut self,
        gpu: &GpuContext,
        gradient_threshold: f32,
        percent_dense: f32,
        scene_extent: f32,
    ) -> Result<CloneResult> {
        // Candidate IDs and clone source parameters must refer to the same snapshot.
        let state = self.read_training_state(gpu).await?;

        let previous_count = state.gaussians.len();

        let candidate_ids = select_clone_candidates(
            &state.gaussians,
            &state.densification_stats,
            gradient_threshold,
            percent_dense,
            scene_extent,
        )?;

        let cloned_count = candidate_ids.len();

        // Do not replace GPU resources when there are no clone candidates.
        if candidate_ids.is_empty() {
            return Ok(CloneResult {
                candidate_ids,
                previous_count,
                cloned_count: 0,
                new_count: previous_count,
            });
        }

        let cloned_state = build_cloned_training_state(state.as_ref(), &candidate_ids)?;

        let new_count = cloned_state.gaussians.len();

        self.replace_population(gpu, &cloned_state)?;

        Ok(CloneResult {
            candidate_ids,
            previous_count,
            cloned_count,
            new_count,
        })
    }

    /// Removes low-opacity Gaussians while retaining survivor order and optimizer history.
    ///
    /// Rejects an empty resulting population before replacing resources.
    pub async fn prune_candidates(
        &mut self,
        gpu: &GpuContext,
        min_opacity: f32,
    ) -> Result<PruneResult> {
        // Pruning decisions and reconstruction must refer to the same snapshot.
        let state = self.read_training_state(gpu).await?;

        let previous_count = state.gaussians.len();

        let candidate_ids = select_prune_candidates(&state.gaussians, min_opacity)?;

        let pruned_count = candidate_ids.len();

        // An empty pruning set must preserve existing GPU resources.
        if candidate_ids.is_empty() {
            return Ok(PruneResult {
                candidate_ids,
                previous_count,
                pruned_count: 0,
                new_count: previous_count,
            });
        }

        // Validate the new state, including nonempty population, before replacing buffers.
        let pruned_state = build_pruned_training_state(state.as_ref(), &candidate_ids)?;

        let new_count = pruned_state.gaussians.len();

        self.replace_population(gpu, &pruned_state)?;

        Ok(PruneResult {
            candidate_ids,
            previous_count,
            pruned_count,
            new_count,
        })
    }
}

fn record_buffer_readback<T: bytemuck::Pod>(
    encoder: &mut wgpu::CommandEncoder,
    source: &GpuBuffer,
    readback: &GpuBuffer,
    count: usize,
) -> Result<()> {
    let byte_size = std::mem::size_of::<T>()
        .checked_mul(count)
        .context("readback byte size overflow")?;
    let byte_size = u64::try_from(byte_size)?;

    encoder.copy_buffer_to_buffer(source.raw(), 0, readback.raw(), 0, byte_size);

    Ok(())
}
