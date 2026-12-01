use super::{kernels::TrainingKernels, resources::TrainingResources};
use anyhow::{Context, Result, ensure};
use engine::gpu::{GpuBuffer, GpuContext};
use std::mem::size_of;

use crate::{
    renderer::types::{SceneUniform, TotalPairs},
    training::{
        ColorTrainingConfig, GpuAdamParams, GpuColorTarget, GpuColorTrainingStats,
        GpuImageLossParams,
    },
};

use crate::renderer::{TileRenderer, execution};

/// Owns rendering state and coordinates training updates.
pub struct TrainingBackend {
    pub renderer: TileRenderer,
    pub(crate) resources: TrainingResources,
    pub(crate) kernels: TrainingKernels,
    pair_count_readback: GpuBuffer,
}

const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPSILON: f32 = 1e-8;

impl TrainingBackend {
    /// Logical resource sizes, excluding driver overhead and transient allocations.
    pub fn tracked_memory(&self) -> (u64, u64) {
        let buffers = [
            &self.pair_count_readback,
            &self.resources.color_training_stats,
            &self.resources.loss_partials,
            &self.resources.zero_color_training_stats,
            &self.resources.color_adam_params,
            &self.resources.color_adam_first_moment,
            &self.resources.color_adam_second_moment,
            &self.resources.opacity_adam_params,
            &self.resources.opacity_adam_first_moment,
            &self.resources.opacity_adam_second_moment,
            &self.resources.position_adam_params,
            &self.resources.position_adam_first_moment,
            &self.resources.position_adam_second_moment,
            &self.resources.scale_adam_params,
            &self.resources.scale_adam_first_moment,
            &self.resources.scale_adam_second_moment,
            &self.resources.rotation_adam_params,
            &self.resources.rotation_adam_first_moment,
            &self.resources.rotation_adam_second_moment,
            &self.resources.densification_stats_params,
            &self.resources.densification_stats,
            &self.resources.image_loss_params,
            &self.resources.ssim_horizontal_moments,
            &self.resources.ssim_backward_coefficients,
            &self.resources.ssim_backward_horizontal,
        ];
        let mut total = 0u64;
        let mut largest = 0u64;
        for buffer in buffers.into_iter() {
            total += buffer.size();
            if buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
                largest = largest.max(buffer.size());
            }
        }
        (total, largest)
    }

    /// Attaches zero-initialized optimizer moments and loss resources to an existing renderer.
    ///
    /// The renderer and training resources must use the same GPU context.
    pub fn new(gpu: &GpuContext, renderer: TileRenderer) -> Result<Self> {
        let resources = TrainingResources::new(
            gpu,
            renderer.resources.size,
            renderer.gaussian_count as usize,
        )?;
        let kernels = TrainingKernels::new(gpu, &renderer.resources, &resources)?;
        Ok(Self {
            renderer,
            resources,
            kernels,
            pair_count_readback: gpu
                .buffer("training pair count gate")
                .readback_for::<TotalPairs>(1)?,
        })
    }

    fn validate_training_config(config: ColorTrainingConfig) -> Result<()> {
        let learning_rates = [
            ("SH DC", config.sh_dc_learning_rate),
            ("opacity", config.opacity_learning_rate),
            ("position", config.position_learning_rate),
            ("scale", config.scale_learning_rate),
            ("rotation", config.rotation_learning_rate),
        ];

        for (name, learning_rate) in learning_rates {
            ensure!(
                learning_rate.is_finite(),
                "{name} learning rate must be finite",
            );

            ensure!(
                learning_rate >= 0.0,
                "{name} learning rate must be non-negative",
            );
        }

        ensure!(
            learning_rates
                .iter()
                .any(|(_, learning_rate)| { *learning_rate > 0.0 }),
            "at least one learning rate must be greater than zero",
        );

        Ok(())
    }

    fn update_training_params(&self, config: ColorTrainingConfig, adam_step: u32) -> Result<()> {
        let gaussian_count = self.renderer.gaussian_count;

        self.resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new(
                [
                    self.renderer.resources.size.x,
                    self.renderer.resources.size.y,
                ],
                config.lambda_dssim,
            ))?;

        self.resources.update_color_adam_params(GpuAdamParams::new(
            config.sh_dc_learning_rate,
            ADAM_BETA1,
            ADAM_BETA2,
            ADAM_EPSILON,
            adam_step,
            gaussian_count,
        ))?;

        self.resources
            .update_opacity_adam_params(GpuAdamParams::new(
                config.opacity_learning_rate,
                ADAM_BETA1,
                ADAM_BETA2,
                ADAM_EPSILON,
                adam_step,
                gaussian_count,
            ))?;

        self.resources
            .update_position_adam_params(GpuAdamParams::new(
                config.position_learning_rate,
                ADAM_BETA1,
                ADAM_BETA2,
                ADAM_EPSILON,
                adam_step,
                gaussian_count,
            ))?;

        self.resources.update_scale_adam_params(GpuAdamParams::new(
            config.scale_learning_rate,
            ADAM_BETA1,
            ADAM_BETA2,
            ADAM_EPSILON,
            adam_step,
            gaussian_count,
        ))?;

        self.resources
            .update_rotation_adam_params(GpuAdamParams::new(
                config.rotation_learning_rate,
                ADAM_BETA1,
                ADAM_BETA2,
                ADAM_EPSILON,
                adam_step,
                gaussian_count,
            ))?;

        Ok(())
    }

    /// Validates this view's pair counts and grows buffers before any model update.
    /// Returns whether capacity-dependent counters must be refreshed before rasterization.
    async fn ensure_current_pair_capacity(
        &mut self,
        gpu: &GpuContext,
        adam_step: u32,
    ) -> Result<bool> {
        // Count before any rasterization, gradient accumulation, or optimizer mutation.
        // This adds one host synchronization per step, but reuses the completed scan.
        let capacity_before = self.renderer.resources.capacity.max_pairs;
        let mut count_encoder = gpu.create_command_encoder("training pair count gate");
        execution::prepare_pair_counts(
            &mut count_encoder,
            &self.renderer.resources,
            &self.renderer.kernels,
            self.renderer.gaussian_count,
        );
        count_encoder.copy_buffer_to_buffer(
            self.renderer.resources.total_pairs.raw(),
            0,
            self.pair_count_readback.raw(),
            0,
            size_of::<TotalPairs>() as u64,
        );
        gpu.queue().submit(Some(count_encoder.finish()));
        let counts = self.pair_count_readback.read::<TotalPairs>(gpu).await?;
        let counts = counts.first().context("missing training pair counts")?;
        ensure!(
            counts.sort_pair_count == counts.raw_total_pairs.min(capacity_before)
                && counts.overflow == u32::from(counts.raw_total_pairs > capacity_before),
            "inconsistent training pair counts; optimizer update was not submitted"
        );
        let grew = self
            .renderer
            .grow_pair_capacity(gpu, counts.raw_total_pairs)?;
        if grew {
            eprintln!(
                "PAIR_CAPACITY_GROW step={adam_step} required={} before={capacity_before} after={} update_pending=true",
                counts.raw_total_pairs, self.renderer.resources.capacity.max_pairs
            );
        }

        Ok(grew)
    }

    /// Submits the same optimizer work with optional loss readback.
    pub(crate) async fn execute_color_training_step_observing_loss(
        &mut self,
        gpu: &GpuContext,
        mut scene: SceneUniform,
        target: &GpuColorTarget,
        config: ColorTrainingConfig,
        adam_step: u32,
        loss_readback: &GpuBuffer,
        observe_loss: bool,
    ) -> Result<()> {
        // Apply completed capacity feedback before constructing bindings for this step.
        self.renderer.process_pending_pair_readback(gpu)?;

        ensure!(
            target.size() == self.renderer.resources.size,
            "color target size {:?} does not match renderer size {:?}",
            target.size(),
            self.renderer.resources.size,
        );

        Self::validate_training_config(config)?;

        scene.gaussian_count = self.renderer.gaussian_count;
        scene.screen_size = [
            self.renderer.resources.size.x,
            self.renderer.resources.size.y,
        ];

        self.renderer.resources.update_scene(&scene)?;
        self.update_training_params(config, adam_step)?;

        let grew = self.ensure_current_pair_capacity(gpu, adam_step).await?;

        // Build bindings after the capacity gate, which may replace renderer buffers.
        let l1_loss_bind_group = self.kernels.l1_loss_bind_group(
            gpu,
            &self.renderer.resources,
            &self.resources,
            target.texture(),
        )?;

        let ssim_horizontal_bind_group = self.kernels.ssim_horizontal_bind_group(
            gpu,
            &self.renderer.resources,
            &self.resources,
            target.texture(),
        )?;

        let dssim_loss_separable_bind_group = self
            .kernels
            .dssim_loss_separable_bind_group(gpu, &self.resources)?;

        let ssim_backward_coefficients_bind_group = self
            .kernels
            .ssim_backward_coefficients_bind_group(gpu, &self.resources)?;

        let ssim_backward_blur_horizontal_bind_group = self
            .kernels
            .ssim_backward_blur_horizontal_bind_group(gpu, &self.resources)?;

        let dssim_backward_separable_bind_group =
            self.kernels.dssim_backward_separable_bind_group(
                gpu,
                &self.renderer.resources,
                &self.resources,
                target.texture(),
            )?;

        let image_loss_bind_groups = crate::training::execution::ImageLossBindGroups {
            l1: &l1_loss_bind_group,

            ssim_horizontal: &ssim_horizontal_bind_group,

            dssim_loss_separable: &dssim_loss_separable_bind_group,

            ssim_backward_coefficients: &ssim_backward_coefficients_bind_group,

            ssim_backward_blur_horizontal: &ssim_backward_blur_horizontal_bind_group,

            dssim_backward_separable: &dssim_backward_separable_bind_group,
        };

        let mut encoder = gpu.create_command_encoder("tile-based 3DGS training step");
        if grew {
            execution::refresh_total_pairs(&mut encoder, &self.renderer.kernels);
        }
        execution::differentiable_forward_from_counts(
            &mut encoder,
            &self.renderer.resources,
            &self.renderer.kernels,
        );
        crate::training::execution::image_loss(
            &mut encoder,
            &self.renderer.resources,
            &self.resources,
            &self.kernels,
            &image_loss_bind_groups,
        )?;
        execution::backward(
            &mut encoder,
            &self.renderer.resources,
            &self.renderer.kernels,
            self.renderer.gaussian_count,
        )?;
        crate::training::execution::parameter_updates(
            &mut encoder,
            &self.kernels,
            self.renderer.gaussian_count,
            config,
        )?;
        if observe_loss {
            encoder.copy_buffer_to_buffer(
                self.resources.color_training_stats.raw(),
                0,
                loss_readback.raw(),
                0,
                size_of::<GpuColorTrainingStats>() as u64,
            );
        }
        gpu.queue().submit(Some(encoder.finish()));
        Ok(())
    }
}
