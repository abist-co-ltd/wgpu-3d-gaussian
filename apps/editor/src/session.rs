//! Owns one COLMAP training run, including optimizer, sampler, and monitoring state.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use glam::Vec3;
use rand::{SeedableRng, rngs::StdRng};

use crate::config::TrainingRunConfig;
use backend::renderer::types::SceneUniform;
use backend::{
    renderer::TileRenderer,
    training::{ColorTrainer, ColorTrainingDataset, TrainingBackend, TrainingDensificationConfig},
};
use dataset::colmap::{ColmapImageScene, load_colmap_image_scene};
use engine::gpu::GpuContext;
use splat::io::ply::save_gaussians_ply;

pub struct Session {
    pub monitor: crate::monitor::Monitor,
    pub sample_interval: u32,
    pub backend: TrainingBackend,
    pub trainer: ColorTrainer,
    pub scenes: Vec<SceneUniform>,
    pub scene_extent: f32,
    pub total_steps: u32,
    pub size: glam::UVec2,
    pub count: usize,
    pub step: u32,
    pub loss: Option<f32>,
    config: TrainingRunConfig,
    densification: TrainingDensificationConfig,
    rng: StdRng,
}
impl Session {
    pub async fn new(
        gpu: &GpuContext,
        dataset_directory: &Path,
        config: TrainingRunConfig,
    ) -> Result<Self> {
        config.validate()?;
        let training_scene =
            load_colmap_image_scene(dataset_directory, config.colmap_load_options())?;

        let ColmapImageScene {
            initial_gaussians,
            views,
        } = training_scene;
        let dataset =
            ColorTrainingDataset::from_image_views(views, u32::try_from(initial_gaussians.len())?)?;

        let size = dataset.target_size();

        let first_scene = *dataset
            .views()
            .first()
            .context("COLMAP dataset contains no views")?
            .scene();

        // Use 1.1 times the largest camera-center distance from their mean as the densification scene extent.
        let scene_extent = compute_scene_extent(&dataset)?;

        let initial_gaussian_count = initial_gaussians.len();

        ensure!(
            initial_gaussian_count > 0,
            "COLMAP scene contains no initial Gaussians",
        );

        let gaussian_count = u32::try_from(initial_gaussian_count)?;

        let capacity = TileRenderer::practical_capacity(gaussian_count)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &initial_gaussians,
                first_scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let training_config = config.color_training;

        let densification_config = config.densification_config(scene_extent)?;

        let scenes = dataset.views().iter().map(|v| *v.scene()).collect();

        let trainer = ColorTrainer::from_dataset_with_cache(
            &gpu,
            dataset,
            training_config,
            config.image_cache,
        )?;

        let rng = StdRng::seed_from_u64(config.seed);

        Ok(Self {
            monitor: Default::default(),
            sample_interval: 100,
            scene_extent,
            total_steps: config.steps,
            backend: renderer,
            trainer,
            scenes,
            size,
            count: initial_gaussian_count,
            step: 0,
            loss: None,
            config,
            densification: densification_config,
            rng,
        })
    }
    /// Completes one optimizer/population update; callers decide when to pause.
    pub async fn advance(&mut self, gpu: &GpuContext) -> Result<bool> {
        ensure!(self.step < self.total_steps, "Training already completed");
        let start = std::time::Instant::now();
        let result = self
            .trainer
            .step_with_densification_observing_loss(
                gpu,
                &mut self.backend,
                self.densification,
                &mut self.rng,
                !self.config.no_debug_readback,
            )
            .await?;
        self.step = u32::try_from(result.training.step)? + 1;
        if let Some(loss) = result.training.loss {
            ensure!(loss.is_finite(), "Non-finite loss");
        }
        self.loss = result.training.loss;
        let event = result.densification.is_some() || result.opacity_reset_count.is_some();
        if let Some(d) = result.densification {
            self.count = d.new_count;
            self.monitor.event(
                self.step,
                format!(
                    "{} → {}; clone {}, split parents {}, children {}, prune {}",
                    d.previous_count,
                    d.new_count,
                    d.clone_count,
                    d.split_parent_count,
                    d.split_child_count,
                    d.pruned_count
                ),
            );
        }
        if let Some(count) = result.opacity_reset_count {
            self.monitor
                .event(self.step, format!("Opacity reset: {count}"));
        }
        self.monitor.record(
            self.step,
            self.count,
            result.training.loss,
            start.elapsed().as_secs_f64(),
            self.sample_interval,
            event,
            self.step >= self.total_steps,
        );
        Ok(self.step >= self.config.steps)
    }
    pub fn loss_observation_enabled(&self) -> bool {
        !self.config.no_debug_readback
    }

    pub fn learning_rates(&self) -> backend::training::ColorTrainingConfig {
        self.config
            .color_training
            .resolved_for_step(self.step.saturating_sub(1))
    }
    /// Exports model parameters only; PLY is not a resumable optimizer checkpoint.
    pub async fn save(&self, gpu: &GpuContext, path: &Path) -> Result<()> {
        ensure!(!path.as_os_str().is_empty(), "Choose an output PLY path");
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let gaussians = self.backend.renderer.readback_gaussians(gpu).await?;
        save_gaussians_ply(path, &gaussians)?;
        Ok(())
    }
}
fn compute_scene_extent(dataset: &ColorTrainingDataset) -> Result<f32> {
    ensure!(
        !dataset.is_empty(),
        "cannot compute scene extent from an empty training dataset",
    );

    let camera_positions = dataset
        .views()
        .iter()
        .map(|view| Vec3::from_array(view.scene().view_pos))
        .collect::<Vec<_>>();

    let camera_count = camera_positions.len() as f32;

    let center = camera_positions
        .iter()
        .copied()
        .fold(Vec3::ZERO, |sum, position| sum + position)
        / camera_count;

    let max_distance = camera_positions
        .iter()
        .map(|position| position.distance(center))
        .fold(0.0_f32, f32::max);

    let scene_extent = (max_distance * 1.1).max(1e-6);

    ensure!(
        scene_extent.is_finite() && scene_extent > 0.0,
        "computed invalid scene extent: {scene_extent}",
    );

    Ok(scene_extent)
}
