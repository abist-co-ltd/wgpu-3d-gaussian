//! Defaults and validated run settings for COLMAP training.

use anyhow::{Result, ensure};
use backend::training::{
    ColorTrainingConfig, DensificationSchedule, PositionLearningRateSchedule,
    TrainingDensificationConfig,
};
use dataset::colmap::ColmapTrainingSceneLoadOptions;

/// CLI-adjustable settings. Defaults preserve the original fixed training run.
#[derive(Clone, Copy, Debug)]
pub(crate) struct TrainingRunConfig {
    pub(crate) steps: u32,
    pub(crate) log_interval: u32,
    pub(crate) no_debug_readback: bool,
    pub(crate) seed: u64,
    pub(crate) image_cache: backend::training::ImageCacheConfig,
    pub(crate) max_views: Option<usize>,
    pub(crate) resolution_scale: f64,
    pub(crate) color_training: ColorTrainingConfig,
    pub(crate) densification: DensificationOptions,
}

/// Densification thresholds without the scene extent, which is data-dependent.
#[derive(Clone, Copy, Debug)]
pub(crate) struct DensificationOptions {
    pub(crate) schedule: DensificationSchedule,
    pub(crate) gradient_threshold: f32,
    pub(crate) percent_dense: f32,
    pub(crate) min_opacity: f32,
    pub(crate) split_count: usize,
    pub(crate) opacity_reset_max: f32,
}

impl Default for TrainingRunConfig {
    fn default() -> Self {
        Self {
            steps: 30_000,
            log_interval: 100,
            no_debug_readback: false,
            seed: 42,
            max_views: None,
            resolution_scale: 1.0,
            image_cache: Default::default(),
            color_training: ColorTrainingConfig::new(0.0025)
                .with_opacity_learning_rate(0.05)
                .with_position_learning_rate_schedule(PositionLearningRateSchedule::new(
                    0.00016, 0.0000016, 30_000,
                ))
                .with_scale_learning_rate(0.005)
                .with_rotation_learning_rate(0.001),
            densification: DensificationOptions {
                schedule: DensificationSchedule::default(),
                gradient_threshold: 0.0002,
                percent_dense: 0.01,
                min_opacity: 0.005,
                split_count: 2,
                opacity_reset_max: 0.01,
            },
        }
    }
}

impl TrainingRunConfig {
    /// Validates CLI values before accessing the dataset or initializing a GPU.
    pub(crate) fn validate(self) -> Result<Self> {
        ensure!(self.steps > 0, "--steps must be greater than zero");
        ensure!(
            self.log_interval > 0,
            "--log-interval must be greater than zero"
        );
        if let Some(max_views) = self.max_views {
            ensure!(max_views > 0, "--max-views must be greater than zero");
        }
        ensure!(
            self.resolution_scale.is_finite() && self.resolution_scale > 0.0,
            "--resolution-scale must be finite and positive",
        );
        self.image_cache.validate()?;
        self.color_training.validate()?;
        // The scene extent is loaded later; use a positive placeholder only for
        // the backend's existing validation of the CLI-controlled thresholds.
        self.densification_config(1.0)?;
        Ok(self)
    }

    /// Shares COLMAP loading settings between the CLI and Editor.
    pub(crate) fn colmap_load_options(&self) -> ColmapTrainingSceneLoadOptions {
        ColmapTrainingSceneLoadOptions {
            max_views: self.max_views,
            resolution_scale: self.resolution_scale,
            ..Default::default()
        }
    }

    /// Resolves the scene-dependent training config without changing other options.
    pub(crate) fn densification_config(
        &self,
        scene_extent: f32,
    ) -> Result<TrainingDensificationConfig> {
        TrainingDensificationConfig {
            schedule: self.densification.schedule,
            gradient_threshold: self.densification.gradient_threshold,
            percent_dense: self.densification.percent_dense,
            scene_extent,
            min_opacity: self.densification.min_opacity,
            split_count: self.densification.split_count,
            opacity_reset_max: self.densification.opacity_reset_max,
        }
        .validate()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colmap_load_options_match_training_settings() {
        let mut config = TrainingRunConfig::default();
        config.max_views = Some(8);
        config.resolution_scale = 0.5;

        let options = config.colmap_load_options();
        assert_eq!(options.max_views, Some(8));
        assert_eq!(options.resolution_scale, 0.5);
    }
}
