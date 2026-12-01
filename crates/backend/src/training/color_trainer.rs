use super::image_cache::{ImageCacheConfig, ImageLoadMode, TrainingImageCache};
use anyhow::{Context, Result, ensure};
use engine::gpu::{GpuBuffer, GpuContext};
use rand::Rng;
use splat::training::TrainingImage;

use super::TrainingBackend;
use crate::renderer::types::SceneUniform;

use super::{
    ColorTrainingDataset, ColorTrainingView, DensifyAndPruneResult, GpuColorTarget,
    GpuColorTrainingStats, TrainingDensificationConfig,
};

use glam::UVec2;

use super::loss::DEFAULT_LAMBDA_DSSIM;

/// Per-parameter learning rates and the weight of DSSIM in the image loss.
///
/// Zero disables a parameter update. At least one rate must be positive; rates must be
/// finite and nonnegative, and `lambda_dssim` must be in `[0, 1]`.
#[derive(Clone, Copy, Debug)]
pub struct ColorTrainingConfig {
    pub sh_dc_learning_rate: f32,
    pub opacity_learning_rate: f32,
    pub position_learning_rate: f32,
    pub scale_learning_rate: f32,
    pub rotation_learning_rate: f32,
    pub lambda_dssim: f32,
    pub position_learning_rate_schedule: Option<PositionLearningRateSchedule>,
}

/// A completed optimizer step and any population/reset actions triggered afterward.
#[derive(Debug)]
pub struct ScheduledColorTrainingStep<L = f32> {
    pub training: ColorTrainingStep<L>,

    pub densification: Option<DensifyAndPruneResult>,

    pub opacity_reset_count: Option<usize>,
}

impl ColorTrainingConfig {
    /// Enables SH DC updates only, with the default DSSIM weight; validation is deferred.
    pub const fn new(sh_dc_learning_rate: f32) -> Self {
        Self {
            sh_dc_learning_rate,
            opacity_learning_rate: 0.0,
            position_learning_rate: 0.0,
            scale_learning_rate: 0.0,
            rotation_learning_rate: 0.0,
            lambda_dssim: DEFAULT_LAMBDA_DSSIM,
            position_learning_rate_schedule: None,
        }
    }

    pub const fn with_opacity_learning_rate(mut self, learning_rate: f32) -> Self {
        self.opacity_learning_rate = learning_rate;

        self
    }

    /// Sets a constant position rate and removes any previously configured schedule.
    pub const fn with_position_learning_rate(mut self, learning_rate: f32) -> Self {
        self.position_learning_rate = learning_rate;

        self.position_learning_rate_schedule = None;

        self
    }

    pub const fn with_scale_learning_rate(mut self, learning_rate: f32) -> Self {
        self.scale_learning_rate = learning_rate;

        self
    }

    pub const fn with_rotation_learning_rate(mut self, learning_rate: f32) -> Self {
        self.rotation_learning_rate = learning_rate;

        self
    }

    /// Installs a position schedule and uses its initial rate as the base configuration value.
    pub const fn with_position_learning_rate_schedule(
        mut self,
        schedule: PositionLearningRateSchedule,
    ) -> Self {
        self.position_learning_rate = schedule.initial;

        self.position_learning_rate_schedule = Some(schedule);

        self
    }

    pub const fn with_lambda_dssim(mut self, lambda_dssim: f32) -> Self {
        self.lambda_dssim = lambda_dssim;
        self
    }

    /// Evaluates the position schedule at a zero-based step, or returns the constant rate.
    pub fn position_learning_rate_at(&self, step: u32) -> f32 {
        match self.position_learning_rate_schedule {
            Some(schedule) => schedule.learning_rate(step),
            None => self.position_learning_rate,
        }
    }

    /// Rejects invalid rates, an all-disabled configuration, or an invalid DSSIM weight/schedule.
    pub fn validate(self) -> Result<Self> {
        let learning_rates = [
            ("SH DC", self.sh_dc_learning_rate),
            ("opacity", self.opacity_learning_rate),
            ("position", self.position_learning_rate),
            ("scale", self.scale_learning_rate),
            ("rotation", self.rotation_learning_rate),
        ];

        for (name, learning_rate) in learning_rates {
            ensure!(
                learning_rate.is_finite(),
                "{name} learning rate must be finite"
            );

            ensure!(
                learning_rate >= 0.0,
                "{name} learning rate must not be negative"
            );
        }

        ensure!(
            learning_rates
                .iter()
                .any(|(_, learning_rate)| *learning_rate > 0.0),
            "at least one learning rate must be positive"
        );

        if let Some(schedule) = self.position_learning_rate_schedule {
            schedule.validate()?;
        }

        ensure!(
            self.lambda_dssim.is_finite() && (0.0..=1.0).contains(&self.lambda_dssim),
            "lambda_dssim must be finite and in [0, 1]",
        );

        Ok(self)
    }

    /// Resolves the zero-based position schedule into a constant-rate copy for one update.
    pub fn resolved_for_step(mut self, step: u32) -> Self {
        self.position_learning_rate = self.position_learning_rate_at(step);

        // Resolve the schedule into a step-local config without changing the stored base rates.
        self.position_learning_rate_schedule = None;

        self
    }
}

impl Default for ColorTrainingConfig {
    fn default() -> Self {
        Self {
            sh_dc_learning_rate: 1e-2,
            opacity_learning_rate: 0.0,
            position_learning_rate: 0.0,
            scale_learning_rate: 0.0,
            rotation_learning_rate: 0.0,
            lambda_dssim: DEFAULT_LAMBDA_DSSIM,
            position_learning_rate_schedule: None,
        }
    }
}

/// Log-linear decay between positive endpoints over zero-based completed steps.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PositionLearningRateSchedule {
    pub initial: f32,
    pub final_: f32,
    pub max_steps: u32,
}

impl PositionLearningRateSchedule {
    /// Stores endpoints and duration; call `validate` before evaluating unchecked inputs.
    pub const fn new(initial: f32, final_: f32, max_steps: u32) -> Self {
        Self {
            initial,
            final_,
            max_steps,
        }
    }

    /// Interpolates in log space and clamps steps beyond `max_steps` to the final rate.
    ///
    /// The schedule must have passed validation.
    pub fn learning_rate(&self, step: u32) -> f32 {
        let step = step.min(self.max_steps);

        let t = step as f32 / self.max_steps as f32;

        (self.initial.ln() * (1.0 - t) + self.final_.ln() * t).exp()
    }

    /// Requires finite positive endpoints and a nonzero duration.
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.initial.is_finite() && self.initial > 0.0,
            "position initial learning rate \
             must be finite and positive",
        );

        ensure!(
            self.final_.is_finite() && self.final_ > 0.0,
            "position final learning rate \
             must be finite and positive",
        );

        ensure!(
            self.max_steps > 0,
            "position learning-rate schedule \
             max_steps must be greater than zero",
        );

        Ok(self)
    }
}

/// Loss and view index for one completed update; loss is evaluated before that update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorTrainingStep<L = f32> {
    /// Zero-based training step.
    pub step: u64,

    pub view_index: usize,

    /// Loss evaluated before the parameter update of this step.
    pub loss: L,
}

/// Coordinates sequential training steps and delegates image residency to its cache.
///
/// The backend owns parameters and moments. Views are visited sequentially and share
/// those parameters; successful steps advance the cursor after loss readback.
pub struct ColorTrainer {
    config: ColorTrainingConfig,

    views: Vec<SceneUniform>,
    image_cache: TrainingImageCache,
    target_size: UVec2,

    loss_readback: GpuBuffer,

    completed_steps: u64,
    next_view_index: usize,
}

impl ColorTrainer {
    /// Uploaded target images and the persistent loss readback buffer.
    pub fn tracked_memory(&self) -> u64 {
        self.image_cache.tracked_memory() + self.loss_readback.size()
    }

    pub fn image_cache_stats(&self) -> dataset::image_cache::ImageCacheStats {
        self.image_cache.stats()
    }

    /// Validates equal-size inputs and starts bounded background decoding.
    pub fn new(
        gpu: &GpuContext,
        views: Vec<ColorTrainingView>,
        config: ColorTrainingConfig,
    ) -> Result<Self> {
        let dataset = ColorTrainingDataset::new(views)?;

        Self::from_dataset(gpu, dataset, config)
    }

    /// Consumes validated inputs, preserving view order and using default cache limits.
    pub fn from_dataset(
        gpu: &GpuContext,
        dataset: ColorTrainingDataset,
        config: ColorTrainingConfig,
    ) -> Result<Self> {
        Self::from_dataset_with_cache(gpu, dataset, config, ImageCacheConfig::default())
    }

    pub fn from_dataset_with_cache(
        gpu: &GpuContext,
        dataset: ColorTrainingDataset,
        config: ColorTrainingConfig,
        cache_config: ImageCacheConfig,
    ) -> Result<Self> {
        let config = config.validate()?;
        let target_size = dataset.target_size();
        let (views, sources): (Vec<_>, Vec<_>) = dataset
            .into_views()
            .into_iter()
            .map(ColorTrainingView::into_parts)
            .unzip();
        let image_cache = TrainingImageCache::new(sources, target_size, cache_config)?;

        let readback_size = size_of::<GpuColorTrainingStats>() as u64;
        let loss_readback = gpu
            .buffer("color training loss readback")
            .readback(readback_size)?;

        Ok(Self {
            config,

            views,
            image_cache,
            target_size,

            loss_readback,

            completed_steps: 0,
            next_view_index: 0,
        })
    }

    /// Constructs a trainer that revisits the same target on every step.
    pub fn new_single_view(
        gpu: &GpuContext,
        scene: SceneUniform,
        target: TrainingImage,
        config: ColorTrainingConfig,
    ) -> Result<Self> {
        let dataset = ColorTrainingDataset::single(scene, target)?;

        Self::from_dataset(gpu, dataset, config)
    }

    pub fn config(&self) -> ColorTrainingConfig {
        self.config
    }

    pub fn set_sh_dc_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.update_config(ColorTrainingConfig {
            sh_dc_learning_rate: learning_rate,
            ..self.config
        })
    }

    pub fn set_opacity_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.update_config(ColorTrainingConfig {
            opacity_learning_rate: learning_rate,
            ..self.config
        })
    }

    /// Sets a validated constant position rate, clearing the schedule without resetting training state.
    pub fn set_position_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.update_config(self.config.with_position_learning_rate(learning_rate))
    }

    pub fn set_scale_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.update_config(ColorTrainingConfig {
            scale_learning_rate: learning_rate,
            ..self.config
        })
    }

    pub fn set_rotation_learning_rate(&mut self, learning_rate: f32) -> Result<()> {
        self.update_config(ColorTrainingConfig {
            rotation_learning_rate: learning_rate,
            ..self.config
        })
    }

    /// Validates the new configuration before replacing it; counters and optimizer state are retained.
    pub fn set_config(&mut self, config: ColorTrainingConfig) -> Result<()> {
        self.update_config(config)
    }

    pub fn completed_steps(&self) -> u64 {
        self.completed_steps
    }

    pub fn view_count(&self) -> usize {
        self.views.len()
    }

    /// Borrows a resident target; evicted and not-yet-loaded views return None.
    pub fn target(&self, view_index: usize) -> Option<&GpuColorTarget> {
        self.image_cache.target(view_index)
    }

    /// Polls image preparation without blocking the editor on decoding.
    pub fn prepare_next_target(&mut self, gpu: &GpuContext) -> Result<bool> {
        self.image_cache
            .prepare_next_target(gpu, self.next_view_index)
    }

    pub fn cancel_preview_request(&mut self) {
        self.image_cache.cancel_preview_request();
    }

    /// Returns None until the requested GT image is ready.
    pub fn preview_target(
        &mut self,
        gpu: &GpuContext,
        index: usize,
    ) -> Result<Option<&GpuColorTarget>> {
        self.image_cache
            .preview_target(gpu, index, self.next_view_index)
    }

    pub fn target_size(&self) -> UVec2 {
        self.target_size
    }

    pub fn next_view_index(&self) -> usize {
        self.next_view_index
    }

    /// Completes one update and reads loss for callers that need a numeric loss value.
    pub async fn step(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut TrainingBackend,
    ) -> Result<ColorTrainingStep> {
        let result = self.step_observing_loss(gpu, renderer, true).await?;
        Ok(ColorTrainingStep {
            step: result.step,
            view_index: result.view_index,
            loss: result
                .loss
                .context("loss readback was unexpectedly disabled")?,
        })
    }

    /// Runs an optimizer update without forcing a loss readback when observe_loss is false.
    /// The remaining necessary GPU reads (e.g. pair-capacity and densification) are unchanged.
    pub async fn step_observing_loss(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut TrainingBackend,
        observe_loss: bool,
    ) -> Result<ColorTrainingStep<Option<f32>>> {
        let view_index = self.next_view_index;

        self.image_cache
            .prepare_target(gpu, view_index, ImageLoadMode::Wait)?;
        let scene = self.views[view_index];
        let target = self.target(view_index).context("prepared target missing")?;

        // Learning-rate schedules are zero-based; Adam bias correction starts at step one.
        let schedule_step =
            u32::try_from(self.completed_steps).context("training step exceeds u32 range")?;

        let adam_step = self
            .completed_steps
            .checked_add(1)
            .context("Adam step counter overflow")?;

        let adam_step = u32::try_from(adam_step).context("Adam step exceeds u32")?;

        let step_config = self.config.resolved_for_step(schedule_step);

        renderer
            .execute_color_training_step_observing_loss(
                gpu,
                scene,
                target,
                step_config,
                adam_step,
                &self.loss_readback,
                observe_loss,
            )
            .await?;

        let stats = if observe_loss {
            let stats = self
                .loss_readback
                .read::<GpuColorTrainingStats>(gpu)
                .await?;
            Some(stats)
        } else {
            None
        };

        self.finish_step(view_index, stats.as_deref())
    }

    fn finish_step(
        &mut self,
        view_index: usize,
        stats: Option<&[GpuColorTrainingStats]>,
    ) -> Result<ColorTrainingStep<Option<f32>>> {
        let loss = if let Some(stats) = stats {
            let stat = stats
                .first()
                .context("color training loss readback returned no values")?;
            ensure!(
                stat.loss.is_finite(),
                "color training produced a non-finite loss: {}",
                stat.loss,
            );
            Some(stat.loss)
        } else {
            None
        };

        let result = ColorTrainingStep {
            step: self.completed_steps,
            view_index,
            loss,
        };

        self.completed_steps = self
            .completed_steps
            .checked_add(1)
            .context("color training step counter overflow")?;

        self.next_view_index = if view_index + 1 == self.views.len() {
            0
        } else {
            view_index + 1
        };

        Ok(result)
    }

    /// Completes one optimizer step, then runs actions for the one-based completed iteration.
    ///
    /// When both are due, densification/pruning runs before opacity reset.
    /// An error in a scheduled action does not undo the completed optimizer step.
    pub async fn step_with_densification<R: Rng + ?Sized>(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut TrainingBackend,
        densification_config: TrainingDensificationConfig,
        rng: &mut R,
    ) -> Result<ScheduledColorTrainingStep> {
        let result = self
            .step_with_densification_observing_loss(gpu, renderer, densification_config, rng, true)
            .await?;
        Ok(ScheduledColorTrainingStep {
            training: ColorTrainingStep {
                step: result.training.step,
                view_index: result.training.view_index,
                loss: result
                    .training
                    .loss
                    .context("loss readback was unexpectedly disabled")?,
            },
            densification: result.densification,
            opacity_reset_count: result.opacity_reset_count,
        })
    }

    /// Keeps all scheduled population work, but optionally skips the per-step loss readback.
    pub async fn step_with_densification_observing_loss<R: Rng + ?Sized>(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut TrainingBackend,
        densification_config: TrainingDensificationConfig,
        rng: &mut R,
        observe_loss: bool,
    ) -> Result<ScheduledColorTrainingStep<Option<f32>>> {
        let densification_config = densification_config.validate()?;

        let training = self
            .step_observing_loss(gpu, renderer, observe_loss)
            .await?;

        // Training results use zero-based steps, but scheduled actions use the count of completed iterations.
        let iteration =
            u32::try_from(self.completed_steps).context("training iteration exceeds u32")?;

        let actions = densification_config.schedule.actions(iteration);

        let densification = if actions.densify_and_prune {
            Some(
                renderer
                    .densify_and_prune(gpu, densification_config, rng)
                    .await?,
            )
        } else {
            None
        };

        // When both actions are due, population mutation must precede opacity reset.
        let opacity_reset_count = if actions.reset_opacity {
            Some(
                renderer
                    .reset_opacity(gpu, densification_config.opacity_reset_max)
                    .await?,
            )
        } else {
            None
        };

        Ok(ScheduledColorTrainingStep {
            training,
            densification,
            opacity_reset_count,
        })
    }

    /// Runs one full traversal from the current view cursor, preserving shared optimizer state.
    pub async fn train_epoch(
        &mut self,
        gpu: &GpuContext,
        renderer: &mut TrainingBackend,
    ) -> Result<ColorTrainingEpoch> {
        let first_step = self.completed_steps;
        let view_count = self.views.len();

        let mut steps = Vec::with_capacity(view_count);

        let mut loss_sum = 0.0_f64;

        for _ in 0..view_count {
            let result = self.step(gpu, renderer).await?;

            loss_sum += f64::from(result.loss);
            steps.push(result);
        }

        let mean_loss = (loss_sum / view_count as f64) as f32;

        ensure!(
            mean_loss.is_finite(),
            "color training epoch produced a \
         non-finite mean loss: {mean_loss}",
        );

        Ok(ColorTrainingEpoch {
            first_step,
            steps,
            mean_loss,
        })
    }

    fn update_config(&mut self, config: ColorTrainingConfig) -> Result<()> {
        self.config = config.validate()?;
        Ok(())
    }
}

/// Aggregate results from one traversal of the training views.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorTrainingEpoch {
    pub first_step: u64,

    pub steps: Vec<ColorTrainingStep>,

    pub mean_loss: f32,
}

impl ColorTrainingEpoch {
    pub fn view_count(&self) -> usize {
        self.steps.len()
    }

    pub fn last_step(&self) -> Option<u64> {
        self.steps.last().map(|step| step.step)
    }

    pub fn view_loss(&self, view_index: usize) -> Option<f32> {
        self.steps
            .iter()
            .find(|step| step.view_index == view_index)
            .map(|step| step.loss)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_config_is_valid() {
        ColorTrainingConfig::default().validate().unwrap();
    }

    #[test]
    fn accepts_sh_dc_only_training() {
        ColorTrainingConfig::new(1.0).validate().unwrap();
    }

    #[test]
    fn accepts_opacity_only_training() {
        ColorTrainingConfig::new(0.0)
            .with_opacity_learning_rate(1.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn accepts_combined_training() {
        ColorTrainingConfig::new(1.0)
            .with_opacity_learning_rate(1.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn rejects_all_disabled_learning_rates() {
        assert!(ColorTrainingConfig::new(0.0).validate().is_err());
    }

    #[test]
    fn rejects_negative_opacity_learning_rate() {
        assert!(
            ColorTrainingConfig::new(1.0)
                .with_opacity_learning_rate(-1.0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn epoch_returns_view_loss() {
        let epoch = ColorTrainingEpoch {
            first_step: 10,
            steps: vec![
                ColorTrainingStep {
                    step: 10,
                    view_index: 1,
                    loss: 0.3,
                },
                ColorTrainingStep {
                    step: 11,
                    view_index: 0,
                    loss: 0.2,
                },
            ],
            mean_loss: 0.25,
        };

        assert_eq!(epoch.view_count(), 2);
        assert_eq!(epoch.last_step(), Some(11));
        assert_eq!(epoch.view_loss(0), Some(0.2));
        assert_eq!(epoch.view_loss(1), Some(0.3));
        assert_eq!(epoch.view_loss(2), None);
    }

    #[test]
    fn accepts_scale_only_training() {
        ColorTrainingConfig::new(0.0)
            .with_scale_learning_rate(1.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn accepts_rotation_only_training() {
        ColorTrainingConfig::new(0.0)
            .with_rotation_learning_rate(1.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn accepts_all_parameter_training() {
        ColorTrainingConfig::new(1.0)
            .with_opacity_learning_rate(1.0)
            .with_position_learning_rate(1.0)
            .with_scale_learning_rate(1.0)
            .with_rotation_learning_rate(1.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn rejects_negative_scale_learning_rate() {
        assert!(
            ColorTrainingConfig::new(1.0)
                .with_scale_learning_rate(-1.0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn rejects_negative_rotation_learning_rate() {
        assert!(
            ColorTrainingConfig::new(1.0)
                .with_rotation_learning_rate(-1.0)
                .validate()
                .is_err()
        );
    }

    #[test]
    fn position_learning_rate_schedule_starts_at_initial() {
        let schedule = PositionLearningRateSchedule::new(1e-2, 1e-4, 100);

        let actual = schedule.learning_rate(0);

        assert!((actual - 1e-2).abs() <= 1e-8, "actual={actual}",);
    }

    #[test]
    fn position_learning_rate_schedule_is_log_linear() {
        let schedule = PositionLearningRateSchedule::new(1e-2, 1e-4, 100);

        // The log-space midpoint is sqrt(1e-2 * 1e-4) = 1e-3.
        let actual = schedule.learning_rate(50);

        assert!((actual - 1e-3).abs() <= 1e-7, "actual={actual}",);
    }

    #[test]
    fn position_learning_rate_schedule_ends_at_final() {
        let schedule = PositionLearningRateSchedule::new(1e-2, 1e-4, 100);

        let actual = schedule.learning_rate(100);

        assert!((actual - 1e-4).abs() <= 1e-8, "actual={actual}",);
    }

    #[test]
    fn position_learning_rate_schedule_clamps_after_max_steps() {
        let schedule = PositionLearningRateSchedule::new(1e-2, 1e-4, 100);

        let actual = schedule.learning_rate(1000);

        assert!((actual - 1e-4).abs() <= 1e-8, "actual={actual}",);
    }

    #[test]
    fn constant_position_learning_rate_is_unchanged() {
        let config = ColorTrainingConfig::new(0.0).with_position_learning_rate(0.003);

        assert_eq!(config.position_learning_rate_at(0), 0.003,);

        assert_eq!(config.position_learning_rate_at(30_000), 0.003,);
    }

    #[test]
    fn default_lambda_dssim_is_point_two() {
        assert_eq!(ColorTrainingConfig::default().lambda_dssim, 0.2,);
    }

    #[test]
    fn accepts_zero_lambda_dssim() {
        ColorTrainingConfig::new(1.0)
            .with_lambda_dssim(0.0)
            .validate()
            .unwrap();
    }

    #[test]
    fn rejects_invalid_lambda_dssim() {
        assert!(
            ColorTrainingConfig::new(1.0)
                .with_lambda_dssim(-0.1)
                .validate()
                .is_err()
        );

        assert!(
            ColorTrainingConfig::new(1.0)
                .with_lambda_dssim(1.1)
                .validate()
                .is_err()
        );
    }
}
