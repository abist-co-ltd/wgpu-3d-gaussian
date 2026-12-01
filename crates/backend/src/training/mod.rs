//! Loss, optimizer state, population mutation, and sequential multi-view training.

mod backend;
pub(crate) mod kernels;
mod population;
pub(crate) mod resources;
pub use backend::TrainingBackend;
mod camera_scene;
mod color_target;
mod color_trainer;
mod densification;
pub(crate) mod execution;
mod image_cache;
pub(crate) mod loss;
mod training_data;
mod types;

pub use camera_scene::{scene_uniform_from_camera, scene_uniform_from_training_view};
pub use color_target::GpuColorTarget;
pub use image_cache::ImageCacheConfig;

pub use color_trainer::{
    ColorTrainer, ColorTrainingConfig, ColorTrainingEpoch, ColorTrainingStep,
    PositionLearningRateSchedule,
};

pub use training_data::{ColorTrainingDataset, ColorTrainingView};

pub use types::{
    GpuAdamParams, GpuColorTrainingStats, GpuDensificationStats, GpuDensificationStatsParams,
    GpuImageLossParams, GpuSsimBackwardCoefficients, GpuSsimHorizontalMoments,
};

pub use densification::{
    CloneResult, DensificationSchedule, DensifyAndPruneResult, PruneResult, SplitResult,
    TrainingDensificationConfig, TrainingState, build_cloned_training_state,
    build_densification_plan, build_densified_training_state, build_pruned_training_state,
    build_split_training_state, reset_opacity_training_state, select_clone_candidates,
    select_prune_candidates, select_split_candidates, split_gaussian_parameters,
};
