//! Shared GPU test fixtures and parameter-space reference calculations.

use crate::renderer::backward_types::{
    GpuCov3dGradient, GpuGaussianGradient, GpuPixelGradient, GpuPositionGradient,
    GpuRotationGradient, GpuScaleGradient,
};
use crate::training::TrainingBackend;
use anyhow::{Context, Result, ensure};
use engine::gpu::{GpuBuffer, GpuContext, GpuContextDescriptor};
use glam::{Mat4, UVec2, Vec3};
use splat::model::{Gaussian3d, SH_COUNT};
use splat::training::TrainingImage;

use crate::{
    renderer::{
        TileRenderer, TileRendererCapacity, resources::TileResources, types::PairKey,
        types::PreprocessOutput, types::SceneUniform, types::TotalPairs,
    },
    training::{
        ColorTrainer, ColorTrainingConfig, ColorTrainingDataset, ColorTrainingView,
        DensificationSchedule, GpuAdamParams, GpuColorTarget, GpuColorTrainingStats,
        GpuDensificationStats, GpuImageLossParams, GpuSsimBackwardCoefficients,
        PositionLearningRateSchedule, TrainingDensificationConfig, build_cloned_training_state,
        split_gaussian_parameters,
    },
};

const SH0: f32 = 0.282_094_8;

const ADAM_BETA1: f32 = 0.9;
const ADAM_BETA2: f32 = 0.999;
const ADAM_EPSILON: f32 = 1e-8;

#[path = "common/fixtures.rs"]
mod fixtures;
#[path = "common/gpu.rs"]
mod gpu;
#[path = "common/reference.rs"]
mod reference;

use fixtures::*;
use gpu::*;
use reference::*;

mod densification;
mod loss;
mod optimizer;
mod renderer;
mod renderer_gradients;
mod training;

mod backward_fusion;

mod image_cache;
