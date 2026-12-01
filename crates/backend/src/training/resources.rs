use crate::training::{
    GpuAdamParams, GpuColorTrainingStats, GpuDensificationStats, GpuDensificationStatsParams,
    GpuImageLossParams, GpuSsimBackwardCoefficients, GpuSsimHorizontalMoments, TrainingState,
};
use anyhow::{Context, Result};
use engine::gpu::{GpuBuffer, GpuContext};
use glam::UVec2;

/// Prepared optimizer state kept separate until the population update can commit.
pub(crate) struct PreparedTrainingPopulation {
    color_adam_first_moment: GpuBuffer,
    color_adam_second_moment: GpuBuffer,
    opacity_adam_first_moment: GpuBuffer,
    opacity_adam_second_moment: GpuBuffer,
    position_adam_first_moment: GpuBuffer,
    position_adam_second_moment: GpuBuffer,
    scale_adam_first_moment: GpuBuffer,
    scale_adam_second_moment: GpuBuffer,
    rotation_adam_first_moment: GpuBuffer,
    rotation_adam_second_moment: GpuBuffer,
    densification_stats: GpuBuffer,
}

pub(crate) struct TrainingResources {
    pub color_training_stats: GpuBuffer,
    pub loss_partials: GpuBuffer,
    pub zero_color_training_stats: GpuBuffer,
    pub color_adam_params: GpuBuffer,
    pub color_adam_first_moment: GpuBuffer,
    pub color_adam_second_moment: GpuBuffer,
    pub opacity_adam_params: GpuBuffer,
    pub opacity_adam_first_moment: GpuBuffer,
    pub opacity_adam_second_moment: GpuBuffer,
    pub position_adam_params: GpuBuffer,
    pub position_adam_first_moment: GpuBuffer,
    pub position_adam_second_moment: GpuBuffer,
    pub scale_adam_params: GpuBuffer,
    pub scale_adam_first_moment: GpuBuffer,
    pub scale_adam_second_moment: GpuBuffer,
    pub rotation_adam_params: GpuBuffer,
    pub rotation_adam_first_moment: GpuBuffer,
    pub rotation_adam_second_moment: GpuBuffer,
    pub densification_stats_params: GpuBuffer,
    pub densification_stats: GpuBuffer,
    pub image_loss_params: GpuBuffer,
    pub ssim_horizontal_moments: GpuBuffer,
    pub ssim_backward_coefficients: GpuBuffer,
    pub ssim_backward_horizontal: GpuBuffer,
}
impl TrainingResources {
    pub fn new(gpu: &GpuContext, size: UVec2, gaussian_count: usize) -> Result<Self> {
        let pixel_count = size
            .x
            .checked_mul(size.y)
            .context("training pixel count overflow")? as usize;
        // Every producer overwrites every partial, including its padded tail group.
        let loss_partials = gpu
            .buffer("3dgs loss partials")
            .storage_read_write_empty::<f32>(
                pixel_count.div_ceil(crate::renderer::types::WORKGROUP_SIZE as usize),
            )?;
        let color_training_stats = gpu
            .buffer("3dgs color training stats")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuColorTrainingStats>(1)?;
        let zero_color_training_stats = gpu
            .buffer("3dgs zero color training stats")
            .usage(wgpu::BufferUsages::COPY_SRC)
            .initialized(&[GpuColorTrainingStats::default()])?;
        let color_adam_params =
            gpu.buffer("3dgs color Adam params")
                .uniform(&GpuAdamParams::new(
                    0.0,
                    0.9,
                    0.999,
                    1e-8,
                    1,
                    gaussian_count as u32,
                ))?;
        let color_adam_first_moment = gpu
            .buffer("3dgs color Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&vec![[0.0_f32; 4]; gaussian_count])?;
        let color_adam_second_moment = gpu
            .buffer("3dgs color Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&vec![[0.0_f32; 4]; gaussian_count])?;
        let opacity_adam_params =
            gpu.buffer("3dgs opacity Adam params")
                .uniform(&GpuAdamParams::new(
                    0.0,
                    0.9,
                    0.999,
                    1e-8,
                    1,
                    gaussian_count as u32,
                ))?;
        let zero_opacity_moments = vec![0.0_f32; gaussian_count];
        let opacity_adam_first_moment = gpu
            .buffer("3dgs opacity Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_opacity_moments)?;
        let opacity_adam_second_moment = gpu
            .buffer("3dgs opacity Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_opacity_moments)?;
        let position_adam_params =
            gpu.buffer("3dgs position Adam params")
                .uniform(&GpuAdamParams::new(
                    0.0,
                    0.9,
                    0.999,
                    1e-8,
                    1,
                    gaussian_count as u32,
                ))?;
        let zero_position_moments = vec![[0.0_f32; 4]; gaussian_count];
        let position_adam_first_moment = gpu
            .buffer("3dgs position Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_position_moments)?;
        let position_adam_second_moment = gpu
            .buffer("3dgs position Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_position_moments)?;
        let scale_adam_params =
            gpu.buffer("3dgs scale Adam params")
                .uniform(&GpuAdamParams::new(
                    0.0,
                    0.9,
                    0.999,
                    1e-8,
                    1,
                    gaussian_count as u32,
                ))?;
        let zero_scale_moments = vec![[0.0_f32; 4]; gaussian_count];
        let scale_adam_first_moment = gpu
            .buffer("3dgs scale Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_scale_moments)?;
        let scale_adam_second_moment = gpu
            .buffer("3dgs scale Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_scale_moments)?;
        let rotation_adam_params =
            gpu.buffer("3dgs rotation Adam params")
                .uniform(&GpuAdamParams::new(
                    0.0,
                    0.9,
                    0.999,
                    1e-8,
                    1,
                    gaussian_count as u32,
                ))?;
        let zero_rotation_moments = vec![[0.0_f32; 4]; gaussian_count];
        let rotation_adam_first_moment = gpu
            .buffer("3dgs rotation Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_rotation_moments)?;
        let rotation_adam_second_moment = gpu
            .buffer("3dgs rotation Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_rotation_moments)?;
        let zero_densification_stats = vec![GpuDensificationStats::default(); gaussian_count];
        let densification_stats = gpu
            .buffer("3dgs densification stats")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&zero_densification_stats)?;
        let densification_stats_params = gpu
            .buffer("3dgs densification stats params")
            .uniform(&GpuDensificationStatsParams::new(size.x, size.y))?;
        let image_loss_params = gpu
            .buffer("3dgs image loss params")
            .uniform(&GpuImageLossParams::new([size.x, size.y], 0.0))?;
        let ssim_horizontal_moments =
            gpu.buffer("3dgs SSIM horizontal moments")
                .storage_read_write_empty::<GpuSsimHorizontalMoments>(pixel_count)?;
        let ssim_backward_coefficients = gpu
            .buffer("3dgs SSIM backward coefficients")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write_empty::<GpuSsimBackwardCoefficients>(pixel_count)?;
        let ssim_backward_horizontal =
            gpu.buffer("3dgs SSIM backward horizontal")
                .storage_read_write_empty::<GpuSsimBackwardCoefficients>(pixel_count)?;
        Ok(Self {
            color_training_stats,
            loss_partials,
            zero_color_training_stats,
            color_adam_params,
            color_adam_first_moment,
            color_adam_second_moment,
            opacity_adam_params,
            opacity_adam_first_moment,
            opacity_adam_second_moment,
            position_adam_params,
            position_adam_first_moment,
            position_adam_second_moment,
            scale_adam_params,
            scale_adam_first_moment,
            scale_adam_second_moment,
            rotation_adam_params,
            rotation_adam_first_moment,
            rotation_adam_second_moment,
            densification_stats_params,
            densification_stats,
            image_loss_params,
            ssim_horizontal_moments,
            ssim_backward_coefficients,
            ssim_backward_horizontal,
        })
    }

    /// Allocates replacement optimizer moments and densification observations.
    /// Does not modify the live training resources on allocation failure.
    pub(crate) fn prepare_population(
        gpu: &GpuContext,
        state: &TrainingState,
    ) -> Result<PreparedTrainingPopulation> {
        let color_adam_first_moment = gpu
            .buffer("3dgs color Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.color_adam_first_moment)?;

        let color_adam_second_moment = gpu
            .buffer("3dgs color Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.color_adam_second_moment)?;

        let opacity_adam_first_moment = gpu
            .buffer("3dgs opacity Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.opacity_adam_first_moment)?;

        let opacity_adam_second_moment = gpu
            .buffer("3dgs opacity Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.opacity_adam_second_moment)?;

        let position_adam_first_moment = gpu
            .buffer("3dgs position Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.position_adam_first_moment)?;

        let position_adam_second_moment = gpu
            .buffer("3dgs position Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.position_adam_second_moment)?;

        let scale_adam_first_moment = gpu
            .buffer("3dgs scale Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.scale_adam_first_moment)?;

        let scale_adam_second_moment = gpu
            .buffer("3dgs scale Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.scale_adam_second_moment)?;

        let rotation_adam_first_moment = gpu
            .buffer("3dgs rotation Adam first moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.rotation_adam_first_moment)?;

        let rotation_adam_second_moment = gpu
            .buffer("3dgs rotation Adam second moment")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.rotation_adam_second_moment)?;

        // Densification observations.
        let densification_stats = gpu
            .buffer("3dgs densification stats")
            .add_usage(wgpu::BufferUsages::COPY_SRC)
            .storage_read_write(&state.densification_stats)?;

        Ok(PreparedTrainingPopulation {
            color_adam_first_moment,
            color_adam_second_moment,
            opacity_adam_first_moment,
            opacity_adam_second_moment,
            position_adam_first_moment,
            position_adam_second_moment,
            scale_adam_first_moment,
            scale_adam_second_moment,
            rotation_adam_first_moment,
            rotation_adam_second_moment,
            densification_stats,
        })
    }

    /// Publishes a fully allocated optimizer state after renderer buffers are ready.
    pub(crate) fn commit_population(&mut self, prepared: PreparedTrainingPopulation) {
        self.color_adam_first_moment = prepared.color_adam_first_moment;
        self.color_adam_second_moment = prepared.color_adam_second_moment;
        self.opacity_adam_first_moment = prepared.opacity_adam_first_moment;
        self.opacity_adam_second_moment = prepared.opacity_adam_second_moment;
        self.position_adam_first_moment = prepared.position_adam_first_moment;
        self.position_adam_second_moment = prepared.position_adam_second_moment;
        self.scale_adam_first_moment = prepared.scale_adam_first_moment;
        self.scale_adam_second_moment = prepared.scale_adam_second_moment;
        self.rotation_adam_first_moment = prepared.rotation_adam_first_moment;
        self.rotation_adam_second_moment = prepared.rotation_adam_second_moment;
        self.densification_stats = prepared.densification_stats;
    }

    pub fn update_color_adam_params(&self, params: GpuAdamParams) -> Result<()> {
        self.color_adam_params.write_value(&params)
    }
    pub fn update_opacity_adam_params(&self, params: GpuAdamParams) -> Result<()> {
        self.opacity_adam_params.write_value(&params)
    }
    pub fn update_position_adam_params(&self, params: GpuAdamParams) -> Result<()> {
        self.position_adam_params.write_value(&params)
    }
    pub fn update_scale_adam_params(&self, params: GpuAdamParams) -> Result<()> {
        self.scale_adam_params.write_value(&params)
    }
    pub fn update_rotation_adam_params(&self, params: GpuAdamParams) -> Result<()> {
        self.rotation_adam_params.write_value(&params)
    }
}
