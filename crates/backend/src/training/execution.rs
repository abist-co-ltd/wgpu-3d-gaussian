#[cfg(test)]
use crate::renderer::{backward_types::GpuGaussianGradient, kernels::TileKernels};
use crate::training::kernels::TrainingKernels;
use crate::training::resources::TrainingResources;
use anyhow::{Context, Result};
use engine::gpu::GpuBindGroup;

use super::{ColorTrainingConfig, GpuColorTrainingStats};
use crate::renderer::{
    resources::TileResources,
    types::{WORKGROUP_SIZE, ceil_div},
};

pub(crate) struct ImageLossBindGroups<'a> {
    pub l1: &'a GpuBindGroup,
    pub ssim_horizontal: &'a GpuBindGroup,
    pub dssim_loss_separable: &'a GpuBindGroup,
    pub ssim_backward_coefficients: &'a GpuBindGroup,
    pub ssim_backward_blur_horizontal: &'a GpuBindGroup,
    pub dssim_backward_separable: &'a GpuBindGroup,
}

pub(crate) fn image_loss(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    training_resources: &TrainingResources,
    kernels: &TrainingKernels,
    bind_groups: &ImageLossBindGroups<'_>,
) -> Result<()> {
    encoder.copy_buffer_to_buffer(
        training_resources.zero_color_training_stats.raw(),
        0,
        training_resources.color_training_stats.raw(),
        0,
        std::mem::size_of::<GpuColorTrainingStats>() as u64,
    );
    encode_l1_loss(encoder, resources, kernels, bind_groups.l1)?;
    encode_ssim_horizontal(encoder, resources, kernels, bind_groups.ssim_horizontal)?;
    encode_dssim_loss_separable(
        encoder,
        resources,
        kernels,
        bind_groups.dssim_loss_separable,
    )?;
    encode_ssim_backward_coefficients(
        encoder,
        resources,
        kernels,
        bind_groups.ssim_backward_coefficients,
    )?;
    encode_ssim_backward_blur_horizontal(
        encoder,
        resources,
        kernels,
        bind_groups.ssim_backward_blur_horizontal,
    )?;
    encode_dssim_backward_separable(
        encoder,
        resources,
        kernels,
        bind_groups.dssim_backward_separable,
    )?;
    Ok(())
}

pub(crate) fn parameter_updates(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
    config: ColorTrainingConfig,
) -> Result<()> {
    encode_densification_stats(encoder, kernels, gaussian_count)?;
    if config.sh_dc_learning_rate > 0.0 {
        encode_color_adam(encoder, kernels, gaussian_count)?;
    }
    if config.opacity_learning_rate > 0.0 {
        encode_opacity_adam(encoder, kernels, gaussian_count)?;
    }
    if config.position_learning_rate > 0.0 {
        encode_position_adam(encoder, kernels, gaussian_count)?;
    }
    if config.scale_learning_rate > 0.0 {
        encode_scale_adam(encoder, kernels, gaussian_count)?;
    }
    if config.rotation_learning_rate > 0.0 {
        encode_rotation_adam(encoder, kernels, gaussian_count)?;
    }
    Ok(())
}

pub(crate) fn encode_color_adam(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("apply color Adam"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.color_adam.raw());
        pass.set_bind_group(0, kernels.color_adam_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
#[cfg(test)]
pub(crate) fn encode_color_training<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    training_resources: &'a TrainingResources,
    kernels: &'a TrainingKernels,
    backward_bind_group: &'a GpuBindGroup,
    gaussian_count: u32,
) -> Result<()> {
    let gaussian_gradient_byte_size = u64::from(gaussian_count)
        .checked_mul(std::mem::size_of::<GpuGaussianGradient>() as u64)
        .context("Gaussian gradient buffer size overflow")?;

    {
        encoder.copy_buffer_to_buffer(
            (resources).zero_gaussian_gradients.raw(),
            0,
            (resources).gaussian_gradients.raw(),
            0,
            gaussian_gradient_byte_size,
        );
    };

    {
        encoder.copy_buffer_to_buffer(
            training_resources.zero_color_training_stats.raw(),
            0,
            training_resources.color_training_stats.raw(),
            0,
            size_of::<GpuColorTrainingStats>() as u64,
        );
    };

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute color gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.color_backward.raw());
        pass.set_bind_group(0, (backward_bind_group).raw(), &[]);
        pass.dispatch_workgroups(resources.tiles.x, resources.tiles.y, 1);
    };

    Ok(())
}
pub(crate) fn encode_densification_stats(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("accumulate densification stats"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.densification_stats.raw());
        pass.set_bind_group(0, kernels.densification_stats_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_dssim_backward_separable<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute separable DSSIM pixel gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.dssim_backward_separable.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_dssim_loss_separable<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute separable DSSIM loss"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.dssim_loss_separable.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    encode_loss_reduction(encoder, kernels);

    Ok(())
}

/// Preserve the scalar-loss contract of each producer, including standalone tests.
fn encode_loss_reduction(encoder: &mut wgpu::CommandEncoder, kernels: &TrainingKernels) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("reduce image loss partials"),
        timestamp_writes: None,
    });
    pass.set_pipeline(kernels.reduce_loss.raw());
    pass.set_bind_group(0, kernels.reduce_loss_bind_group.raw(), &[]);
    pass.dispatch_workgroups(1, 1, 1);
}

pub(crate) fn encode_l1_loss<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute L1 image loss"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.l1_loss.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    encode_loss_reduction(encoder, kernels);

    Ok(())
}

pub(crate) fn encode_opacity_adam(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("apply opacity Adam"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.opacity_adam.raw());
        pass.set_bind_group(0, kernels.opacity_adam_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_position_adam(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("apply position Adam"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.position_adam.raw());
        pass.set_bind_group(0, kernels.position_adam_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_rotation_adam(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("apply rotation Adam"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.rotation_adam.raw());
        pass.set_bind_group(0, kernels.rotation_adam_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_scale_adam(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TrainingKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("apply scale Adam"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.scale_adam.raw());
        pass.set_bind_group(0, kernels.scale_adam_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_ssim_backward_blur_horizontal<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("blur SSIM backward coefficients horizontally"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.ssim_backward_blur_horizontal.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_ssim_backward_coefficients<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute SSIM backward coefficients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.ssim_backward_coefficients.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_ssim_horizontal<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TrainingKernels,
    bind_group: &'a GpuBindGroup,
) -> Result<()> {
    let pixel_count = resources
        .size
        .x
        .checked_mul(resources.size.y)
        .context("training pixel count overflow")?;

    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute SSIM horizontal moments"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.ssim_horizontal.raw());
        pass.set_bind_group(0, (bind_group).raw(), &[]);
        pass.dispatch_workgroups(ceil_div(pixel_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}

#[cfg(test)]
pub fn record_color_backward_frame<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    training_resources: &'a TrainingResources,
    kernels: &'a TileKernels,
    training_kernels: &'a TrainingKernels,
    backward_bind_group: &'a GpuBindGroup,
    gaussian_count: u32,
) -> Result<()> {
    crate::renderer::execution::tile_data(encoder, resources, kernels, gaussian_count);

    crate::training::execution::encode_color_training(
        encoder,
        resources,
        training_resources,
        training_kernels,
        backward_bind_group,
        gaussian_count,
    )?;

    crate::renderer::execution::encode_position_backward(encoder, kernels, gaussian_count)?;

    Ok(())
}
#[cfg(test)]
pub fn record_training_backward_frame<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    training_resources: &'a TrainingResources,
    kernels: &'a TileKernels,
    training_kernels: &'a TrainingKernels,
    backward_bind_group: &'a GpuBindGroup,
    gaussian_count: u32,
) -> Result<()> {
    // The fused backward pass needs the visibility, sorting, and tile data produced by tile_data.

    //

    record_color_backward_frame(
        encoder,
        resources,
        training_resources,
        kernels,
        training_kernels,
        backward_bind_group,
        gaussian_count,
    )?;

    // Conic gradient
    //     ↓
    // Cov2D gradient
    crate::renderer::execution::encode_cov2d_backward(encoder, kernels, gaussian_count)?;

    // Add the covariance Jacobian path to the position gradient already computed through projected UV.

    crate::renderer::execution::encode_cov_position_backward(encoder, kernels, gaussian_count)?;

    // Cov2D gradient
    //     ↓
    // Cov3D gradient
    crate::renderer::execution::encode_cov3d_backward(encoder, kernels, gaussian_count)?;

    // Cov3D gradient
    //     ↓
    // log-scale gradient
    crate::renderer::execution::encode_scale_backward(encoder, kernels, gaussian_count)?;

    // Cov3D gradient
    //     ↓
    // raw quaternion gradient
    crate::renderer::execution::encode_rotation_backward(encoder, kernels, gaussian_count)?;

    Ok(())
}
