//! Test-only GPU execution helpers and readbacks.

use super::{
    ColorTrainer, ColorTrainingConfig, Context, Gaussian3d, GpuAdamParams, GpuBuffer,
    GpuColorTarget, GpuColorTrainingStats, GpuContext, GpuDensificationStats, GpuGaussianGradient,
    GpuPositionGradient, GpuRotationGradient, GpuScaleGradient, Result, SceneUniform, TileRenderer,
    TotalPairs, TrainingBackend, TrainingImage, UVec2, black_target, ensure, localized_gaussian,
};

#[derive(Clone, Copy, Debug)]
pub(super) struct DensificationStatsStepReadback {
    pub(super) visible_count: u32,
    pub(super) uv_gradient: [f32; 2],
    pub(super) stats: GpuDensificationStats,
}

pub(super) async fn run_densification_stats_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    scene: SceneUniform,
    target: &GpuColorTarget,
) -> Result<DensificationStatsStepReadback> {
    renderer.renderer.resources.update_scene(&scene)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("densification gradient readback")
        .readback_for::<GpuGaussianGradient>(1)?;

    let stats_readback = gpu
        .buffer("densification stats readback")
        .readback_for::<GpuDensificationStats>(1)?;

    let visible_count_readback = gpu
        .buffer("densification visible count readback")
        .readback_for::<u32>(1)?;

    let mut encoder = gpu.create_command_encoder("densification stats step");

    // Use the production backward path; densification consumes uv_conic_ab.xy.
    crate::training::execution::record_training_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_densification_stats(&mut encoder, &renderer.kernels, 1)?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.visible_count.raw(),
        &visible_count_readback,
        std::mem::size_of::<u32>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.gaussian_gradients.raw(),
        &gradient_readback,
        std::mem::size_of::<GpuGaussianGradient>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.densification_stats.raw(),
        &stats_readback,
        std::mem::size_of::<GpuDensificationStats>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let visible_counts = visible_count_readback.read::<u32>(gpu).await?;

    assert_eq!(visible_counts.len(), 1);

    let gradients = gradient_readback.read::<GpuGaussianGradient>(gpu).await?;

    let stats = stats_readback.read::<GpuDensificationStats>(gpu).await?;

    assert_eq!(gradients.len(), 1);
    assert_eq!(stats.len(), 1);

    Ok(DensificationStatsStepReadback {
        visible_count: visible_counts[0],
        uv_gradient: [gradients[0].uv_conic_ab[0], gradients[0].uv_conic_ab[1]],
        stats: stats[0],
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RotationAdamStepReadback {
    pub(super) gradient: [f32; 4],
    pub(super) rotation: [f32; 4],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

pub(super) async fn run_rotation_adam_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    scene: SceneUniform,
    target: &GpuColorTarget,
    params: GpuAdamParams,
) -> Result<RotationAdamStepReadback> {
    renderer.renderer.resources.update_scene(&scene)?;

    renderer.resources.update_rotation_adam_params(params)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("rotation Adam gradient readback")
        .readback_for::<GpuRotationGradient>(1)?;

    let gaussian_readback = gpu
        .buffer("rotation Adam Gaussian readback")
        .readback_for::<Gaussian3d>(1)?;

    let first_moment_readback = gpu
        .buffer("rotation Adam first moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let second_moment_readback = gpu
        .buffer("rotation Adam second moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let mut encoder = gpu.create_command_encoder("rotation Adam step");

    // Use the full derivative chain through cov2d and cov3d to the raw quaternion.
    crate::training::execution::record_training_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_rotation_adam(&mut encoder, &renderer.kernels, 1)?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.rotation_gradients.raw(),
        &gradient_readback,
        std::mem::size_of::<GpuRotationGradient>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.gaussians.raw(),
        &gaussian_readback,
        std::mem::size_of::<Gaussian3d>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.rotation_adam_first_moment.raw(),
        &first_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.rotation_adam_second_moment.raw(),
        &second_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = gradient_readback.read::<GpuRotationGradient>(gpu).await?;

    let gaussians = gaussian_readback.read::<Gaussian3d>(gpu).await?;

    let first_moments = first_moment_readback.read::<[f32; 4]>(gpu).await?;

    let second_moments = second_moment_readback.read::<[f32; 4]>(gpu).await?;

    Ok(RotationAdamStepReadback {
        gradient: gradients[0].value,
        rotation: gaussians[0].rotation,
        first_moment: first_moments[0],
        second_moment: second_moments[0],
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScaleAdamStepReadback {
    pub(super) gradient: [f32; 3],
    pub(super) scale: [f32; 3],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

pub(super) async fn run_scale_adam_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    scene: SceneUniform,
    target: &GpuColorTarget,
    params: GpuAdamParams,
) -> Result<ScaleAdamStepReadback> {
    renderer.renderer.resources.update_scene(&scene)?;

    renderer.resources.update_scale_adam_params(params)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("scale Adam gradient readback")
        .readback_for::<GpuScaleGradient>(1)?;

    let gaussian_readback = gpu
        .buffer("scale Adam Gaussian readback")
        .readback_for::<Gaussian3d>(1)?;

    let first_moment_readback = gpu
        .buffer("scale Adam first moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let second_moment_readback = gpu
        .buffer("scale Adam second moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let mut encoder = gpu.create_command_encoder("scale Adam step");

    crate::training::execution::record_training_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_scale_adam(&mut encoder, &renderer.kernels, 1)?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.scale_gradients.raw(),
        &gradient_readback,
        std::mem::size_of::<GpuScaleGradient>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.gaussians.raw(),
        &gaussian_readback,
        std::mem::size_of::<Gaussian3d>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.scale_adam_first_moment.raw(),
        &first_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.scale_adam_second_moment.raw(),
        &second_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = gradient_readback.read::<GpuScaleGradient>(gpu).await?;

    let gaussians = gaussian_readback.read::<Gaussian3d>(gpu).await?;

    let first_moments = first_moment_readback.read::<[f32; 4]>(gpu).await?;

    let second_moments = second_moment_readback.read::<[f32; 4]>(gpu).await?;

    let gradient = gradients[0].value;

    Ok(ScaleAdamStepReadback {
        gradient,
        scale: gaussians[0].scale,
        first_moment: first_moments[0],
        second_moment: second_moments[0],
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PositionAdamStepReadback {
    pub(super) gradient: [f32; 3],
    pub(super) position: [f32; 3],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

pub(super) async fn run_position_adam_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    scene: SceneUniform,
    target: &GpuColorTarget,
    params: GpuAdamParams,
) -> Result<PositionAdamStepReadback> {
    renderer.renderer.resources.update_scene(&scene)?;

    renderer.resources.update_position_adam_params(params)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("position Adam gradient readback")
        .readback_for::<GpuPositionGradient>(1)?;

    let gaussian_readback = gpu
        .buffer("position Adam Gaussian readback")
        .readback_for::<Gaussian3d>(1)?;

    let first_moment_readback = gpu
        .buffer("position Adam first moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let second_moment_readback = gpu
        .buffer("position Adam second moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let mut encoder = gpu.create_command_encoder("position Adam step");

    // Include both the projected-center and covariance/Jacobian paths to position.
    crate::training::execution::record_training_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_position_adam(&mut encoder, &renderer.kernels, 1)?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.position_gradients.raw(),
        &gradient_readback,
        std::mem::size_of::<GpuPositionGradient>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.gaussians.raw(),
        &gaussian_readback,
        std::mem::size_of::<Gaussian3d>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.position_adam_first_moment.raw(),
        &first_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.position_adam_second_moment.raw(),
        &second_moment_readback,
        std::mem::size_of::<[f32; 4]>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = gradient_readback.read::<GpuPositionGradient>(gpu).await?;

    let gaussians = gaussian_readback.read::<Gaussian3d>(gpu).await?;

    let first_moments = first_moment_readback.read::<[f32; 4]>(gpu).await?;

    let second_moments = second_moment_readback.read::<[f32; 4]>(gpu).await?;

    let gradient = gradients[0];

    Ok(PositionAdamStepReadback {
        gradient: [gradient.x, gradient.y, gradient.z],
        position: gaussians[0].position,
        first_moment: first_moments[0],
        second_moment: second_moments[0],
    })
}

#[derive(Clone, Copy, Debug)]
pub(super) struct OpacityAdamStepReadback {
    pub(super) gradient: f32,
    pub(super) opacity: f32,
    pub(super) first_moment: f32,
    pub(super) second_moment: f32,
}

pub(super) async fn run_opacity_adam_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    _scene: SceneUniform,
    target: &GpuColorTarget,
    params: GpuAdamParams,
) -> Result<OpacityAdamStepReadback> {
    renderer.resources.update_opacity_adam_params(params)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("opacity Adam gradient readback")
        .readback_for::<GpuGaussianGradient>(1)?;

    let opacity_readback = gpu
        .buffer("opacity Adam value readback")
        .readback_for::<f32>(1)?;

    let first_moment_readback = gpu
        .buffer("opacity Adam first moment readback")
        .readback_for::<f32>(1)?;

    let second_moment_readback = gpu
        .buffer("opacity Adam second moment readback")
        .readback_for::<f32>(1)?;

    let mut encoder = gpu.create_command_encoder("opacity Adam step");

    crate::training::execution::record_color_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_opacity_adam(&mut encoder, &renderer.kernels, 1)?;

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.gaussian_gradients.raw(),
        &gradient_readback,
        std::mem::size_of::<GpuGaussianGradient>() as u64,
    )?;

    // Read only the opacity field to verify its offset in the GPU ABI.
    let opacity_offset = std::mem::offset_of!(Gaussian3d, opacity) as u64;

    encoder.copy_buffer_to_buffer(
        renderer.renderer.resources.gaussians.raw(),
        opacity_offset,
        opacity_readback.raw(),
        0,
        std::mem::size_of::<f32>() as u64,
    );

    record_single_value_readback(
        &mut encoder,
        renderer.resources.opacity_adam_first_moment.raw(),
        &first_moment_readback,
        std::mem::size_of::<f32>() as u64,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.opacity_adam_second_moment.raw(),
        &second_moment_readback,
        std::mem::size_of::<f32>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = gradient_readback.read::<GpuGaussianGradient>(gpu).await?;

    let opacity = opacity_readback.read::<f32>(gpu).await?;

    let first_moment = first_moment_readback.read::<f32>(gpu).await?;

    let second_moment = second_moment_readback.read::<f32>(gpu).await?;

    Ok(OpacityAdamStepReadback {
        gradient: gradients[0].color_opacity[3],
        opacity: opacity[0],
        first_moment: first_moment[0],
        second_moment: second_moment[0],
    })
}

#[derive(Debug)]
pub(super) struct ColorAdamStepReadback {
    pub(super) gradient: [f32; 4],
    pub(super) sh_dc: [f32; 4],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

pub(super) async fn run_color_adam_step(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
    _scene: SceneUniform,
    target: &GpuColorTarget,
    params: GpuAdamParams,
) -> Result<ColorAdamStepReadback> {
    renderer.resources.update_color_adam_params(params)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let gradient_readback = gpu
        .buffer("color Adam gradient readback")
        .readback_for::<GpuGaussianGradient>(1)?;

    let sh_dc_readback = gpu
        .buffer("color Adam SH DC readback")
        .readback_for::<[f32; 4]>(1)?;

    let first_moment_readback = gpu
        .buffer("color Adam first moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let second_moment_readback = gpu
        .buffer("color Adam second moment readback")
        .readback_for::<[f32; 4]>(1)?;

    let mut encoder = gpu.create_command_encoder("color Adam step test");

    crate::training::execution::record_color_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        1,
    )?;

    crate::training::execution::encode_color_adam(&mut encoder, &renderer.kernels, 1)?;

    // Use the gradient actually consumed by Adam as the CPU reference input.
    encoder.copy_buffer_to_buffer(
        renderer.renderer.resources.gaussian_gradients.raw(),
        0,
        gradient_readback.raw(),
        0,
        std::mem::size_of::<GpuGaussianGradient>() as u64,
    );

    encoder.copy_buffer_to_buffer(
        renderer.renderer.resources.sh_dc.raw(),
        0,
        sh_dc_readback.raw(),
        0,
        std::mem::size_of::<[f32; 4]>() as u64,
    );

    encoder.copy_buffer_to_buffer(
        renderer.resources.color_adam_first_moment.raw(),
        0,
        first_moment_readback.raw(),
        0,
        std::mem::size_of::<[f32; 4]>() as u64,
    );

    encoder.copy_buffer_to_buffer(
        renderer.resources.color_adam_second_moment.raw(),
        0,
        second_moment_readback.raw(),
        0,
        std::mem::size_of::<[f32; 4]>() as u64,
    );

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = gradient_readback.read::<GpuGaussianGradient>(gpu).await?;

    let sh_dc = sh_dc_readback.read::<[f32; 4]>(gpu).await?;

    let first_moment = first_moment_readback.read::<[f32; 4]>(gpu).await?;

    let second_moment = second_moment_readback.read::<[f32; 4]>(gpu).await?;

    Ok(ColorAdamStepReadback {
        gradient: gradients
            .first()
            .context("color Adam gradient readback returned no values")?
            .color_opacity,

        sh_dc: *sh_dc
            .first()
            .context("color Adam SH DC readback returned no values")?,

        first_moment: *first_moment
            .first()
            .context("color Adam first moment readback returned no values")?,

        second_moment: *second_moment
            .first()
            .context("color Adam second moment readback returned no values")?,
    })
}

pub(super) async fn first_step_loss(
    gpu: &GpuContext,
    size: UVec2,
    scene: SceneUniform,
    learning_rate: f32,
) -> Result<f32> {
    let capacity = TileRenderer::practical_capacity(1)?;

    let mut renderer = TrainingBackend::new(
        gpu,
        TileRenderer::new_3d(
            gpu,
            &[localized_gaussian()],
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            capacity,
        )?,
    )?;

    let mut trainer = ColorTrainer::new_single_view(
        gpu,
        scene,
        black_target(size)?,
        ColorTrainingConfig::new(learning_rate),
    )?;

    let result = trainer.step(gpu, &mut renderer).await?;

    Ok(result.loss)
}

pub(super) async fn read_first_opacity_logit(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
) -> Result<f32> {
    let readback = gpu
        .buffer("opacity logit readback")
        .readback_for::<f32>(1)?;

    let mut encoder = gpu.create_command_encoder("read opacity logit");

    let gaussians = renderer.renderer.resources.gaussians.raw();

    let opacity_offset = std::mem::offset_of!(Gaussian3d, opacity,) as u64;

    encoder.copy_buffer_to_buffer(
        gaussians,
        opacity_offset,
        readback.raw(),
        0,
        std::mem::size_of::<f32>() as u64,
    );

    gpu.queue().submit(Some(encoder.finish()));

    let values = readback.read::<f32>(gpu).await?;

    values
        .first()
        .copied()
        .context("opacity readback returned no values")
}

pub(super) async fn read_first_sh_dc(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
) -> Result<[f32; 4]> {
    let readback = gpu.buffer("SH DC readback").readback_for::<[f32; 4]>(1)?;

    let mut encoder = gpu.create_command_encoder("read SH DC");

    let sh_dc = renderer.renderer.resources.sh_dc.raw();

    encoder.copy_buffer_to_buffer(
        sh_dc,
        0,
        readback.raw(),
        0,
        std::mem::size_of::<[f32; 4]>() as u64,
    );

    gpu.queue().submit(Some(encoder.finish()));

    let values = readback.read::<[f32; 4]>(gpu).await?;

    values
        .first()
        .copied()
        .context("SH DC readback returned no values")
}

pub(super) async fn read_first_position(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
) -> Result<[f32; 3]> {
    Ok(read_first_gaussian(gpu, renderer).await?.position)
}

pub(super) fn record_single_value_readback(
    encoder: &mut wgpu::CommandEncoder,
    source: &wgpu::Buffer,
    readback: &GpuBuffer,
    byte_size: u64,
) -> Result<()> {
    encoder.copy_buffer_to_buffer(source, 0, readback.raw(), 0, byte_size);

    Ok(())
}

pub(super) async fn read_first_gaussian(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
) -> Result<Gaussian3d> {
    let readback = gpu
        .buffer("Gaussian readback")
        .readback_for::<Gaussian3d>(1)?;

    let mut encoder = gpu.create_command_encoder("read first Gaussian");

    let gaussians = renderer.renderer.resources.gaussians.raw();

    encoder.copy_buffer_to_buffer(
        gaussians,
        0,
        readback.raw(),
        0,
        std::mem::size_of::<Gaussian3d>() as u64,
    );

    gpu.queue().submit(Some(encoder.finish()));

    let values = readback.read::<Gaussian3d>(gpu).await?;

    values
        .first()
        .copied()
        .context("Gaussian readback returned no values")
}

pub(super) async fn compute_gaussian_gradients(
    gpu: &GpuContext,
    size: UVec2,
    scene: SceneUniform,
    gaussians: &[Gaussian3d],
    target_image: &TrainingImage,
) -> Result<Vec<GpuGaussianGradient>> {
    let gaussian_count = u32::try_from(gaussians.len())?;

    let capacity = TileRenderer::practical_capacity(gaussian_count)?;

    let renderer = TrainingBackend::new(
        gpu,
        TileRenderer::new_3d(
            gpu,
            gaussians,
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            capacity,
        )?,
    )?;

    let target = GpuColorTarget::new(gpu, target_image)?;

    let readback = gpu
        .buffer("Gaussian gradient array readback")
        .readback_for::<GpuGaussianGradient>(gaussians.len())?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let mut encoder = gpu.create_command_encoder("compute Gaussian gradients");

    crate::training::execution::record_color_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        gaussian_count,
    )?;

    let byte_size = u64::from(gaussian_count)
        .checked_mul(std::mem::size_of::<GpuGaussianGradient>() as u64)
        .context("Gaussian gradient readback size overflow")?;

    encoder.copy_buffer_to_buffer(
        renderer.renderer.resources.gaussian_gradients.raw(),
        0,
        readback.raw(),
        0,
        byte_size,
    );

    gpu.queue().submit(Some(encoder.finish()));

    let gradients = readback.read::<GpuGaussianGradient>(gpu).await?;

    ensure!(
        gradients.len() == gaussians.len(),
        "gradient readback returned {} values, expected {}",
        gradients.len(),
        gaussians.len(),
    );

    Ok(gradients)
}

pub(super) async fn compute_color_loss(
    gpu: &GpuContext,
    size: UVec2,
    scene: SceneUniform,
    gaussians: &[Gaussian3d],
    target_image: &TrainingImage,
) -> Result<f32> {
    let gaussian_count = u32::try_from(gaussians.len())?;

    let capacity = TileRenderer::practical_capacity(gaussian_count)?;

    let renderer = TrainingBackend::new(
        gpu,
        TileRenderer::new_3d(
            gpu,
            gaussians,
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            capacity,
        )?,
    )?;

    let target = GpuColorTarget::new(gpu, target_image)?;

    let loss_readback = gpu
        .buffer("color loss readback")
        .readback_for::<GpuColorTrainingStats>(1)?;

    let backward_bind_group = renderer.kernels.color_backward_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let mut encoder = gpu.create_command_encoder("compute color loss");

    // Read the fused loss without encoding any parameter update.
    crate::training::execution::record_color_backward_frame(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.resources,
        &renderer.renderer.kernels,
        &renderer.kernels,
        &backward_bind_group,
        gaussian_count,
    )?;

    record_single_value_readback(
        &mut encoder,
        renderer.resources.color_training_stats.raw(),
        &loss_readback,
        std::mem::size_of::<GpuColorTrainingStats>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let values = loss_readback.read::<GpuColorTrainingStats>(gpu).await?;

    let stats = values
        .first()
        .context("color loss readback returned no values")?;

    ensure!(
        stats.loss.is_finite(),
        "color loss is not finite: {}",
        stats.loss,
    );

    Ok(stats.loss)
}

pub(super) async fn run_forward_and_read_total_pairs(
    gpu: &GpuContext,
    renderer: &TrainingBackend,
) -> Result<TotalPairs> {
    let readback = gpu
        .buffer("total pairs readback")
        .readback_for::<TotalPairs>(1)?;

    let mut encoder = gpu.create_command_encoder("pair capacity forward test");

    crate::renderer::execution::forward(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.renderer.kernels,
        renderer.renderer.gaussian_count,
    );

    record_single_value_readback(
        &mut encoder,
        renderer.renderer.resources.total_pairs.raw(),
        &readback,
        std::mem::size_of::<TotalPairs>() as u64,
    )?;

    gpu.queue().submit(Some(encoder.finish()));

    let values = readback.read::<TotalPairs>(gpu).await?;

    Ok(values[0])
}

pub(super) async fn compute_gaussian_gradients_separated(
    gpu: &GpuContext,
    size: UVec2,
    scene: SceneUniform,
    gaussians: &[Gaussian3d],
    target_image: &TrainingImage,
) -> Result<Vec<GpuGaussianGradient>> {
    let gaussian_count = u32::try_from(gaussians.len())?;
    let capacity = TileRenderer::practical_capacity(gaussian_count)?;

    let renderer = TrainingBackend::new(
        gpu,
        TileRenderer::new_3d(
            gpu,
            gaussians,
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            capacity,
        )?,
    )?;

    let target = GpuColorTarget::new(gpu, target_image)?;

    let readback = gpu
        .buffer("separated Gaussian gradient readback")
        .readback_for::<GpuGaussianGradient>(gaussians.len())?;

    let l1_bind_group = renderer.kernels.l1_loss_bind_group(
        gpu,
        &renderer.renderer.resources,
        &renderer.resources,
        target.texture(),
    )?;

    let mut encoder = gpu.create_command_encoder("compute separated Gaussian gradients");

    crate::renderer::execution::differentiable_forward(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.renderer.kernels,
        gaussian_count,
    );

    encoder.copy_buffer_to_buffer(
        renderer.resources.zero_color_training_stats.raw(),
        0,
        renderer.resources.color_training_stats.raw(),
        0,
        std::mem::size_of::<GpuColorTrainingStats>() as u64,
    );

    crate::training::execution::encode_l1_loss(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.kernels,
        &l1_bind_group,
    )?;

    crate::renderer::execution::encode_color_backward_from_pixel_gradients(
        &mut encoder,
        &renderer.renderer.resources,
        &renderer.renderer.kernels,
        gaussian_count,
    )?;

    let byte_size = u64::from(gaussian_count)
        .checked_mul(std::mem::size_of::<GpuGaussianGradient>() as u64)
        .context("Gaussian gradient readback size overflow")?;

    encoder.copy_buffer_to_buffer(
        renderer.renderer.resources.gaussian_gradients.raw(),
        0,
        readback.raw(),
        0,
        byte_size,
    );

    gpu.queue().submit(Some(encoder.finish()));

    readback.read::<GpuGaussianGradient>(gpu).await
}
