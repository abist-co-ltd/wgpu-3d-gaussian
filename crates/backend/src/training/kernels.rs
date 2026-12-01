use super::resources::TrainingResources;
use crate::renderer::{kernels::compute_pipeline, resources::TileResources};
use anyhow::Result;
use engine::gpu::{GpuBindGroup, GpuBindGroupLayout, GpuComputePipeline, GpuContext, GpuTexture};
pub(crate) struct TrainingKernels {
    // Legacy direct-loss backward is retained only as a GPU test reference.
    #[cfg(test)]
    pub color_backward: GpuComputePipeline,
    #[cfg(test)]
    color_backward_layout: GpuBindGroupLayout,
    pub color_adam: GpuComputePipeline,
    pub color_adam_bind_group: GpuBindGroup,
    pub opacity_adam: GpuComputePipeline,
    pub opacity_adam_bind_group: GpuBindGroup,
    pub position_adam: GpuComputePipeline,
    pub position_adam_bind_group: GpuBindGroup,
    pub scale_adam: GpuComputePipeline,
    pub scale_adam_bind_group: GpuBindGroup,
    pub rotation_adam: GpuComputePipeline,
    pub rotation_adam_bind_group: GpuBindGroup,
    pub densification_stats: GpuComputePipeline,
    pub densification_stats_bind_group: GpuBindGroup,
    pub reduce_loss: GpuComputePipeline,
    pub reduce_loss_bind_group: GpuBindGroup,
    pub l1_loss: GpuComputePipeline,
    l1_loss_layout: GpuBindGroupLayout,
    pub ssim_horizontal: GpuComputePipeline,
    ssim_horizontal_layout: GpuBindGroupLayout,
    pub dssim_loss_separable: GpuComputePipeline,
    dssim_loss_separable_layout: GpuBindGroupLayout,
    pub ssim_backward_coefficients: GpuComputePipeline,
    ssim_backward_coefficients_layout: GpuBindGroupLayout,
    pub ssim_backward_blur_horizontal: GpuComputePipeline,
    ssim_backward_blur_horizontal_layout: GpuBindGroupLayout,
    pub dssim_backward_separable: GpuComputePipeline,
    dssim_backward_separable_layout: GpuBindGroupLayout,
}
impl TrainingKernels {
    pub fn new(
        gpu: &GpuContext,
        resources: &TileResources,
        training_resources: &TrainingResources,
    ) -> Result<Self> {
        #[cfg(test)]
        let color_backward_layout = gpu
            .bind_group_layout("color backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .float_texture_2d(4, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(6, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(7, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        #[cfg(test)]
        let color_backward = compute_pipeline(
            gpu,
            "color backward",
            include_str!("../tests/gradient_tests/reference_shaders/color_backward_legacy.wgsl"),
            &color_backward_layout,
        )?;
        let color_adam_layout = gpu
            .bind_group_layout("color Adam layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let color_adam_bind_group = gpu
            .bind_group("color Adam bind group", &color_adam_layout)
            .buffer(0, &training_resources.color_adam_params)
            .buffer(1, &resources.sh_dc)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &training_resources.color_adam_first_moment)
            .buffer(4, &training_resources.color_adam_second_moment)
            .build()?;
        let color_adam = compute_pipeline(
            gpu,
            "color Adam",
            include_str!("shaders/color_adam.wgsl"),
            &color_adam_layout,
        )?;
        let opacity_adam_layout = gpu
            .bind_group_layout("opacity Adam layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let opacity_adam_bind_group = gpu
            .bind_group("opacity Adam bind group", &opacity_adam_layout)
            .buffer(0, &training_resources.opacity_adam_params)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &training_resources.opacity_adam_first_moment)
            .buffer(4, &training_resources.opacity_adam_second_moment)
            .build()?;
        let opacity_adam = compute_pipeline(
            gpu,
            "opacity Adam",
            include_str!("shaders/opacity_adam.wgsl"),
            &opacity_adam_layout,
        )?;
        let position_adam_layout = gpu
            .bind_group_layout("position Adam layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let position_adam_bind_group = gpu
            .bind_group("position Adam bind group", &position_adam_layout)
            .buffer(0, &training_resources.position_adam_params)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.position_gradients)
            .buffer(3, &training_resources.position_adam_first_moment)
            .buffer(4, &training_resources.position_adam_second_moment)
            .build()?;
        let position_adam = compute_pipeline(
            gpu,
            "position Adam",
            include_str!("shaders/position_adam.wgsl"),
            &position_adam_layout,
        )?;
        let scale_adam_layout = gpu
            .bind_group_layout("scale Adam layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let scale_adam_bind_group = gpu
            .bind_group("scale Adam bind group", &scale_adam_layout)
            .buffer(0, &training_resources.scale_adam_params)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.scale_gradients)
            .buffer(3, &training_resources.scale_adam_first_moment)
            .buffer(4, &training_resources.scale_adam_second_moment)
            .build()?;
        let scale_adam = compute_pipeline(
            gpu,
            "scale Adam",
            include_str!("shaders/scale_adam.wgsl"),
            &scale_adam_layout,
        )?;
        let rotation_adam_layout = gpu
            .bind_group_layout("rotation Adam layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let rotation_adam_bind_group = gpu
            .bind_group("rotation Adam bind group", &rotation_adam_layout)
            .buffer(0, &training_resources.rotation_adam_params)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.rotation_gradients)
            .buffer(3, &training_resources.rotation_adam_first_moment)
            .buffer(4, &training_resources.rotation_adam_second_moment)
            .build()?;
        let rotation_adam = compute_pipeline(
            gpu,
            "rotation Adam",
            include_str!("shaders/rotation_adam.wgsl"),
            &rotation_adam_layout,
        )?;
        let densification_stats_layout = gpu
            .bind_group_layout("3dgs densification stats layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .uniform_buffer(4, wgpu::ShaderStages::COMPUTE)
            .build()?;
        let densification_stats_bind_group = gpu
            .bind_group(
                "3dgs densification stats bind group",
                &densification_stats_layout,
            )
            .buffer(0, &resources.visible_count)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &training_resources.densification_stats)
            .buffer(4, &training_resources.densification_stats_params)
            .build()?;
        let densification_stats = compute_pipeline(
            gpu,
            "densification stats",
            include_str!("shaders/densification_stats.wgsl"),
            &densification_stats_layout,
        )?;
        let reduce_loss_layout = gpu
            .bind_group_layout("loss reduction layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let reduce_loss_bind_group = gpu
            .bind_group("loss reduction bind group", &reduce_loss_layout)
            .buffer(0, &training_resources.loss_partials)
            .buffer(1, &training_resources.color_training_stats)
            .build()?;
        let reduce_loss = compute_pipeline(
            gpu,
            "loss reduction",
            include_str!("shaders/reduce_loss.wgsl"),
            &reduce_loss_layout,
        )?;
        let l1_loss_layout = gpu
            .bind_group_layout("L1 image loss layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .float_texture_2d(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let l1_loss = compute_pipeline(
            gpu,
            "L1 image loss",
            include_str!("shaders/l1_loss.wgsl"),
            &l1_loss_layout,
        )?;
        let ssim_horizontal_layout = gpu
            .bind_group_layout("SSIM horizontal layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .float_texture_2d(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let ssim_horizontal = compute_pipeline(
            gpu,
            "SSIM horizontal",
            include_str!("shaders/ssim_horizontal.wgsl"),
            &ssim_horizontal_layout,
        )?;
        let dssim_loss_separable_layout = gpu
            .bind_group_layout("separable DSSIM loss layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let dssim_loss_separable = compute_pipeline(
            gpu,
            "separable DSSIM loss",
            include_str!("shaders/dssim_loss_separable.wgsl"),
            &dssim_loss_separable_layout,
        )?;
        let ssim_backward_coefficients_layout = gpu
            .bind_group_layout("SSIM backward coefficients layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let ssim_backward_coefficients = compute_pipeline(
            gpu,
            "SSIM backward coefficients",
            include_str!("shaders/ssim_backward_coefficients.wgsl"),
            &ssim_backward_coefficients_layout,
        )?;
        let ssim_backward_blur_horizontal_layout = gpu
            .bind_group_layout("SSIM backward horizontal blur layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let ssim_backward_blur_horizontal = compute_pipeline(
            gpu,
            "SSIM backward horizontal blur",
            include_str!("shaders/ssim_backward_blur_horizontal.wgsl"),
            &ssim_backward_blur_horizontal_layout,
        )?;
        let dssim_backward_separable_layout = gpu
            .bind_group_layout("separable DSSIM backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .float_texture_2d(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let dssim_backward_separable = compute_pipeline(
            gpu,
            "separable DSSIM backward",
            include_str!("shaders/dssim_backward_separable.wgsl"),
            &dssim_backward_separable_layout,
        )?;
        Ok(Self {
            #[cfg(test)]
            color_backward,
            #[cfg(test)]
            color_backward_layout,
            color_adam,
            color_adam_bind_group,
            opacity_adam,
            opacity_adam_bind_group,
            position_adam,
            position_adam_bind_group,
            scale_adam,
            scale_adam_bind_group,
            rotation_adam,
            rotation_adam_bind_group,
            densification_stats,
            densification_stats_bind_group,
            reduce_loss,
            reduce_loss_bind_group,
            l1_loss,
            l1_loss_layout,
            ssim_horizontal,
            ssim_horizontal_layout,
            dssim_loss_separable,
            dssim_loss_separable_layout,
            ssim_backward_coefficients,
            ssim_backward_coefficients_layout,
            ssim_backward_blur_horizontal,
            ssim_backward_blur_horizontal_layout,
            dssim_backward_separable,
            dssim_backward_separable_layout,
        })
    }
    #[cfg(test)]
    pub fn color_backward_bind_group(
        &self,
        gpu: &GpuContext,
        resources: &TileResources,
        training_resources: &TrainingResources,
        target: &GpuTexture,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group("color backward bind group", &self.color_backward_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.tile_ranges)
            .buffer(3, &resources.pair_values_a)
            .texture_view(4, target)
            .buffer(5, &resources.total_pairs)
            .buffer(6, &resources.gaussian_gradients)
            .buffer(7, &training_resources.color_training_stats)
            .build()
    }
    pub fn l1_loss_bind_group(
        &self,
        gpu: &GpuContext,
        resources: &TileResources,
        training_resources: &TrainingResources,
        target: &GpuTexture,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group("L1 image loss bind group", &self.l1_loss_layout)
            .buffer(0, &training_resources.image_loss_params)
            .buffer(1, &resources.training_rendered_pixels)
            .texture_view(2, target)
            .buffer(3, &resources.pixel_gradients)
            .buffer(4, &training_resources.loss_partials)
            .build()
    }
    pub fn ssim_horizontal_bind_group(
        &self,
        gpu: &GpuContext,
        resources: &TileResources,
        training_resources: &TrainingResources,
        target: &GpuTexture,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group("SSIM horizontal bind group", &self.ssim_horizontal_layout)
            .buffer(0, &training_resources.image_loss_params)
            .buffer(1, &resources.training_rendered_pixels)
            .texture_view(2, target)
            .buffer(3, &training_resources.ssim_horizontal_moments)
            .build()
    }
    pub fn dssim_loss_separable_bind_group(
        &self,
        gpu: &GpuContext,
        training_resources: &TrainingResources,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group(
            "separable DSSIM loss bind group",
            &self.dssim_loss_separable_layout,
        )
        .buffer(0, &training_resources.image_loss_params)
        .buffer(1, &training_resources.ssim_horizontal_moments)
        .buffer(2, &training_resources.loss_partials)
        .build()
    }
    pub fn ssim_backward_coefficients_bind_group(
        &self,
        gpu: &GpuContext,
        training_resources: &TrainingResources,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group(
            "SSIM backward coefficients bind group",
            &self.ssim_backward_coefficients_layout,
        )
        .buffer(0, &training_resources.image_loss_params)
        .buffer(1, &training_resources.ssim_horizontal_moments)
        .buffer(2, &training_resources.ssim_backward_coefficients)
        .build()
    }
    pub fn ssim_backward_blur_horizontal_bind_group(
        &self,
        gpu: &GpuContext,
        training_resources: &TrainingResources,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group(
            "SSIM backward horizontal blur bind group",
            &self.ssim_backward_blur_horizontal_layout,
        )
        .buffer(0, &training_resources.image_loss_params)
        .buffer(1, &training_resources.ssim_backward_coefficients)
        .buffer(2, &training_resources.ssim_backward_horizontal)
        .build()
    }
    pub fn dssim_backward_separable_bind_group(
        &self,
        gpu: &GpuContext,
        resources: &TileResources,
        training_resources: &TrainingResources,
        target: &GpuTexture,
    ) -> Result<GpuBindGroup> {
        gpu.bind_group(
            "separable DSSIM backward bind group",
            &self.dssim_backward_separable_layout,
        )
        .buffer(0, &training_resources.image_loss_params)
        .buffer(1, &resources.training_rendered_pixels)
        .texture_view(2, target)
        .buffer(3, &training_resources.ssim_backward_horizontal)
        .buffer(4, &resources.pixel_gradients)
        .build()
    }
}
