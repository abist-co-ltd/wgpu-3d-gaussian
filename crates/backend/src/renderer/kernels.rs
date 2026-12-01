use anyhow::{Result, anyhow};
use engine::gpu::{
    GpuBindGroup, GpuBindGroupLayout, GpuComputePipeline, GpuContext, GpuRenderPipeline,
};

use super::{resources::TileResources, types::RADIX_PASSES};

pub struct TileKernels {
    pub preprocess: GpuComputePipeline,
    pub preprocess_bind_group: GpuBindGroup,

    pub build_prefix_args: GpuComputePipeline,
    pub build_prefix_args_bind_group: GpuBindGroup,
    pub scan: GpuComputePipeline,
    pub scan_bind_groups: [GpuBindGroup; 3],
    pub add_block_offsets: GpuComputePipeline,
    pub add_bind_groups: [GpuBindGroup; 2],
    pub build_total_pairs: GpuComputePipeline,
    pub build_total_pairs_bind_group: GpuBindGroup,

    pub duplicate: GpuComputePipeline,
    pub duplicate_bind_group: GpuBindGroup,

    pub build_radix_args: GpuComputePipeline,
    pub build_radix_args_bind_group: GpuBindGroup,
    pub radix_hist: GpuComputePipeline,
    pub radix_hist_bind_groups: [GpuBindGroup; RADIX_PASSES],
    pub radix_scatter: GpuComputePipeline,
    pub radix_scatter_bind_groups: [GpuBindGroup; RADIX_PASSES],

    pub clear_tile_ranges: GpuComputePipeline,
    pub clear_tile_ranges_bind_group: GpuBindGroup,
    pub build_tile_ranges: GpuComputePipeline,
    pub build_tile_ranges_bind_group: GpuBindGroup,

    pub tile_render: GpuComputePipeline,
    pub tile_render_bind_group: GpuBindGroup,

    pub present: GpuRenderPipeline,
    pub present_bind_group: GpuBindGroup,

    pub position_backward: GpuComputePipeline,
    pub position_backward_bind_group: GpuBindGroup,

    pub cov2d_backward: GpuComputePipeline,
    pub cov2d_backward_bind_group: GpuBindGroup,

    pub cov3d_backward: GpuComputePipeline,
    pub cov3d_backward_bind_group: GpuBindGroup,

    pub scale_backward: GpuComputePipeline,
    pub scale_backward_bind_group: GpuBindGroup,

    pub rotation_backward: GpuComputePipeline,
    pub rotation_backward_bind_group: GpuBindGroup,

    pub cov_position_backward: GpuComputePipeline,
    pub cov_position_backward_bind_group: GpuBindGroup,

    pub differentiable_raster: GpuComputePipeline,
    pub differentiable_raster_bind_group: GpuBindGroup,

    pub color_backward_from_pixel_gradients: GpuComputePipeline,

    pub color_backward_from_pixel_gradients_bind_group: GpuBindGroup,
}

impl TileKernels {
    pub fn new(
        gpu: &GpuContext,
        resources: &TileResources,
        surface_format: wgpu::TextureFormat,
    ) -> Result<Self> {
        let preprocess_layout = gpu
            .bind_group_layout("3dgs preprocess layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, true)
            .build()?;
        let preprocess_bind_group = gpu
            .bind_group("3dgs preprocess bind group", &preprocess_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.preprocess_outputs)
            .buffer(3, &resources.tiles_touched)
            .buffer(4, &resources.visible_count)
            .buffer(5, &resources.sh_dc)
            .build()?;
        let preprocess_source = include_str!("shaders/preprocess_3d.wgsl");
        let preprocess = compute_pipeline(
            gpu,
            "3dgs preprocess",
            preprocess_source,
            &preprocess_layout,
        )?;

        let build_prefix_args_layout = gpu
            .bind_group_layout("build prefix args layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let build_prefix_args_bind_group = gpu
            .bind_group("build prefix args bind group", &build_prefix_args_layout)
            .buffer(0, &resources.visible_count)
            .buffer(1, &resources.prefix_dispatch_args)
            .buffer(2, &resources.prefix_counts)
            .build()?;
        let build_prefix_args = compute_pipeline(
            gpu,
            "build prefix args",
            include_str!("shaders/build_dispatch_args.wgsl"),
            &build_prefix_args_layout,
        )?;

        let scan_layout = gpu
            .bind_group_layout("prefix scan layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let scan_bind_groups = [
            gpu.bind_group("prefix scan level 0", &scan_layout)
                .buffer(0, &resources.prefix_level_params[0])
                .buffer(1, &resources.prefix_counts)
                .buffer(2, &resources.tiles_touched)
                .buffer(3, &resources.offsets0)
                .buffer(4, &resources.block_sums0)
                .build()?,
            gpu.bind_group("prefix scan level 1", &scan_layout)
                .buffer(0, &resources.prefix_level_params[1])
                .buffer(1, &resources.prefix_counts)
                .buffer(2, &resources.block_sums0)
                .buffer(3, &resources.offsets1)
                .buffer(4, &resources.block_sums1)
                .build()?,
            gpu.bind_group("prefix scan level 2", &scan_layout)
                .buffer(0, &resources.prefix_level_params[2])
                .buffer(1, &resources.prefix_counts)
                .buffer(2, &resources.block_sums1)
                .buffer(3, &resources.offsets2)
                .buffer(4, &resources.block_sums2)
                .build()?,
        ];
        let scan = compute_pipeline(
            gpu,
            "exclusive prefix scan",
            include_str!("shaders/scan_exclusive_level.wgsl"),
            &scan_layout,
        )?;

        let add_layout = gpu
            .bind_group_layout("add block offsets layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .build()?;
        let add_bind_groups = [
            gpu.bind_group("add offsets level 1", &add_layout)
                .buffer(0, &resources.prefix_level_params[1])
                .buffer(1, &resources.prefix_counts)
                .buffer(2, &resources.offsets1)
                .buffer(3, &resources.offsets2)
                .build()?,
            gpu.bind_group("add offsets level 0", &add_layout)
                .buffer(0, &resources.prefix_level_params[0])
                .buffer(1, &resources.prefix_counts)
                .buffer(2, &resources.offsets0)
                .buffer(3, &resources.offsets1)
                .build()?,
        ];
        let add_block_offsets = compute_pipeline(
            gpu,
            "add block offsets",
            include_str!("shaders/add_block_offsets.wgsl"),
            &add_layout,
        )?;

        let total_pairs_layout = gpu
            .bind_group_layout("build total pairs layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .uniform_buffer(3, wgpu::ShaderStages::COMPUTE)
            .build()?;
        let build_total_pairs_bind_group = gpu
            .bind_group("build total pairs bind group", &total_pairs_layout)
            .buffer(0, &resources.prefix_counts)
            .buffer(1, &resources.block_sums1)
            .buffer(2, &resources.total_pairs)
            .buffer(3, &resources.pair_count_params)
            .build()?;
        let build_total_pairs = compute_pipeline(
            gpu,
            "build total pairs",
            include_str!("shaders/build_total_pairs.wgsl"),
            &total_pairs_layout,
        )?;

        let duplicate_layout = gpu
            .bind_group_layout("duplicate pairs layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let duplicate_bind_group = gpu
            .bind_group("duplicate pairs bind group", &duplicate_layout)
            .buffer(0, &resources.duplicate_params)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.offsets0)
            .buffer(3, &resources.pair_keys_a)
            .buffer(4, &resources.pair_values_a)
            .buffer(5, &resources.visible_count)
            .build()?;
        let duplicate = compute_pipeline(
            gpu,
            "duplicate tile-depth pairs",
            include_str!("shaders/duplicate.wgsl"),
            &duplicate_layout,
        )?;

        let build_radix_args_layout = gpu
            .bind_group_layout("build radix args layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let build_radix_args_bind_group = gpu
            .bind_group("build radix args bind group", &build_radix_args_layout)
            .buffer(0, &resources.total_pairs)
            .buffer(1, &resources.radix_params)
            .buffer(2, &resources.radix_dispatch_args)
            .buffer(3, &resources.tile_range_dispatch_args)
            .build()?;
        let build_radix_args = compute_pipeline(
            gpu,
            "build radix args",
            include_str!("shaders/build_radix_args.wgsl"),
            &build_radix_args_layout,
        )?;

        let radix_hist_layout = gpu
            .bind_group_layout("radix histogram layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let radix_hist = compute_pipeline(
            gpu,
            "radix histogram",
            include_str!("shaders/radix_hist.wgsl"),
            &radix_hist_layout,
        )?;
        let radix_hist_bind_groups = array_from_fn(|pass| {
            let keys = if pass % 2 == 0 {
                &resources.pair_keys_a
            } else {
                &resources.pair_keys_b
            };

            gpu.bind_group(format!("radix histogram pass {pass}"), &radix_hist_layout)
                .buffer(0, &resources.radix_pass_indices[pass])
                .buffer(1, &resources.radix_params)
                .buffer(2, keys)
                .buffer(3, &resources.radix_histograms)
                .build()
        })?;

        let radix_scatter_layout = gpu
            .bind_group_layout("radix scatter layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, false)
            .storage_buffer(6, wgpu::ShaderStages::COMPUTE, true)
            .build()?;
        let radix_scatter = compute_pipeline(
            gpu,
            "radix scatter",
            include_str!("shaders/radix_scatter.wgsl"),
            &radix_scatter_layout,
        )?;
        let radix_scatter_bind_groups = array_from_fn(|pass| {
            let (keys_in, keys_out, values_in, values_out) = if pass % 2 == 0 {
                (
                    &resources.pair_keys_a,
                    &resources.pair_keys_b,
                    &resources.pair_values_a,
                    &resources.pair_values_b,
                )
            } else {
                (
                    &resources.pair_keys_b,
                    &resources.pair_keys_a,
                    &resources.pair_values_b,
                    &resources.pair_values_a,
                )
            };

            gpu.bind_group(format!("radix scatter pass {pass}"), &radix_scatter_layout)
                .buffer(0, &resources.radix_pass_indices[pass])
                .buffer(1, &resources.radix_params)
                .buffer(2, keys_in)
                .buffer(3, keys_out)
                .buffer(4, values_in)
                .buffer(5, values_out)
                .buffer(6, &resources.radix_histograms)
                .build()
        })?;

        let clear_tile_ranges_layout = gpu
            .bind_group_layout("clear tile ranges layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let clear_tile_ranges_bind_group = gpu
            .bind_group("clear tile ranges bind group", &clear_tile_ranges_layout)
            .buffer(0, &resources.tile_range_params)
            .buffer(1, &resources.tile_ranges)
            .build()?;
        let clear_tile_ranges = compute_pipeline(
            gpu,
            "clear tile ranges",
            include_str!("shaders/clear_tile_ranges.wgsl"),
            &clear_tile_ranges_layout,
        )?;

        let build_tile_ranges_layout = gpu
            .bind_group_layout("build tile ranges layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .uniform_buffer(1, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;
        let build_tile_ranges_bind_group = gpu
            .bind_group("build tile ranges bind group", &build_tile_ranges_layout)
            .buffer(0, &resources.total_pairs)
            .buffer(1, &resources.tile_range_params)
            .buffer(2, &resources.pair_keys_a)
            .buffer(3, &resources.tile_ranges)
            .build()?;
        let build_tile_ranges = compute_pipeline(
            gpu,
            "build tile ranges",
            include_str!("shaders/tile_range.wgsl"),
            &build_tile_ranges_layout,
        )?;

        let tile_render_layout = gpu
            .bind_group_layout("tile composite layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .storage_texture_2d(
                4,
                wgpu::ShaderStages::COMPUTE,
                wgpu::StorageTextureAccess::WriteOnly,
                wgpu::TextureFormat::Rgba8Unorm,
            )
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, true)
            .build()?;
        let tile_render_bind_group = gpu
            .bind_group("tile composite bind group", &tile_render_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.tile_ranges)
            .buffer(3, &resources.pair_values_a)
            .texture_view(4, &resources.output)
            .buffer(5, &resources.total_pairs)
            .build()?;
        let tile_render = compute_pipeline(
            gpu,
            "tile composite",
            include_str!("shaders/tile_render.wgsl"),
            &tile_render_layout,
        )?;

        let present_layout = gpu
            .bind_group_layout("tile present layout")
            .float_texture_2d(0, wgpu::ShaderStages::FRAGMENT, false)
            .build()?;
        let present_bind_group = gpu
            .bind_group("tile present bind group", &present_layout)
            .texture_view(0, &resources.output)
            .build()?;
        let present_pipeline_layout = gpu
            .pipeline_layout("tile present pipeline layout")
            .bind_group_layout(&present_layout)
            .build()?;
        let present_shader = gpu
            .shader("tile present shader")
            .wgsl(include_str!("shaders/present.wgsl"));
        let present = gpu
            .render_pipeline("tile present")
            .shader(&present_shader)
            .layout(&present_pipeline_layout)
            .vertex_entry("vs_main")
            .fragment_entry("fs_main")
            .color_target(surface_format)
            .build()?;

        let position_backward_layout = gpu
            .bind_group_layout("position backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let position_backward_bind_group = gpu
            .bind_group("position backward bind group", &position_backward_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &resources.position_gradients)
            .build()?;

        let position_backward = compute_pipeline(
            gpu,
            "position backward",
            include_str!("shaders/position_backward.wgsl"),
            &position_backward_layout,
        )?;

        let cov2d_backward_layout = gpu
            .bind_group_layout("cov2d backward layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let cov2d_backward_bind_group = gpu
            .bind_group("cov2d backward bind group", &cov2d_backward_layout)
            .buffer(0, &resources.preprocess_outputs)
            .buffer(1, &resources.total_pairs)
            .buffer(2, &resources.gaussian_gradients)
            .build()?;

        let cov2d_backward = compute_pipeline(
            gpu,
            "cov2d backward",
            include_str!("shaders/cov2d_backward.wgsl"),
            &cov2d_backward_layout,
        )?;

        let cov3d_backward_layout = gpu
            .bind_group_layout("cov3d backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let cov3d_backward_bind_group = gpu
            .bind_group("cov3d backward bind group", &cov3d_backward_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &resources.cov3d_gradients)
            .build()?;

        let cov3d_backward = compute_pipeline(
            gpu,
            "cov3d backward",
            include_str!("shaders/cov3d_backward.wgsl"),
            &cov3d_backward_layout,
        )?;

        let scale_backward_layout = gpu
            .bind_group_layout("scale backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let scale_backward_bind_group = gpu
            .bind_group("scale backward bind group", &scale_backward_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.cov3d_gradients)
            .buffer(3, &resources.scale_gradients)
            .build()?;

        let scale_backward = compute_pipeline(
            gpu,
            "scale backward",
            include_str!("shaders/scale_backward.wgsl"),
            &scale_backward_layout,
        )?;

        let rotation_backward_layout = gpu
            .bind_group_layout("rotation backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let rotation_backward_bind_group = gpu
            .bind_group("rotation backward bind group", &rotation_backward_layout)
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.cov3d_gradients)
            .buffer(3, &resources.rotation_gradients)
            .build()?;

        let rotation_backward = compute_pipeline(
            gpu,
            "rotation backward",
            include_str!("shaders/rotation_backward.wgsl"),
            &rotation_backward_layout,
        )?;

        let cov_position_backward_layout = gpu
            .bind_group_layout("covariance position backward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let cov_position_backward_bind_group = gpu
            .bind_group(
                "covariance position backward bind group",
                &cov_position_backward_layout,
            )
            .buffer(0, &resources.scene)
            .buffer(1, &resources.gaussians)
            .buffer(2, &resources.gaussian_gradients)
            .buffer(3, &resources.position_gradients)
            .build()?;

        let cov_position_backward = compute_pipeline(
            gpu,
            "covariance position backward",
            include_str!("shaders/cov_position_backward.wgsl"),
            &cov_position_backward_layout,
        )?;

        let differentiable_raster_layout = gpu
            .bind_group_layout("3dgs training forward layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let differentiable_raster_bind_group = gpu
            .bind_group(
                "3dgs training forward bind group",
                &differentiable_raster_layout,
            )
            .buffer(0, &resources.scene)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.tile_ranges)
            .buffer(3, &resources.pair_values_a)
            .buffer(4, &resources.total_pairs)
            .buffer(5, &resources.training_rendered_pixels)
            .build()?;

        let differentiable_raster = compute_pipeline(
            gpu,
            "3dgs training forward",
            include_str!("shaders/differentiable_raster.wgsl"),
            &differentiable_raster_layout,
        )?;

        let color_backward_from_pixel_gradients_layout = gpu
            .bind_group_layout("color backward from pixel gradients layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .storage_buffer(1, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(2, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(3, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(4, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(5, wgpu::ShaderStages::COMPUTE, true)
            .storage_buffer(6, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let color_backward_from_pixel_gradients_bind_group = gpu
            .bind_group(
                "color backward from pixel gradients bind group",
                &color_backward_from_pixel_gradients_layout,
            )
            .buffer(0, &resources.scene)
            .buffer(1, &resources.preprocess_outputs)
            .buffer(2, &resources.tile_ranges)
            .buffer(3, &resources.pair_values_a)
            .buffer(4, &resources.pixel_gradients)
            .buffer(5, &resources.total_pairs)
            .buffer(6, &resources.gaussian_gradients)
            .build()?;

        let color_backward_from_pixel_gradients = compute_pipeline(
            gpu,
            "color backward from pixel gradients",
            include_str!("shaders/color_backward_from_pixel_gradients.wgsl"),
            &color_backward_from_pixel_gradients_layout,
        )?;

        Ok(Self {
            preprocess,
            preprocess_bind_group,
            build_prefix_args,
            build_prefix_args_bind_group,
            scan,
            scan_bind_groups,
            add_block_offsets,
            add_bind_groups,
            build_total_pairs,
            build_total_pairs_bind_group,
            duplicate,
            duplicate_bind_group,
            build_radix_args,
            build_radix_args_bind_group,
            radix_hist,
            radix_hist_bind_groups,
            radix_scatter,
            radix_scatter_bind_groups,
            clear_tile_ranges,
            clear_tile_ranges_bind_group,
            build_tile_ranges,
            build_tile_ranges_bind_group,
            tile_render,
            tile_render_bind_group,

            present,
            present_bind_group,

            position_backward,
            position_backward_bind_group,

            cov2d_backward,
            cov2d_backward_bind_group,
            cov3d_backward_bind_group,
            cov3d_backward,
            scale_backward,
            scale_backward_bind_group,
            rotation_backward,
            rotation_backward_bind_group,
            cov_position_backward,
            cov_position_backward_bind_group,

            differentiable_raster,
            differentiable_raster_bind_group,
            color_backward_from_pixel_gradients,
            color_backward_from_pixel_gradients_bind_group,
        })
    }
}

pub(crate) fn compute_pipeline(
    gpu: &GpuContext,
    label: &str,
    source: &str,
    bind_group_layout: &GpuBindGroupLayout,
) -> Result<GpuComputePipeline> {
    let pipeline_layout = gpu
        .pipeline_layout(format!("{label} pipeline layout"))
        .bind_group_layout(bind_group_layout)
        .build()?;
    let shader = gpu.shader(format!("{label} shader")).wgsl(source);

    gpu.compute_pipeline(label)
        .shader(&shader)
        .layout(&pipeline_layout)
        .entry("main")
        .build()
}

fn array_from_fn<T, const N: usize>(mut create: impl FnMut(usize) -> Result<T>) -> Result<[T; N]> {
    let mut values = Vec::with_capacity(N);
    for index in 0..N {
        values.push(create(index)?);
    }

    values
        .try_into()
        .map_err(|_| anyhow!("failed to build fixed-size array of length {N}"))
}
