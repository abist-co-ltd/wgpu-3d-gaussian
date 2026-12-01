//! Explicit command ordering for rendering and spatial derivatives.

use super::backward_types::GpuGaussianGradient;
use super::{
    kernels::TileKernels,
    resources::TileResources,
    types::{RADIX_PASSES, WORKGROUP_SIZE, ceil_div},
};
use anyhow::{Context, Result};
use std::mem::size_of;

const INDIRECT_STRIDE: u64 = 16;

pub(crate) fn tile_data(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) {
    preprocess(encoder, resources, kernels, gaussian_count);
    pair_counts(encoder, resources, kernels);
    duplicate_pairs(encoder, resources, kernels);
    radix_sort(encoder, resources, kernels);
    tile_ranges(encoder, resources, kernels);
}

pub(crate) fn forward(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) {
    tile_data(encoder, resources, kernels, gaussian_count);
    composite(encoder, resources, kernels);
}

/// Test helper for preallocated scenes; training uses the capacity gate instead.
#[cfg(test)]
pub(crate) fn differentiable_forward(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) {
    prepare_pair_counts(encoder, resources, kernels, gaussian_count);
    differentiable_forward_from_counts(encoder, resources, kernels);
}

/// Computes the current view's exact demand before allocating or writing pair entries.
pub(crate) fn prepare_pair_counts(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) {
    preprocess(encoder, resources, kernels, gaussian_count);
    pair_counts(encoder, resources, kernels);
}

/// Continues from validated counts; no model updates may intervene after counting.
pub(crate) fn differentiable_forward_from_counts(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
) {
    duplicate_pairs(encoder, resources, kernels);
    radix_sort(encoder, resources, kernels);
    tile_ranges(encoder, resources, kernels);
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("training forward"),
        timestamp_writes: None,
    });
    pass.set_pipeline(kernels.differentiable_raster.raw());
    pass.set_bind_group(0, kernels.differentiable_raster_bind_group.raw(), &[]);
    pass.dispatch_workgroups(resources.tiles.x, resources.tiles.y, 1);
}

pub(crate) fn backward(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    encode_color_backward_from_pixel_gradients(encoder, resources, kernels, gaussian_count)?;
    encode_position_backward(encoder, kernels, gaussian_count)?;
    encode_cov2d_backward(encoder, kernels, gaussian_count)?;
    encode_cov_position_backward(encoder, kernels, gaussian_count)?;
    encode_cov3d_backward(encoder, kernels, gaussian_count)?;
    encode_scale_backward(encoder, kernels, gaussian_count)?;
    encode_rotation_backward(encoder, kernels, gaussian_count)?;
    Ok(())
}

pub(crate) fn present(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    view: &wgpu::TextureView,
) {
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some("present tile image"),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view,
            resolve_target: None,
            depth_slice: None,
            ops: wgpu::Operations {
                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                store: wgpu::StoreOp::Store,
            },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_pipeline(kernels.present.raw());
    pass.set_bind_group(0, kernels.present_bind_group.raw(), &[]);
    pass.draw(0..3, 0..1);
}

fn preprocess(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
    gaussian_count: u32,
) {
    encoder.copy_buffer_to_buffer(
        resources.zero.raw(),
        0,
        resources.visible_count.raw(),
        0,
        std::mem::size_of::<u32>() as u64,
    );
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("project and cull Gaussians"),
        timestamp_writes: None,
    });
    pass.set_pipeline(kernels.preprocess.raw());
    pass.set_bind_group(0, kernels.preprocess_bind_group.raw(), &[]);
    pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
}

fn pair_counts(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
) {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prepare prefix-scan dispatches"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.build_prefix_args.raw());
        pass.set_bind_group(0, kernels.build_prefix_args_bind_group.raw(), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    for (level, label) in [
        "prefix scan: visible Gaussians",
        "prefix scan: level 1 blocks",
        "prefix scan: level 2 blocks",
    ]
    .into_iter()
    .enumerate()
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.scan.raw());
        pass.set_bind_group(0, kernels.scan_bind_groups[level].raw(), &[]);
        pass.dispatch_workgroups_indirect(
            resources.prefix_dispatch_args.raw(),
            INDIRECT_STRIDE * level as u64,
        );
    }
    for (level, label) in [
        "prefix scan: propagate level 2",
        "prefix scan: propagate level 1",
    ]
    .into_iter()
    .enumerate()
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.add_block_offsets.raw());
        pass.set_bind_group(0, kernels.add_bind_groups[level].raw(), &[]);
        pass.dispatch_workgroups_indirect(
            resources.prefix_dispatch_args.raw(),
            INDIRECT_STRIDE * (level as u64 + 3),
        );
    }
    refresh_total_pairs(encoder, kernels);
}

/// Refreshes capacity-dependent counters after growth, preserving the prefix scan.
pub(crate) fn refresh_total_pairs(encoder: &mut wgpu::CommandEncoder, kernels: &TileKernels) {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("count tile-depth pairs"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.build_total_pairs.raw());
        pass.set_bind_group(0, kernels.build_total_pairs_bind_group.raw(), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
}

fn duplicate_pairs(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
) {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("duplicate Gaussians into touched tiles"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.duplicate.raw());
        pass.set_bind_group(0, kernels.duplicate_bind_group.raw(), &[]);
        pass.dispatch_workgroups_indirect(resources.prefix_dispatch_args.raw(), 0);
    }
}

fn radix_sort(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
) {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("prepare radix-sort dispatches"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.build_radix_args.raw());
        pass.set_bind_group(0, kernels.build_radix_args_bind_group.raw(), &[]);
        pass.dispatch_workgroups(1, 1, 1);
    }
    for pass_index in 0..RADIX_PASSES {
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("radix {pass_index}: histogram")),
                timestamp_writes: None,
            });
            pass.set_pipeline(kernels.radix_hist.raw());
            pass.set_bind_group(0, kernels.radix_hist_bind_groups[pass_index].raw(), &[]);
            pass.dispatch_workgroups_indirect(resources.radix_dispatch_args.raw(), 0);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(&format!("radix {pass_index}: scatter")),
                timestamp_writes: None,
            });
            pass.set_pipeline(kernels.radix_scatter.raw());
            pass.set_bind_group(0, kernels.radix_scatter_bind_groups[pass_index].raw(), &[]);
            pass.dispatch_workgroups_indirect(resources.radix_dispatch_args.raw(), 0);
        }
    }
}

fn tile_ranges(
    encoder: &mut wgpu::CommandEncoder,
    resources: &TileResources,
    kernels: &TileKernels,
) {
    let tile_count = resources.tiles.x * resources.tiles.y;
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("clear tile ranges"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.clear_tile_ranges.raw());
        pass.set_bind_group(0, kernels.clear_tile_ranges_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(tile_count, WORKGROUP_SIZE), 1, 1);
    }
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("find sorted range for each tile"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.build_tile_ranges.raw());
        pass.set_bind_group(0, kernels.build_tile_ranges_bind_group.raw(), &[]);
        pass.dispatch_workgroups_indirect(resources.tile_range_dispatch_args.raw(), 0);
    }
}

fn composite(encoder: &mut wgpu::CommandEncoder, resources: &TileResources, kernels: &TileKernels) {
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
        label: Some("alpha composite tiles"),
        timestamp_writes: None,
    });
    pass.set_pipeline(kernels.tile_render.raw());
    pass.set_bind_group(0, kernels.tile_render_bind_group.raw(), &[]);
    pass.dispatch_workgroups(resources.tiles.x, resources.tiles.y, 1);
}

pub(crate) fn encode_color_backward_from_pixel_gradients<'a>(
    encoder: &mut wgpu::CommandEncoder,
    resources: &'a TileResources,
    kernels: &'a TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    let gaussian_gradient_byte_size = u64::from(gaussian_count)
        .checked_mul(size_of::<GpuGaussianGradient>() as u64)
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
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute color gradients from pixel gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.color_backward_from_pixel_gradients.raw());
        pass.set_bind_group(
            0,
            kernels.color_backward_from_pixel_gradients_bind_group.raw(),
            &[],
        );
        pass.dispatch_workgroups(resources.tiles.x, resources.tiles.y, 1);
    };

    Ok(())
}
pub(crate) fn encode_cov2d_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("convert conic gradients to cov2d gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.cov2d_backward.raw());
        pass.set_bind_group(0, kernels.cov2d_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_cov3d_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("convert cov2d gradients to cov3d gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.cov3d_backward.raw());
        pass.set_bind_group(0, kernels.cov3d_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_cov_position_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("add covariance position gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.cov_position_backward.raw());
        pass.set_bind_group(0, kernels.cov_position_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_position_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute position gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.position_backward.raw());
        pass.set_bind_group(0, kernels.position_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_rotation_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute rotation gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.rotation_backward.raw());
        pass.set_bind_group(0, kernels.rotation_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
pub(crate) fn encode_scale_backward(
    encoder: &mut wgpu::CommandEncoder,
    kernels: &TileKernels,
    gaussian_count: u32,
) -> Result<()> {
    {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute log-scale gradients"),
            timestamp_writes: None,
        });
        pass.set_pipeline(kernels.scale_backward.raw());
        pass.set_bind_group(0, kernels.scale_backward_bind_group.raw(), &[]);
        pass.dispatch_workgroups(ceil_div(gaussian_count, WORKGROUP_SIZE), 1, 1);
    };

    Ok(())
}
