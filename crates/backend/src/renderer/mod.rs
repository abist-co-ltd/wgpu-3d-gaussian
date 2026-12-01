//! Rendering and spatial derivatives. Parameters live here; optimizer state belongs to training.

pub mod backward_types;
pub mod camera;
pub(crate) mod execution;
pub(crate) mod kernels;
pub(crate) mod resources;
pub mod types;
pub use camera::OrbitCamera;

use anyhow::{Context, Result, ensure};
use engine::{
    app::FrameContext,
    gpu::{GpuBuffer, GpuContext, PendingGpuReadback},
};
use glam::UVec2;
use std::mem::size_of;

use crate::renderer::types::{SceneUniform, TotalPairs};
use kernels::TileKernels;
pub use resources::TileRendererCapacity;
use resources::TileResources;
use splat::model::{Gaussian3d, validate_gaussians};

/// Owns spatial parameters, render scratch buffers, and spatial derivative pipelines.
///
/// Pair-capacity feedback is asynchronous and applied before encoding a later frame.
pub struct TileRenderer {
    pub(crate) resources: TileResources,
    pub(crate) kernels: TileKernels,
    pub(crate) gaussian_count: u32,
    pub(crate) pending_pair_readback: Option<PendingGpuReadback<TotalPairs>>,
    pub(crate) surface_format: wgpu::TextureFormat,
}

impl TileRenderer {
    /// Logical resource sizes, excluding driver overhead and transient allocations.
    pub fn tracked_memory(&self, shared: Option<&Self>) -> (u64, u64) {
        let buffers = [
            &self.resources.scene,
            &self.resources.gaussians,
            &self.resources.sh_dc,
            &self.resources.preprocess_outputs,
            &self.resources.tiles_touched,
            &self.resources.visible_count,
            &self.resources.zero,
            &self.resources.prefix_dispatch_args,
            &self.resources.prefix_counts,
            &self.resources.offsets0,
            &self.resources.block_sums0,
            &self.resources.offsets1,
            &self.resources.block_sums1,
            &self.resources.offsets2,
            &self.resources.block_sums2,
            &self.resources.pair_count_params,
            &self.resources.duplicate_params,
            &self.resources.total_pairs,
            &self.resources.pair_keys_a,
            &self.resources.pair_keys_b,
            &self.resources.pair_values_a,
            &self.resources.pair_values_b,
            &self.resources.radix_params,
            &self.resources.radix_dispatch_args,
            &self.resources.tile_range_dispatch_args,
            &self.resources.radix_histograms,
            &self.resources.tile_range_params,
            &self.resources.tile_ranges,
            &self.resources.position_gradients,
            &self.resources.gaussian_gradients,
            &self.resources.zero_gaussian_gradients,
            &self.resources.cov3d_gradients,
            &self.resources.scale_gradients,
            &self.resources.rotation_gradients,
            &self.resources.training_rendered_pixels,
            &self.resources.pixel_gradients,
        ];
        let mut total = 0u64;
        let mut largest = 0u64;
        for buffer in buffers
            .into_iter()
            .chain(self.resources.prefix_level_params.iter())
            .chain(self.resources.radix_pass_indices.iter())
        {
            if let Some(source) = shared {
                if buffer.raw() == source.resources.gaussians.raw()
                    || buffer.raw() == source.resources.sh_dc.raw()
                {
                    continue;
                }
            }
            total += buffer.size();
            if buffer.usage().contains(wgpu::BufferUsages::STORAGE) {
                largest = largest.max(buffer.size());
            }
        }
        total += u64::from(self.resources.size.x) * u64::from(self.resources.size.y) * 4;
        if self.pending_pair_readback.is_some() {
            total += size_of::<TotalPairs>() as u64;
        }
        (total, largest)
    }

    /// Uploads a static population and separates SH DC into its trainable buffer.
    ///
    /// The device must support the shader features, including subgroups. Capacity and
    /// resource dimensions are validated during allocation.
    pub fn new_3d(
        gpu: &GpuContext,
        gaussians: &[Gaussian3d],
        initial_scene: SceneUniform,
        size: UVec2,
        surface_format: wgpu::TextureFormat,
        capacity: TileRendererCapacity,
    ) -> Result<Self> {
        let sh_dc = gaussians
            .iter()
            .map(|gaussian| [gaussian.sh[0], gaussian.sh[1], gaussian.sh[2], 0.0])
            .collect::<Vec<_>>();

        Self::new(
            gpu,
            gaussians,
            &sh_dc,
            initial_scene,
            size,
            surface_format,
            capacity,
        )
    }

    fn new<T: bytemuck::Pod>(
        gpu: &GpuContext,
        gaussians: &[T],
        sh_dc: &[[f32; 4]],
        mut initial_scene: SceneUniform,
        size: UVec2,
        surface_format: wgpu::TextureFormat,
        capacity: TileRendererCapacity,
    ) -> Result<Self> {
        let gaussian_count = u32::try_from(gaussians.len())?;
        initial_scene.gaussian_count = gaussian_count;
        initial_scene.screen_size = [size.x.max(1), size.y.max(1)];

        let resources = TileResources::new(gpu, gaussians, sh_dc, initial_scene, size, capacity)?;
        let kernels = TileKernels::new(gpu, &resources, surface_format)?;

        Ok(Self {
            resources,
            kernels,
            gaussian_count,
            surface_format,
            pending_pair_readback: None,
        })
    }

    /// Creates independent preview scratch while sharing the trainable parameter buffers.
    pub fn create_preview(
        &self,
        gpu: &GpuContext,
        mut scene: SceneUniform,
        size: UVec2,
    ) -> Result<Self> {
        scene.screen_size = size.to_array();
        scene.gaussian_count = self.gaussian_count;
        let resources = TileResources::from_shared(
            gpu,
            self.resources.gaussians.clone(),
            self.resources.sh_dc.clone(),
            self.gaussian_count as usize,
            scene,
            size,
            self.resources.capacity,
        )?;
        let surface_format = wgpu::TextureFormat::Rgba8Unorm;
        let kernels = TileKernels::new(gpu, &resources, surface_format)?;
        Ok(Self {
            resources,
            kernels,
            gaussian_count: self.gaussian_count,
            pending_pair_readback: None,
            surface_format,
        })
    }

    /// Rebinds current parameters, including population replacements with unchanged counts.
    pub fn sync_preview(
        &mut self,
        gpu: &GpuContext,
        source: &Self,
        scene: SceneUniform,
        size: UVec2,
    ) -> Result<()> {
        if self.gaussian_count != source.gaussian_count {
            *self = source.create_preview(gpu, scene, size)?;
            return Ok(());
        }
        // Bind groups hold buffer handles, not snapshots of their contents. Ordinary
        // optimizer writes are visible without rebuilding any pipelines or bindings.
        // Compare both handles: population replacement can preserve the count.
        if self.resources.size == size
            && self.resources.gaussians.raw() == source.resources.gaussians.raw()
            && self.resources.sh_dc.raw() == source.resources.sh_dc.raw()
        {
            return Ok(());
        }
        if self.resources.size != size {
            self.resources.resize(gpu, size)?;
        }
        self.resources.gaussians = source.resources.gaussians.clone();
        self.resources.sh_dc = source.resources.sh_dc.clone();
        self.kernels = TileKernels::new(gpu, &self.resources, self.surface_format)?;
        Ok(())
    }

    /// Copies parameters and trained SH DC in one submission, then merges them for export.
    ///
    /// Waits for GPU readback; higher SH coefficients remain unchanged.
    pub async fn readback_gaussians(&self, gpu: &GpuContext) -> Result<Vec<Gaussian3d>> {
        if self.gaussian_count == 0 {
            return Ok(Vec::new());
        }

        let gaussian_count = usize::try_from(self.gaussian_count)?;

        let gaussian_byte_size = u64::from(self.gaussian_count)
            .checked_mul(size_of::<Gaussian3d>() as u64)
            .context("Gaussian readback size overflow")?;

        let sh_dc_byte_size = u64::from(self.gaussian_count)
            .checked_mul(size_of::<[f32; 4]>() as u64)
            .context("SH DC readback size overflow")?;

        let gaussian_readback = gpu
            .buffer("trained Gaussian readback")
            .readback_for::<Gaussian3d>(gaussian_count)?;

        let sh_dc_readback = gpu
            .buffer("trained SH DC readback")
            .readback_for::<[f32; 4]>(gaussian_count)?;

        let mut encoder = gpu.create_command_encoder("read back trained Gaussians");
        encoder.copy_buffer_to_buffer(
            self.resources.gaussians.raw(),
            0,
            gaussian_readback.raw(),
            0,
            gaussian_byte_size,
        );
        encoder.copy_buffer_to_buffer(
            self.resources.sh_dc.raw(),
            0,
            sh_dc_readback.raw(),
            0,
            sh_dc_byte_size,
        );
        gpu.queue().submit(Some(encoder.finish()));

        let mut gaussians = gaussian_readback.read::<Gaussian3d>(gpu).await?;

        let sh_dc_values = sh_dc_readback.read::<[f32; 4]>(gpu).await?;

        ensure!(
            gaussians.len() == gaussian_count,
            "Gaussian readback returned {} values, expected {}",
            gaussians.len(),
            gaussian_count,
        );

        ensure!(
            sh_dc_values.len() == gaussian_count,
            "SH DC readback returned {} values, expected {}",
            sh_dc_values.len(),
            gaussian_count,
        );

        for (gaussian, sh_dc) in gaussians.iter_mut().zip(sh_dc_values.iter()) {
            gaussian.sh[..3].copy_from_slice(&sh_dc[..3]);
        }

        validate_gaussians(&gaussians)?;
        Ok(gaussians)
    }

    /// Chooses the existing bounded pair-capacity heuristic for a nonempty population.
    pub fn practical_capacity(gaussian_count: u32) -> Result<TileRendererCapacity> {
        TileRendererCapacity::practical_default(gaussian_count)
    }

    /// Encodes and submits a frame, consuming completed pair-capacity feedback first.
    ///
    /// Starts new capacity readback after submission without waiting for its result.
    pub fn render(&mut self, ctx: &mut FrameContext<'_>, mut scene: SceneUniform) -> Result<()> {
        // Consume completed readbacks before encoding, since capacity growth replaces buffers and bindings.
        self.process_pending_pair_readback(ctx.gpu)?;

        scene.gaussian_count = self.gaussian_count;

        scene.screen_size = [self.resources.size.x, self.resources.size.y];

        self.resources.update_scene(&scene)?;

        let pair_readback = self.create_pair_readback(ctx.gpu)?;

        let mut encoder = ctx.gpu.create_command_encoder("tile-based 3DGS frame");
        execution::forward(
            &mut encoder,
            &self.resources,
            &self.kernels,
            self.gaussian_count,
        );
        execution::present(&mut encoder, &self.kernels, ctx.view);
        if let Some(readback) = pair_readback.as_ref() {
            encoder.copy_buffer_to_buffer(
                self.resources.total_pairs.raw(),
                0,
                readback.raw(),
                0,
                size_of::<TotalPairs>() as u64,
            );
        }
        ctx.gpu.queue().submit(Some(encoder.finish()));

        // Mapping starts only after submission; rendering must not wait for capacity feedback.
        self.begin_pair_readback(pair_readback)?;

        Ok(())
    }

    /// Rebuilds size-dependent render buffers and bindings for a surface change.
    pub fn resize(
        &mut self,
        gpu: &GpuContext,
        size: UVec2,
        surface_format: wgpu::TextureFormat,
    ) -> Result<()> {
        if size.x == 0 || size.y == 0 {
            return Ok(());
        }

        self.resources.resize(gpu, size)?;

        self.kernels = TileKernels::new(gpu, &self.resources, surface_format)?;

        self.surface_format = surface_format;

        Ok(())
    }

    pub fn grow_pair_capacity(&mut self, gpu: &GpuContext, required_pairs: u32) -> Result<bool> {
        let grew = self.resources.grow_pair_capacity(gpu, required_pairs)?;

        if !grew {
            return Ok(false);
        }

        // Bind groups retain physical buffers, so capacity growth requires new bindings.
        self.kernels = TileKernels::new(gpu, &self.resources, self.surface_format)?;

        Ok(true)
    }

    pub(crate) fn process_pending_pair_readback(&mut self, gpu: &GpuContext) -> Result<()> {
        if self.pending_pair_readback.is_none() {
            return Ok(());
        }

        // Poll completed callbacks without waiting for the GPU.
        gpu.poll_once()?;

        let completed = {
            let pending = self
                .pending_pair_readback
                .as_mut()
                .expect("pending readback must exist");

            pending.try_read()?
        };

        let Some(values) = completed else {
            return Ok(());
        };

        let total_pairs = values
            .first()
            .copied()
            .context("pair count readback returned no values")?;

        self.pending_pair_readback = None;

        if total_pairs.raw_total_pairs <= self.resources.capacity.max_pairs {
            return Ok(());
        }

        self.grow_pair_capacity(gpu, total_pairs.raw_total_pairs)?;

        Ok(())
    }

    pub(crate) fn create_pair_readback(&self, gpu: &GpuContext) -> Result<Option<GpuBuffer>> {
        if self.pending_pair_readback.is_some() {
            return Ok(None);
        }

        let readback = gpu
            .buffer("pair count async readback")
            .readback_for::<TotalPairs>(1)?;

        Ok(Some(readback))
    }

    #[cfg(test)]
    pub(crate) fn record_pair_readback(
        encoder: &mut wgpu::CommandEncoder,
        resources: &TileResources,
        readback: &GpuBuffer,
    ) -> Result<()> {
        encoder.copy_buffer_to_buffer(
            resources.total_pairs.raw(),
            0,
            readback.raw(),
            0,
            size_of::<TotalPairs>() as u64,
        );
        Ok(())
    }

    pub(crate) fn begin_pair_readback(&mut self, readback: Option<GpuBuffer>) -> Result<()> {
        let Some(readback) = readback else {
            return Ok(());
        };

        debug_assert!(self.pending_pair_readback.is_none());

        self.pending_pair_readback = Some(readback.begin_read::<TotalPairs>()?);

        Ok(())
    }

    /// Submits an offscreen render and copies it to a caller-owned GPU snapshot.
    /// The destination must have COPY_DST usage; no image mapping or CPU wait is added.
    pub fn render_to_texture(
        &mut self,
        gpu: &GpuContext,
        mut scene: SceneUniform,
        destination: &wgpu::Texture,
    ) -> Result<()> {
        let size = self.resources.size;
        ensure!(
            destination.width() == size.x && destination.height() == size.y,
            "preview destination dimensions must match renderer"
        );
        ensure!(
            destination.format() == self.resources.output.format(),
            "preview destination format must match renderer"
        );
        ensure!(
            destination.usage().contains(wgpu::TextureUsages::COPY_DST),
            "preview destination requires COPY_DST"
        );
        self.process_pending_pair_readback(gpu)?;
        scene.gaussian_count = self.gaussian_count;
        scene.screen_size = [size.x, size.y];
        self.resources.update_scene(&scene)?;
        let readback = self.create_pair_readback(gpu)?;
        let mut encoder = gpu.create_command_encoder("3DGS preview snapshot");
        execution::forward(
            &mut encoder,
            &self.resources,
            &self.kernels,
            self.gaussian_count,
        );
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.resources.output.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: destination,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
        );
        if let Some(buffer) = &readback {
            encoder.copy_buffer_to_buffer(
                self.resources.total_pairs.raw(),
                0,
                buffer.raw(),
                0,
                size_of::<TotalPairs>() as u64,
            );
        }
        gpu.queue().submit(Some(encoder.finish()));
        self.begin_pair_readback(readback)?;
        Ok(())
    }

    /// Renders offscreen and waits for a tightly packed RGBA8 readback.
    ///
    /// Removes WebGPU row padding from the returned bytes.
    pub async fn render_to_rgba8(
        &self,
        gpu: &GpuContext,
        mut scene: SceneUniform,
    ) -> Result<Vec<u8>> {
        let size = self.resources.size;

        scene.gaussian_count = self.gaussian_count;

        scene.screen_size = [size.x, size.y];

        self.resources.update_scene(&scene)?;

        ensure!(
            self.resources.output.format() == wgpu::TextureFormat::Rgba8Unorm,
            "render output must use Rgba8Unorm, \
         but found {:?}",
            self.resources.output.format(),
        );

        // WebGPU texture-to-buffer copies require 256-byte row alignment.
        let readback_layout = self.resources.output.readback_layout_2d()?;

        let readback = gpu
            .buffer("tile renderer output readback")
            .readback(readback_layout.buffer_size())?;

        let mut encoder = gpu.create_command_encoder("tile-based 3DGS offscreen frame");
        execution::forward(
            &mut encoder,
            &self.resources,
            &self.kernels,
            self.gaussian_count,
        );
        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: self.resources.output.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: readback.raw(),
                layout: readback_layout.texel_copy_buffer_layout(),
            },
            readback_layout.copy_extent(),
        );
        gpu.queue().submit(Some(encoder.finish()));

        let padded_bytes = readback.read::<u8>(gpu).await?;

        let rgba = readback_layout.remove_padding(&padded_bytes)?;

        let expected_byte_size = usize::try_from(size.x)?
            .checked_mul(usize::try_from(size.y)?)
            .and_then(|pixel_count| pixel_count.checked_mul(4))
            .context("RGBA8 output byte size overflow")?;

        ensure!(
            rgba.len() == expected_byte_size,
            "render readback returned {} bytes, \
         expected {} bytes",
            rgba.len(),
            expected_byte_size,
        );

        Ok(rgba)
    }
}
