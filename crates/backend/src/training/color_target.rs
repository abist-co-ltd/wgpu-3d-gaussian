use anyhow::{Result, ensure};
use engine::gpu::{GpuContext, GpuTexture};
use glam::UVec2;
use splat::training::TrainingImage;

/// Uploaded RGBA8 target texture shared by image-loss passes.
pub struct GpuColorTarget {
    texture: GpuTexture,
}

impl GpuColorTarget {
    /// Uploads the validated CPU image as Rgba8Unorm without rescaling or color conversion.
    pub fn new(gpu: &GpuContext, image: &TrainingImage) -> Result<Self> {
        let texture = gpu.texture("color training target").sampled_2d_with_data(
            image.size(),
            wgpu::TextureFormat::Rgba8Unorm,
            image.rgba8(),
        )?;

        Ok(Self { texture })
    }

    /// Reuses a slot after earlier consumers have been submitted on the same queue.
    pub fn update(&mut self, gpu: &GpuContext, image: &TrainingImage) -> Result<()> {
        ensure!(image.size() == self.size(), "target upload size mismatch");
        gpu.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: self.texture.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            image.rgba8(),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(image.size().x * 4),
                rows_per_image: Some(image.size().y),
            },
            self.texture.size(),
        );
        Ok(())
    }

    pub fn texture(&self) -> &GpuTexture {
        &self.texture
    }

    pub fn size(&self) -> UVec2 {
        self.texture.size_2d()
    }
}
