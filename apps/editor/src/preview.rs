//! Keeps a GPU snapshot separate from the render target reused by training.
use engine::gpu::GpuContext;
use glam::UVec2;

pub struct GpuPreview {
    texture: wgpu::Texture,
    size: UVec2,
    id: egui::TextureId,
}
impl GpuPreview {
    pub fn new(
        gpu: &GpuContext,
        painter: &mut egui_wgpu::Renderer,
        size: UVec2,
        previous_id: Option<egui::TextureId>,
    ) -> Self {
        let texture = gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some("editor preview snapshot"),
            size: wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());
        let id = if let Some(id) = previous_id {
            painter.update_egui_texture_from_wgpu_texture(
                gpu.device(),
                &view,
                wgpu::FilterMode::Linear,
                id,
            );
            id
        } else {
            painter.register_native_texture(gpu.device(), &view, wgpu::FilterMode::Linear)
        };
        Self { texture, size, id }
    }
    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture
    }
    pub fn size(&self) -> UVec2 {
        self.size
    }
    pub fn id(&self) -> egui::TextureId {
        self.id
    }
}

/// Keeps the training aspect ratio without upscaling small source images.
pub fn preview_size(source: UVec2, max_width: u32) -> UVec2 {
    let width = source.x.min(max_width.max(1)).max(1);
    let height = ((u64::from(source.y) * u64::from(width) + u64::from(source.x.max(1)) / 2)
        / u64::from(source.x.max(1)))
    .max(1) as u32;
    UVec2::new(width, height)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_aspect_and_does_not_upscale() {
        assert_eq!(
            preview_size(UVec2::new(1920, 1080), 960),
            UVec2::new(960, 540)
        );
        assert_eq!(
            preview_size(UVec2::new(320, 240), 960),
            UVec2::new(320, 240)
        );
        assert_eq!(preview_size(UVec2::new(1000, 1), 64), UVec2::new(64, 1));
    }
}
