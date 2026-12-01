use crate::gpu::GpuContext;
use anyhow::{Context, Result};
use glam::UVec2;
use std::sync::Arc;
use winit::window::Window;

pub enum AcquireFrameResult {
    Success(SurfaceFrame),
    Suboptimal(SurfaceFrame),
    Timeout,
    Occluded,
    Outdated,
    Lost,
    Validation,
}

pub struct SurfaceFrame {
    texture: wgpu::SurfaceTexture,
    view: wgpu::TextureView,
}

impl SurfaceFrame {
    pub fn new(texture: wgpu::SurfaceTexture) -> Self {
        let view = texture
            .texture
            .create_view(&wgpu::TextureViewDescriptor::default());

        Self { texture, view }
    }

    pub fn texture(&self) -> &wgpu::Texture {
        &self.texture.texture
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    pub fn present(self, queue: &wgpu::Queue) {
        queue.present(self.texture);
    }
}

pub struct SurfaceContext {
    surface: wgpu::Surface<'static>,
    surface_config: wgpu::SurfaceConfiguration,
    surface_configured: bool,
    scale_factor: f64,
}

impl SurfaceContext {
    pub async fn new(gpu: &GpuContext, window: Arc<Window>) -> Result<Self> {
        let surface = gpu
            .instance()
            .create_surface(window.clone())
            .with_context(|| "failed to create surface")?;

        Self::from_surface(gpu, surface, window)
    }

    pub(crate) fn from_surface(
        gpu: &GpuContext,
        surface: wgpu::Surface<'static>,
        window: Arc<Window>,
    ) -> Result<Self> {
        let surface_size = window.inner_size();
        let surface_caps = surface.get_capabilities(gpu.adapter());
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| *f == wgpu::TextureFormat::Rgba8Unorm)
            .or_else(|| {
                surface_caps
                    .formats
                    .iter()
                    .copied()
                    .find(|f| *f == wgpu::TextureFormat::Bgra8Unorm)
            })
            .or_else(|| surface_caps.formats.iter().copied().find(|f| !f.is_srgb()))
            .or_else(|| surface_caps.formats.first().copied())
            .context("surface does not support any texture formats")?;
        let surface_config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            color_space: wgpu::SurfaceColorSpace::Auto,
            width: surface_size.width.max(1),
            height: surface_size.height.max(1),
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(gpu.device(), &surface_config);
        Ok(Self {
            surface,
            surface_config,
            surface_configured: true,
            scale_factor: window.scale_factor().max(1.0),
        })
    }

    pub fn resize(
        &mut self,
        device: &wgpu::Device,
        size: Option<UVec2>,
        scale_factor: Option<f64>,
    ) -> bool {
        let mut size_changed = false;
        let mut scale_factor_changed = false;

        if let Some(size) = size {
            if size.x == 0 || size.y == 0 {
                return false;
            }

            if self.surface_config.width != size.x || self.surface_config.height != size.y {
                self.surface_config.width = size.x;
                self.surface_config.height = size.y;
                size_changed = true;
            }
        }

        if let Some(scale_factor) = scale_factor {
            let scale_factor = scale_factor.max(1.0);

            if self.scale_factor != scale_factor {
                self.scale_factor = scale_factor;
                scale_factor_changed = true;
            }
        }

        if size_changed {
            self.surface.configure(device, &self.surface_config);
            self.surface_configured = true;
        }

        size_changed || scale_factor_changed
    }

    pub fn acquire_frame(&self) -> AcquireFrameResult {
        match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(texture) => {
                AcquireFrameResult::Success(SurfaceFrame::new(texture))
            }
            wgpu::CurrentSurfaceTexture::Suboptimal(texture) => {
                AcquireFrameResult::Suboptimal(SurfaceFrame::new(texture))
            }
            wgpu::CurrentSurfaceTexture::Timeout => AcquireFrameResult::Timeout,
            wgpu::CurrentSurfaceTexture::Occluded => AcquireFrameResult::Occluded,
            wgpu::CurrentSurfaceTexture::Outdated => AcquireFrameResult::Outdated,
            wgpu::CurrentSurfaceTexture::Lost => AcquireFrameResult::Lost,
            wgpu::CurrentSurfaceTexture::Validation => AcquireFrameResult::Validation,
        }
    }

    pub fn is_configured(&self) -> bool {
        self.surface_configured
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.surface_config.format
    }

    pub fn size(&self) -> UVec2 {
        (self.surface_config.width, self.surface_config.height).into()
    }

    pub fn scale_factor(&self) -> f64 {
        self.scale_factor
    }

    pub fn configure(&mut self, device: &wgpu::Device) {
        self.surface.configure(device, &self.surface_config);
        self.surface_configured = true;
    }
}
