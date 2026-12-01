use std::sync::Arc;

use winit::window::Window;

use crate::gpu::{GpuContext, SurfaceContext};

use super::InputState;

/// Persistent window, GPU, surface, and input state shared across lifecycle callbacks.
pub struct AppContext {
    pub(crate) window: Arc<Window>,
    pub gpu: GpuContext,
    pub surface: SurfaceContext,
    pub input: InputState,
    pub(crate) exit_requested: bool,
}

impl AppContext {
    pub fn window(&self) -> &Arc<Window> {
        &self.window
    }

    pub(crate) fn new(window: Arc<Window>, gpu: GpuContext, surface: SurfaceContext) -> Self {
        Self {
            window,
            gpu,
            surface,
            input: InputState::new(),
            exit_requested: false,
        }
    }

    pub fn exit(&mut self) {
        self.exit_requested = true;
    }
}

/// Borrowed surface-frame state valid only for the current render callback.
pub struct FrameContext<'a> {
    pub gpu: &'a GpuContext,
    pub surface: &'a SurfaceContext,
    pub texture: &'a wgpu::Texture,
    pub view: &'a wgpu::TextureView,
    pub input: &'a InputState,
    pub dt: f32,
}

impl<'a> FrameContext<'a> {
    pub(crate) fn new(
        gpu: &'a GpuContext,
        surface: &'a SurfaceContext,
        texture: &'a wgpu::Texture,
        view: &'a wgpu::TextureView,
        input: &'a InputState,
        dt: f32,
    ) -> Self {
        Self {
            gpu,
            surface,
            texture,
            view,
            input,
            dt,
        }
    }
}
