use super::{AppContext, FrameContext};
use crate::gpu::GpuContextDescriptor;
use anyhow::Result;
use glam::UVec2;

/// Window configuration used to start the platform application event loop.
pub struct App {
    title: String,
}

impl App {
    pub fn new(title: &str) -> Self {
        Self {
            title: title.to_string(),
        }
    }

    pub fn title(mut self, title: impl Into<String>) -> Self {
        self.title = title.into();
        self
    }

    /// Starts the native event loop or schedules the browser event loop for this application.
    pub fn run<A: AppImpl>(self) -> Result<()> {
        super::runner::run::<A>(self)
    }

    pub(crate) fn title_str(&self) -> &str {
        &self.title
    }
}

impl Default for App {
    fn default() -> Self {
        Self::new("web-kit-app")
    }
}

/// Application lifecycle callbacks invoked on the event-loop thread.
///
/// Initialization follows device/surface creation. Rendering receives a current surface frame;
/// resize callbacks must update size-dependent resources before subsequent rendering.
pub trait AppImpl: Sized + 'static {
    /// Declares device requirements before initializing application GPU resources.
    fn gpu_descriptor() -> GpuContextDescriptor {
        Default::default()
    }

    fn init(ctx: &mut AppContext) -> Result<Self>;

    fn window_event(&mut self, _ctx: &mut AppContext, _event: &winit::event::WindowEvent) {}

    fn update(&mut self, _ctx: &mut AppContext) -> Result<()> {
        Ok(())
    }

    fn render(&mut self, ctx: &mut FrameContext) -> Result<()>;

    fn resize(&mut self, _ctx: &mut AppContext, _size: UVec2) -> Result<()> {
        Ok(())
    }
}
