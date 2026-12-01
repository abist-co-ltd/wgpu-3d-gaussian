//! Desktop application state and frame orchestration.
mod paint;
mod runtime;
mod ui;

use crate::comparison::Comparison;
use crate::preview::GpuPreview;
use crate::{config::TrainingRunConfig, session::Session};
use anyhow::Result;
use backend::renderer::OrbitCamera;
use engine::{
    app::{AppContext, AppImpl, FrameContext},
    gpu::GpuContextDescriptor,
};
use std::{path::Path, sync::Arc, time::Instant};
use winit::{event::WindowEvent, window::Window};
#[derive(Clone, Copy, PartialEq, Debug)]
enum State {
    Idle,
    Running,
    Paused,
    Stopped,
    Finished,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Action {
    None,
    Start,
    Save,
}

/// Values 1 and 2 are part of the comparison shader's uniform layout.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum ViewMode {
    Render = 0,
    GroundTruth = 1,
    Difference = 2,
}

const FRAME_TRAINING_BUDGET: std::time::Duration = std::time::Duration::from_millis(8);

/// Owns one training session and the egui registrations used to display its previews.
/// GPU resources stay on this thread; no background training worker is implied.
pub struct Editor {
    window: Arc<Window>,
    egui: egui::Context,
    input: egui_winit::State,
    painter: egui_wgpu::Renderer,
    config: TrainingRunConfig,
    dataset: String,
    output_path: String,
    session: Option<Session>,
    state: State,
    message: String,
    camera: usize,
    comparison: Option<Comparison>,
    comparison_id: Option<egui::TextureId>,
    dirty: bool,
    preview_renderer: Option<backend::renderer::TileRenderer>,
    preview_width: u32,
    gpu_preview: Option<GpuPreview>,
    displayed: Option<(egui::TextureId, egui::Vec2)>,
    orbit: Option<OrbitCamera>,
    free_view: bool,
    steps_per_frame: u32,
    sample_interval: u32,
    interval: u32,
    mode: ViewMode,
    gain: f32,
    auto_save: bool,
    run_output: String,
    run_auto_save: bool,
    confirm_new: bool,
}
impl AppImpl for Editor {
    fn gpu_descriptor() -> GpuContextDescriptor {
        GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        }
    }
    fn init(ctx: &mut AppContext) -> Result<Self> {
        let window = ctx.window().clone();
        let _ = window.request_inner_size(winit::dpi::LogicalSize::new(1440.0, 900.0));
        let egui = egui::Context::default();
        egui.set_visuals(egui::Visuals::dark());
        let input = egui_winit::State::new(
            egui.clone(),
            egui::ViewportId::ROOT,
            window.as_ref(),
            Some(window.scale_factor() as f32),
            window.theme(),
            None,
        );
        let painter =
            egui_wgpu::Renderer::new(ctx.gpu.device(), ctx.surface.format(), Default::default());
        Ok(Self {
            window,
            egui,
            input,
            painter,
            config: TrainingRunConfig::default(),
            dataset: String::new(),
            output_path: "trained.ply".into(),
            session: None,
            state: State::Idle,
            message: String::new(),
            camera: 0,
            comparison: None,
            comparison_id: None,
            dirty: false,
            preview_renderer: None,
            preview_width: 960,
            gpu_preview: None,
            displayed: None,
            orbit: None,
            free_view: false,
            steps_per_frame: 1,
            sample_interval: 100,
            interval: 10,
            mode: ViewMode::Render,
            gain: 1.0,
            auto_save: true,
            run_output: String::new(),
            run_auto_save: false,
            confirm_new: false,
        })
    }
    fn window_event(&mut self, _: &mut AppContext, event: &WindowEvent) {
        let _ = self.input.on_window_event(&self.window, event);
    }
    fn render(&mut self, ctx: &mut FrameContext<'_>) -> Result<()> {
        let raw = self.input.take_egui_input(&self.window);
        let (mut output, action) =
            self.draw_ui(raw, ctx.gpu.limits().max_storage_buffer_binding_size);
        self.input
            .handle_platform_output(&self.window, std::mem::take(&mut output.platform_output));

        // Preserve queue ordering: training, preview/comparison, then the egui surface pass.
        // UI shapes describe the previous preview; texture bindings stay valid across updates.
        let result = self
            .apply_action(ctx, action)
            .and_then(|()| self.advance_training(ctx))
            .and_then(|()| self.refresh_preview(ctx));
        if let Err(error) = result {
            if self.state == State::Running {
                self.state = State::Failed;
            }
            self.dirty = false;
            self.message = format!("{error:#}");
        }
        self.window.request_redraw();
        self.paint(ctx, output)
    }
}
