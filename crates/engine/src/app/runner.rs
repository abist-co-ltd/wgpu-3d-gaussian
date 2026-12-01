use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use glam::UVec2;
use winit::{
    application::ApplicationHandler,
    event::WindowEvent,
    event_loop::{ActiveEventLoop, EventLoop},
    window::{Window, WindowAttributes, WindowId},
};

use crate::gpu::{AcquireFrameResult, GpuContext, GpuContextDescriptor};

use super::{App, AppContext, AppImpl, FrameContext};

pub fn run<A: AppImpl + 'static>(app: App) -> Result<()> {
    initialize_logging();

    let event_loop = EventLoop::new()?;
    let mut runner = AppRunner::<A>::new(app);

    event_loop.run_app(&mut runner)?;

    Ok(())
}

fn initialize_logging() {
    let _ = env_logger::try_init();
}

struct InitializedApp<A: AppImpl> {
    ctx: AppContext,
    app: A,
}

enum RunnerState<A: AppImpl> {
    Uninitialized,
    Initializing,
    Running { ctx: Box<AppContext>, app: A },
}

struct AppRunner<A: AppImpl + 'static> {
    app_config: App,

    state: RunnerState<A>,

    last_frame_time: Instant,
    dt: f32,
}

impl<A: AppImpl + 'static> AppRunner<A> {
    fn new(app_config: App) -> Self {
        Self {
            app_config,
            state: RunnerState::Uninitialized,
            last_frame_time: Instant::now(),
            dt: 0.0,
        }
    }

    fn begin_initialization(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        if !matches!(self.state, RunnerState::Uninitialized) {
            return Ok(());
        }

        let attrs = self.window_attributes();

        let window = Arc::new(event_loop.create_window(attrs)?);
        let gpu_descriptor = A::gpu_descriptor();

        self.state = RunnerState::Initializing;

        let initialized = pollster::block_on(initialize_app::<A>(window, gpu_descriptor))?;

        self.finish_initialization(initialized);

        Ok(())
    }

    fn window_attributes(&self) -> WindowAttributes {
        WindowAttributes::default().with_title(self.app_config.title_str())
    }

    fn finish_initialization(&mut self, initialized: InitializedApp<A>) {
        self.state = RunnerState::Running {
            ctx: Box::new(initialized.ctx),
            app: initialized.app,
        };

        self.last_frame_time = Instant::now();
        self.dt = 0.0;

        if let RunnerState::Running { ctx, .. } = &self.state {
            ctx.window.request_redraw();
        }
    }

    fn update_dt(&mut self) {
        let now = Instant::now();

        self.dt = (now - self.last_frame_time).as_secs_f32();
        self.last_frame_time = now;
    }

    fn update(&mut self, event_loop: &ActiveEventLoop) {
        let RunnerState::Running { ctx, app } = &mut self.state else {
            return;
        };

        if let Err(e) = app.update(ctx) {
            log::error!("{e:?}");
            event_loop.exit();
            return;
        }

        if ctx.exit_requested {
            event_loop.exit();
        }
    }

    fn render(&mut self, event_loop: &ActiveEventLoop) -> Result<()> {
        let RunnerState::Running { ctx, app } = &mut self.state else {
            return Ok(());
        };

        let frame = match ctx.surface.acquire_frame() {
            AcquireFrameResult::Success(frame) => frame,

            AcquireFrameResult::Suboptimal(frame) => {
                ctx.surface.configure(ctx.gpu.device());
                frame
            }

            AcquireFrameResult::Timeout | AcquireFrameResult::Occluded => {
                return Ok(());
            }

            AcquireFrameResult::Outdated | AcquireFrameResult::Lost => {
                ctx.surface.configure(ctx.gpu.device());
                return Ok(());
            }

            AcquireFrameResult::Validation => {
                anyhow::bail!("surface validation error");
            }
        };

        {
            let mut frame_ctx = FrameContext::new(
                &ctx.gpu,
                &ctx.surface,
                frame.texture(),
                frame.view(),
                &ctx.input,
                self.dt,
            );

            app.render(&mut frame_ctx)?;
        }

        frame.present(ctx.gpu.queue());

        if ctx.exit_requested {
            event_loop.exit();
        }

        Ok(())
    }

    fn is_target_window(&self, window_id: WindowId) -> bool {
        matches!(
            &self.state,
            RunnerState::Running { ctx, .. }
                if ctx.window.id() == window_id
        )
    }

    fn handle_resize(&mut self, event_loop: &ActiveEventLoop, size: UVec2) {
        let RunnerState::Running { ctx, app } = &mut self.state else {
            return;
        };

        ctx.surface.resize(ctx.gpu.device(), Some(size), None);

        if let Err(e) = app.resize(ctx, size) {
            log::error!("{e:?}");
            event_loop.exit();
        }
    }
}

async fn initialize_app<A: AppImpl>(
    window: Arc<Window>,
    gpu_descriptor: GpuContextDescriptor,
) -> Result<InitializedApp<A>> {
    let (gpu, surface) =
        GpuContext::new_with_surface_and_descriptor(window.clone(), gpu_descriptor).await?;

    let mut ctx = AppContext::new(window, gpu, surface);

    let app = A::init(&mut ctx)?;

    Ok(InitializedApp { ctx, app })
}

impl<A: AppImpl + 'static> ApplicationHandler for AppRunner<A> {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if let Err(e) = self.begin_initialization(event_loop) {
            log::error!("{e:?}");
            event_loop.exit();
        }
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) {
        if !self.is_target_window(window_id) {
            return;
        }

        if let RunnerState::Running { ctx, app } = &mut self.state {
            app.window_event(ctx, &event);
            ctx.input.handle_window_event(&event);
        }

        match event {
            WindowEvent::CloseRequested => {
                event_loop.exit();
            }

            WindowEvent::Resized(size) => {
                self.handle_resize(event_loop, UVec2::new(size.width, size.height));
            }

            WindowEvent::RedrawRequested => {
                self.update_dt();
                self.update(event_loop);

                if let Err(e) = self.render(event_loop) {
                    log::error!("{e:?}");
                    event_loop.exit();
                    return;
                }

                if let RunnerState::Running { ctx, .. } = &mut self.state {
                    ctx.input.end_frame();
                }
            }

            _ => {}
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let RunnerState::Running { ctx, .. } = &self.state {
            ctx.window.request_redraw();
        }
    }
}
