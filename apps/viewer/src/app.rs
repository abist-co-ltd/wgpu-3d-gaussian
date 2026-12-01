use std::path::PathBuf;

use anyhow::{Context, Result};
use glam::{UVec2, Vec3};
use winit::{
    event::{MouseButton, MouseScrollDelta, WindowEvent},
    keyboard::KeyCode,
};

use engine::{
    app::{AppContext, AppImpl, FrameContext},
    gpu::GpuContextDescriptor,
};

use backend::renderer::{OrbitCamera, TileRenderer};
use splat::io::ply::parse_gaussian_ply_bytes;
use splat::model::Gaussian3d;

pub struct ViewerApp {
    renderer: TileRenderer,
    camera: OrbitCamera,
    scroll_delta: f32,
}

impl AppImpl for ViewerApp {
    fn gpu_descriptor() -> GpuContextDescriptor {
        GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        }
    }

    fn init(ctx: &mut AppContext) -> Result<Self> {
        let path = gaussian_path()?;

        let bytes = std::fs::read(&path)
            .with_context(|| format!("failed to read Gaussian PLY: {}", path.display()))?;

        let loaded = parse_gaussian_ply_bytes(&bytes).context("failed to parse Gaussian PLY")?;

        let physical_size = ctx.surface.size();

        let size = UVec2::new(physical_size.x.max(1), physical_size.y.max(1));

        let surface_format = ctx.surface.format();

        let (renderer, camera) = create_3d_renderer(ctx, loaded, size, surface_format)?;

        Ok(Self {
            renderer,
            camera,
            scroll_delta: 0.0,
        })
    }

    fn window_event(&mut self, ctx: &mut AppContext, event: &WindowEvent) {
        // Match the editor's egui scroll units: 50 points per wheel line,
        // physical pixels converted to logical points.
        if let WindowEvent::MouseWheel { delta, .. } = event {
            self.scroll_delta += match delta {
                MouseScrollDelta::LineDelta(_, y) => y * 50.0,
                MouseScrollDelta::PixelDelta(position) => {
                    position.y as f32 / ctx.window().scale_factor().max(0.01) as f32
                }
            };
        }
    }

    fn update(&mut self, ctx: &mut AppContext) -> Result<()> {
        // Logical points keep the drag sensitivity identical to the editor's Free view.
        let scale = ctx.window().scale_factor().max(0.01) as f32;
        let (dx, dy) = ctx.input.mouse_delta();
        let delta = [dx as f32 / scale, dy as f32 / scale];

        let left = ctx.input.mouse_down(MouseButton::Left);
        let right = ctx.input.mouse_down(MouseButton::Right);
        let shift =
            ctx.input.key_down(KeyCode::ShiftLeft) || ctx.input.key_down(KeyCode::ShiftRight);

        if (left || right) && delta != [0.0, 0.0] {
            if right || shift {
                let display_height = ctx.surface.size().y.max(1) as f32 / scale;
                self.camera.pan(delta, display_height);
            } else {
                self.camera.orbit(delta);
            }
        }

        let scroll = std::mem::take(&mut self.scroll_delta);
        if scroll != 0.0 {
            self.camera.zoom(scroll);
        }

        Ok(())
    }

    fn render(&mut self, ctx: &mut FrameContext<'_>) -> Result<()> {
        let size = ctx.surface.size();

        let scene = self.camera.scene_uniform(size);

        self.renderer.render(ctx, scene)
    }

    fn resize(&mut self, ctx: &mut AppContext, size: UVec2) -> Result<()> {
        self.renderer.resize(&ctx.gpu, size, ctx.surface.format())
    }
}

fn gaussian_path() -> Result<PathBuf> {
    std::env::args_os().nth(1).map(PathBuf::from).context(
        "PLY path is required\n\
             usage: cargo run -p viewer --release -- point_cloud.ply",
    )
}

fn create_3d_renderer(
    ctx: &AppContext,
    gaussians: Vec<Gaussian3d>,
    size: UVec2,
    surface_format: wgpu::TextureFormat,
) -> Result<(TileRenderer, OrbitCamera)> {
    let camera = OrbitCamera::fit_positions(gaussians.iter().map(|g| Vec3::from_array(g.position)));

    let initial_scene = camera.scene_uniform(size);

    let gaussian_count = u32::try_from(gaussians.len())?;

    let capacity = TileRenderer::practical_capacity(gaussian_count)?;

    let renderer = TileRenderer::new_3d(
        &ctx.gpu,
        &gaussians,
        initial_scene,
        size,
        surface_format,
        capacity,
    )?;

    Ok((renderer, camera))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewer_requests_subgroup_support() {
        assert!(
            ViewerApp::gpu_descriptor()
                .required_features
                .contains(wgpu::Features::SUBGROUP)
        );
    }
}
