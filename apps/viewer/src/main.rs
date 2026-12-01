//! Animated orbit-camera viewer for static Gaussian PLY models.

use anyhow::Result;
use engine::app::App;

mod app;

use app::ViewerApp;

fn main() -> Result<()> {
    App::new("3DGS Viewer").run::<ViewerApp>()
}
