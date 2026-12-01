mod app;
mod comparison;
#[path = "../../train/src/config.rs"]
mod config;
mod monitor;
mod preview;
mod session;
mod settings;
fn main() -> anyhow::Result<()> {
    engine::app::App::new("3DGS Training Editor").run::<app::Editor>()
}
