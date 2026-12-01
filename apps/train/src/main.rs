//! COLMAP training entry point with CLI-configured schedules and PLY/image export.

mod cli;
mod config;
mod runner;

use anyhow::Result;

fn main() -> Result<()> {
    pollster::block_on(runner::run())
}
