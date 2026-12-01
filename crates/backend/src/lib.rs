//! Static Gaussian rendering and training with explicit wgpu command ordering.

pub mod renderer;
pub mod training;

pub use renderer::TileRenderer;

#[cfg(test)]
mod tests;
