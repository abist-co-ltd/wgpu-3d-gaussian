//! Render and compute pipeline builders backed by explicit wgpu layouts.

mod compute;
mod render;

pub use compute::{AsWgpuComputePipeline, ComputePipelineBuilder, GpuComputePipeline};
pub use render::{
    AsWgpuRenderPipeline, GpuRenderPipeline, GpuVertexBufferLayout, RenderPipelineBuilder,
};
