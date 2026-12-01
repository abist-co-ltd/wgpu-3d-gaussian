//! Owned wgpu resources and validated builders. Resources must belong to the context that uses them.

mod binding;
mod buffer;
mod context;
mod descriptor;
mod pipeline;
mod sampler;
mod shader;
mod surface;
mod texture;

pub use binding::{
    AsWgpuBindGroup, AsWgpuBindGroupLayout, AsWgpuPipelineLayout, BindGroupBuilder,
    BindGroupLayoutBuilder, GpuBindGroup, GpuBindGroupLayout, GpuPipelineLayout,
    PipelineLayoutBuilder,
};
pub use buffer::{AsWgpuBuffer, BufferBuilder, GpuBuffer, PendingGpuReadback};
pub use context::GpuContext;
pub use descriptor::GpuContextDescriptor;
pub use pipeline::{
    AsWgpuComputePipeline, AsWgpuRenderPipeline, ComputePipelineBuilder, GpuComputePipeline,
    GpuRenderPipeline, GpuVertexBufferLayout, RenderPipelineBuilder,
};
pub use sampler::{AsWgpuSampler, GpuSampler, SamplerBuilder};
pub use shader::{AsWgpuShaderModule, GpuShader, ShaderBuilder};
pub use surface::{AcquireFrameResult, SurfaceContext, SurfaceFrame};
pub use texture::{
    AsWgpuTexture, AsWgpuTextureView, GpuTexture, TextureBuilder, TextureReadbackLayout,
};
