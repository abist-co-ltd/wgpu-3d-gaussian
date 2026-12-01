//! Bind-group layout and binding builders that validate resource usage and alignment.

mod group;
mod layout;
mod pipeline_layout;

pub use group::{AsWgpuBindGroup, BindGroupBuilder, GpuBindGroup};
pub use layout::{AsWgpuBindGroupLayout, BindGroupLayoutBuilder, GpuBindGroupLayout};

pub use pipeline_layout::{AsWgpuPipelineLayout, GpuPipelineLayout, PipelineLayoutBuilder};
