use std::{collections::HashSet, num::NonZeroU32};

use anyhow::{Result, bail};

use crate::gpu::{AsWgpuPipelineLayout, AsWgpuShaderModule, GpuContext};

/// An owned vertex-buffer layout.
///
/// `wgpu::VertexBufferLayout` borrows its attribute slice. This wrapper owns
/// the attributes so a render-pipeline builder can keep layouts safely until
/// pipeline creation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuVertexBufferLayout {
    array_stride: wgpu::BufferAddress,
    step_mode: wgpu::VertexStepMode,
    attributes: Vec<wgpu::VertexAttribute>,
}

impl GpuVertexBufferLayout {
    pub fn new(array_stride: wgpu::BufferAddress) -> Self {
        Self {
            array_stride,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: Vec::new(),
        }
    }

    pub fn for_vertex<T>() -> Self {
        Self::new(std::mem::size_of::<T>() as wgpu::BufferAddress)
    }

    pub fn for_instance<T>() -> Self {
        Self::for_vertex::<T>().step_mode(wgpu::VertexStepMode::Instance)
    }

    pub fn array_stride(mut self, array_stride: wgpu::BufferAddress) -> Self {
        self.array_stride = array_stride;
        self
    }

    pub fn step_mode(mut self, step_mode: wgpu::VertexStepMode) -> Self {
        self.step_mode = step_mode;
        self
    }

    pub fn attribute(
        mut self,
        shader_location: u32,
        offset: wgpu::BufferAddress,
        format: wgpu::VertexFormat,
    ) -> Self {
        self.attributes.push(wgpu::VertexAttribute {
            format,
            offset,
            shader_location,
        });
        self
    }

    pub fn attributes(
        mut self,
        attributes: impl IntoIterator<Item = wgpu::VertexAttribute>,
    ) -> Self {
        self.attributes.extend(attributes);
        self
    }

    pub fn array_stride_value(&self) -> wgpu::BufferAddress {
        self.array_stride
    }

    pub fn step_mode_value(&self) -> wgpu::VertexStepMode {
        self.step_mode
    }

    pub fn attribute_slice(&self) -> &[wgpu::VertexAttribute] {
        &self.attributes
    }

    fn as_wgpu(&self) -> wgpu::VertexBufferLayout<'_> {
        wgpu::VertexBufferLayout {
            array_stride: self.array_stride,
            step_mode: self.step_mode,
            attributes: &self.attributes,
        }
    }
}

/// A render pipeline created through [`GpuContext`].
pub struct GpuRenderPipeline {
    raw: wgpu::RenderPipeline,
    label: String,
    vertex_entry_point: Option<String>,
    fragment_entry_point: Option<String>,
    has_explicit_layout: bool,
    vertex_buffer_count: usize,
    color_target_count: usize,
    has_depth_stencil: bool,
    sample_count: u32,
}

impl GpuRenderPipeline {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        raw: wgpu::RenderPipeline,
        label: String,
        vertex_entry_point: Option<String>,
        fragment_entry_point: Option<String>,
        has_explicit_layout: bool,
        vertex_buffer_count: usize,
        color_target_count: usize,
        has_depth_stencil: bool,
        sample_count: u32,
    ) -> Self {
        Self {
            raw,
            label,
            vertex_entry_point,
            fragment_entry_point,
            has_explicit_layout,
            vertex_buffer_count,
            color_target_count,
            has_depth_stencil,
            sample_count,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn vertex_entry_point(&self) -> Option<&str> {
        self.vertex_entry_point.as_deref()
    }

    pub fn fragment_entry_point(&self) -> Option<&str> {
        self.fragment_entry_point.as_deref()
    }

    pub fn has_explicit_layout(&self) -> bool {
        self.has_explicit_layout
    }

    pub fn vertex_buffer_count(&self) -> usize {
        self.vertex_buffer_count
    }

    pub fn color_target_count(&self) -> usize {
        self.color_target_count
    }

    pub fn has_depth_stencil(&self) -> bool {
        self.has_depth_stencil
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn raw(&self) -> &wgpu::RenderPipeline {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::RenderPipeline {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::RenderPipeline`].
pub trait AsWgpuRenderPipeline {
    fn as_wgpu_render_pipeline(&self) -> &wgpu::RenderPipeline;
}

impl AsWgpuRenderPipeline for GpuRenderPipeline {
    fn as_wgpu_render_pipeline(&self) -> &wgpu::RenderPipeline {
        self.raw()
    }
}

impl AsWgpuRenderPipeline for wgpu::RenderPipeline {
    fn as_wgpu_render_pipeline(&self) -> &wgpu::RenderPipeline {
        self
    }
}

/// Builds a render pipeline while retaining owned vertex-layout data.
pub struct RenderPipelineBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    layout: Option<&'a wgpu::PipelineLayout>,

    vertex_shader: Option<&'a wgpu::ShaderModule>,
    vertex_entry_point: Option<String>,
    vertex_constants: Vec<(String, f64)>,
    vertex_zero_initialize_workgroup_memory: bool,
    vertex_buffers: Vec<GpuVertexBufferLayout>,

    fragment_shader: Option<&'a wgpu::ShaderModule>,
    fragment_entry_point: Option<String>,
    fragment_constants: Vec<(String, f64)>,
    fragment_zero_initialize_workgroup_memory: bool,
    color_targets: Vec<Option<wgpu::ColorTargetState>>,

    primitive: wgpu::PrimitiveState,
    depth_stencil: Option<wgpu::DepthStencilState>,
    multisample: wgpu::MultisampleState,
    multiview_mask: Option<NonZeroU32>,
}

impl<'a> RenderPipelineBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            layout: None,
            vertex_shader: None,
            vertex_entry_point: None,
            vertex_constants: Vec::new(),
            vertex_zero_initialize_workgroup_memory: true,
            vertex_buffers: Vec::new(),
            fragment_shader: None,
            fragment_entry_point: None,
            fragment_constants: Vec::new(),
            fragment_zero_initialize_workgroup_memory: true,
            color_targets: Vec::new(),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
        }
    }

    /// Uses the same shader module for the vertex and fragment stages.
    pub fn shader<S>(mut self, shader: &'a S) -> Self
    where
        S: AsWgpuShaderModule + ?Sized,
    {
        let shader = shader.as_wgpu_shader_module();
        self.vertex_shader = Some(shader);
        self.fragment_shader = Some(shader);
        self
    }

    pub fn vertex_shader<S>(mut self, shader: &'a S) -> Self
    where
        S: AsWgpuShaderModule + ?Sized,
    {
        self.vertex_shader = Some(shader.as_wgpu_shader_module());
        self
    }

    pub fn fragment_shader<S>(mut self, shader: &'a S) -> Self
    where
        S: AsWgpuShaderModule + ?Sized,
    {
        self.fragment_shader = Some(shader.as_wgpu_shader_module());
        self
    }

    /// Removes the fragment stage, for example for depth-only rendering.
    pub fn without_fragment(mut self) -> Self {
        self.fragment_shader = None;
        self.fragment_entry_point = None;
        self.fragment_constants.clear();
        self.color_targets.clear();
        self
    }

    pub fn layout<L>(mut self, layout: &'a L) -> Self
    where
        L: AsWgpuPipelineLayout + ?Sized,
    {
        self.layout = Some(layout.as_wgpu_pipeline_layout());
        self
    }

    pub fn automatic_layout(mut self) -> Self {
        self.layout = None;
        self
    }

    pub fn vertex_entry(mut self, entry_point: impl Into<String>) -> Self {
        self.vertex_entry_point = Some(entry_point.into());
        self
    }

    pub fn infer_vertex_entry(mut self) -> Self {
        self.vertex_entry_point = None;
        self
    }

    pub fn fragment_entry(mut self, entry_point: impl Into<String>) -> Self {
        self.fragment_entry_point = Some(entry_point.into());
        self
    }

    pub fn infer_fragment_entry(mut self) -> Self {
        self.fragment_entry_point = None;
        self
    }

    pub fn vertex_constant(mut self, name: impl Into<String>, value: f64) -> Self {
        self.vertex_constants.push((name.into(), value));
        self
    }

    pub fn fragment_constant(mut self, name: impl Into<String>, value: f64) -> Self {
        self.fragment_constants.push((name.into(), value));
        self
    }

    pub fn vertex_zero_initialize_workgroup_memory(mut self, enabled: bool) -> Self {
        self.vertex_zero_initialize_workgroup_memory = enabled;
        self
    }

    pub fn fragment_zero_initialize_workgroup_memory(mut self, enabled: bool) -> Self {
        self.fragment_zero_initialize_workgroup_memory = enabled;
        self
    }

    pub fn vertex_buffer(mut self, layout: GpuVertexBufferLayout) -> Self {
        self.vertex_buffers.push(layout);
        self
    }

    pub fn color_target(mut self, format: wgpu::TextureFormat) -> Self {
        self.color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        }));
        self
    }

    pub fn color_target_with(
        mut self,
        format: wgpu::TextureFormat,
        blend: Option<wgpu::BlendState>,
        write_mask: wgpu::ColorWrites,
    ) -> Self {
        self.color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend,
            write_mask,
        }));
        self
    }

    pub fn color_target_state(mut self, state: wgpu::ColorTargetState) -> Self {
        self.color_targets.push(Some(state));
        self
    }

    /// Reserves a color-target slot with no attachment.
    pub fn unused_color_target(mut self) -> Self {
        self.color_targets.push(None);
        self
    }

    pub fn alpha_blend_target(mut self, format: wgpu::TextureFormat) -> Self {
        self.color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        }));
        self
    }

    pub fn premultiplied_alpha_blend_target(mut self, format: wgpu::TextureFormat) -> Self {
        self.color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        }));
        self
    }

    pub fn additive_blend_target(mut self, format: wgpu::TextureFormat) -> Self {
        self.color_targets.push(Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::ADDITIVE),
            write_mask: wgpu::ColorWrites::ALL,
        }));
        self
    }

    pub fn primitive_state(mut self, primitive: wgpu::PrimitiveState) -> Self {
        self.primitive = primitive;
        self
    }

    pub fn topology(mut self, topology: wgpu::PrimitiveTopology) -> Self {
        self.primitive.topology = topology;
        self
    }

    pub fn strip_index_format(mut self, format: Option<wgpu::IndexFormat>) -> Self {
        self.primitive.strip_index_format = format;
        self
    }

    pub fn front_face(mut self, front_face: wgpu::FrontFace) -> Self {
        self.primitive.front_face = front_face;
        self
    }

    pub fn cull_mode(mut self, cull_mode: Option<wgpu::Face>) -> Self {
        self.primitive.cull_mode = cull_mode;
        self
    }

    pub fn polygon_mode(mut self, polygon_mode: wgpu::PolygonMode) -> Self {
        self.primitive.polygon_mode = polygon_mode;
        self
    }

    pub fn unclipped_depth(mut self, enabled: bool) -> Self {
        self.primitive.unclipped_depth = enabled;
        self
    }

    pub fn conservative_rasterization(mut self, enabled: bool) -> Self {
        self.primitive.conservative = enabled;
        self
    }

    pub fn depth_stencil_state(mut self, state: wgpu::DepthStencilState) -> Self {
        self.depth_stencil = Some(state);
        self
    }

    pub fn depth(mut self, format: wgpu::TextureFormat) -> Self {
        self.depth_stencil = Some(wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        self
    }

    pub fn depth_read_only(mut self, format: wgpu::TextureFormat) -> Self {
        self.depth_stencil = Some(wgpu::DepthStencilState {
            format,
            depth_write_enabled: Some(false),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });
        self
    }

    pub fn without_depth_stencil(mut self) -> Self {
        self.depth_stencil = None;
        self
    }

    pub fn multisample_state(mut self, multisample: wgpu::MultisampleState) -> Self {
        self.multisample = multisample;
        self
    }

    pub fn sample_count(mut self, count: u32) -> Self {
        self.multisample.count = count;
        self
    }

    pub fn sample_mask(mut self, mask: u64) -> Self {
        self.multisample.mask = mask;
        self
    }

    pub fn alpha_to_coverage(mut self, enabled: bool) -> Self {
        self.multisample.alpha_to_coverage_enabled = enabled;
        self
    }

    pub fn multiview_mask(mut self, mask: Option<NonZeroU32>) -> Self {
        self.multiview_mask = mask;
        self
    }

    pub fn build(self) -> Result<GpuRenderPipeline> {
        self.validate()?;

        let Self {
            gpu,
            label,
            layout,
            vertex_shader,
            vertex_entry_point,
            vertex_constants,
            vertex_zero_initialize_workgroup_memory,
            vertex_buffers,
            fragment_shader,
            fragment_entry_point,
            fragment_constants,
            fragment_zero_initialize_workgroup_memory,
            color_targets,
            primitive,
            depth_stencil,
            multisample,
            multiview_mask,
        } = self;

        let vertex_shader =
            vertex_shader.expect("render pipeline vertex shader was validated above");

        let vertex_constant_refs = vertex_constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect::<Vec<_>>();

        let fragment_constant_refs = fragment_constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect::<Vec<_>>();

        let vertex_buffer_layouts = vertex_buffers
            .iter()
            .map(|layout| Some(layout.as_wgpu()))
            .collect::<Vec<_>>();

        let fragment = fragment_shader.map(|shader| wgpu::FragmentState {
            module: shader,
            entry_point: fragment_entry_point.as_deref(),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &fragment_constant_refs,
                zero_initialize_workgroup_memory: fragment_zero_initialize_workgroup_memory,
            },
            targets: &color_targets,
        });

        let raw = gpu.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(&label),
            layout,
            vertex: wgpu::VertexState {
                module: vertex_shader,
                entry_point: vertex_entry_point.as_deref(),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &vertex_constant_refs,
                    zero_initialize_workgroup_memory: vertex_zero_initialize_workgroup_memory,
                },
                buffers: &vertex_buffer_layouts,
            },
            primitive,
            depth_stencil: depth_stencil.clone(),
            multisample,
            fragment,
            multiview_mask,
            cache: None,
        });

        Ok(GpuRenderPipeline::new(
            raw,
            label,
            vertex_entry_point,
            fragment_entry_point,
            layout.is_some(),
            vertex_buffers.len(),
            color_targets.len(),
            depth_stencil.is_some(),
            multisample.count,
        ))
    }

    fn validate(&self) -> Result<()> {
        if self.vertex_shader.is_none() {
            bail!("render pipeline requires a vertex shader module");
        }

        if self
            .vertex_entry_point
            .as_deref()
            .is_some_and(str::is_empty)
        {
            bail!("render pipeline vertex entry point must not be empty");
        }

        if self
            .fragment_entry_point
            .as_deref()
            .is_some_and(str::is_empty)
        {
            bail!("render pipeline fragment entry point must not be empty");
        }

        Self::validate_constants("vertex", &self.vertex_constants)?;
        Self::validate_constants("fragment", &self.fragment_constants)?;

        if self.fragment_shader.is_none() && !self.color_targets.is_empty() {
            bail!(
                "render pipeline has color targets but no fragment shader; add a fragment shader or remove the color targets"
            );
        }

        let limits = self.gpu.limits();
        let features = self.gpu.features();

        if self.vertex_buffers.len() > limits.max_vertex_buffers as usize {
            bail!(
                "render pipeline uses {} vertex buffers, but the device limit is {}",
                self.vertex_buffers.len(),
                limits.max_vertex_buffers,
            );
        }

        if self.color_targets.len() > limits.max_color_attachments as usize {
            bail!(
                "render pipeline uses {} color-target slots, but the device limit is {}",
                self.color_targets.len(),
                limits.max_color_attachments,
            );
        }

        Self::validate_vertex_buffers(&self.vertex_buffers, &limits, features)?;
        Self::validate_primitive(self.primitive, features)?;

        if self.multisample.count == 0 {
            bail!("render pipeline sample count must be greater than zero");
        }

        if self.multisample.alpha_to_coverage_enabled && self.multisample.count == 1 {
            bail!("alpha-to-coverage requires a multisampled render pipeline");
        }

        if self.multiview_mask.is_some() && !features.contains(wgpu::Features::MULTIVIEW) {
            bail!("multiview render pipelines require Features::MULTIVIEW");
        }

        Ok(())
    }

    fn validate_constants(stage: &str, constants: &[(String, f64)]) -> Result<()> {
        if let Some((index, _)) = constants
            .iter()
            .enumerate()
            .find(|(_, (name, _))| name.is_empty())
        {
            bail!("render pipeline {stage} constant at index {index} has an empty name");
        }

        Ok(())
    }

    fn validate_vertex_buffers(
        layouts: &[GpuVertexBufferLayout],
        limits: &wgpu::Limits,
        features: wgpu::Features,
    ) -> Result<()> {
        let attribute_count = layouts
            .iter()
            .map(|layout| layout.attributes.len())
            .sum::<usize>();

        if attribute_count > limits.max_vertex_attributes as usize {
            bail!(
                "render pipeline uses {attribute_count} vertex attributes, but the device limit is {}",
                limits.max_vertex_attributes,
            );
        }

        let mut locations = HashSet::new();

        for (buffer_index, layout) in layouts.iter().enumerate() {
            if layout.array_stride > limits.max_vertex_buffer_array_stride as u64 {
                bail!(
                    "vertex buffer layout {buffer_index} has stride {}, but the device limit is {}",
                    layout.array_stride,
                    limits.max_vertex_buffer_array_stride,
                );
            }

            if layout.array_stride % wgpu::VERTEX_ALIGNMENT != 0 {
                bail!(
                    "vertex buffer layout {buffer_index} stride {} is not aligned to {} bytes",
                    layout.array_stride,
                    wgpu::VERTEX_ALIGNMENT,
                );
            }

            for attribute in &layout.attributes {
                if !locations.insert(attribute.shader_location) {
                    bail!(
                        "vertex shader location {} is declared more than once",
                        attribute.shader_location,
                    );
                }

                let end = attribute
                    .offset
                    .checked_add(attribute.format.size())
                    .ok_or_else(|| {
                        anyhow::anyhow!(
                            "vertex attribute {} byte range overflows",
                            attribute.shader_location,
                        )
                    })?;

                if layout.array_stride != 0 && end > layout.array_stride {
                    bail!(
                        "vertex attribute {} ends at byte {}, beyond vertex stride {}",
                        attribute.shader_location,
                        end,
                        layout.array_stride,
                    );
                }

                if matches!(
                    attribute.format,
                    wgpu::VertexFormat::Float64
                        | wgpu::VertexFormat::Float64x2
                        | wgpu::VertexFormat::Float64x3
                        | wgpu::VertexFormat::Float64x4
                ) && !features.contains(wgpu::Features::VERTEX_ATTRIBUTE_64BIT)
                {
                    bail!("64-bit vertex attributes require Features::VERTEX_ATTRIBUTE_64BIT");
                }
            }
        }

        Ok(())
    }

    fn validate_primitive(primitive: wgpu::PrimitiveState, features: wgpu::Features) -> Result<()> {
        match primitive.polygon_mode {
            wgpu::PolygonMode::Line if !features.contains(wgpu::Features::POLYGON_MODE_LINE) => {
                bail!("line polygon mode requires Features::POLYGON_MODE_LINE");
            }

            wgpu::PolygonMode::Point if !features.contains(wgpu::Features::POLYGON_MODE_POINT) => {
                bail!("point polygon mode requires Features::POLYGON_MODE_POINT");
            }

            _ => {}
        }

        if primitive.unclipped_depth && !features.contains(wgpu::Features::DEPTH_CLIP_CONTROL) {
            bail!("unclipped depth requires Features::DEPTH_CLIP_CONTROL");
        }

        if primitive.conservative && !features.contains(wgpu::Features::CONSERVATIVE_RASTERIZATION)
        {
            bail!("conservative rasterization requires Features::CONSERVATIVE_RASTERIZATION");
        }

        if primitive.conservative && primitive.polygon_mode != wgpu::PolygonMode::Fill {
            bail!("conservative rasterization requires PolygonMode::Fill");
        }

        let is_strip = matches!(
            primitive.topology,
            wgpu::PrimitiveTopology::LineStrip | wgpu::PrimitiveTopology::TriangleStrip
        );

        if !is_strip && primitive.strip_index_format.is_some() {
            bail!("strip index format can only be used with line-strip or triangle-strip topology");
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn owned_vertex_layout_keeps_attributes() {
        let layout = GpuVertexBufferLayout::new(20)
            .attribute(0, 0, wgpu::VertexFormat::Float32x3)
            .attribute(1, 12, wgpu::VertexFormat::Float32x2);

        assert_eq!(layout.array_stride_value(), 20);
        assert_eq!(layout.attribute_slice().len(), 2);
    }

    #[test]
    fn rejects_duplicate_vertex_locations() {
        let layouts = vec![
            GpuVertexBufferLayout::new(16).attribute(0, 0, wgpu::VertexFormat::Float32x2),
            GpuVertexBufferLayout::new(16).attribute(0, 0, wgpu::VertexFormat::Float32x2),
        ];

        let limits = wgpu::Limits::default();

        assert!(
            RenderPipelineBuilder::validate_vertex_buffers(
                &layouts,
                &limits,
                wgpu::Features::empty(),
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_attribute_beyond_stride() {
        let layouts =
            vec![GpuVertexBufferLayout::new(8).attribute(0, 4, wgpu::VertexFormat::Float32x2)];

        assert!(
            RenderPipelineBuilder::validate_vertex_buffers(
                &layouts,
                &wgpu::Limits::default(),
                wgpu::Features::empty(),
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_strip_index_format_for_triangle_list() {
        let primitive = wgpu::PrimitiveState {
            strip_index_format: Some(wgpu::IndexFormat::Uint32),
            ..Default::default()
        };

        assert!(
            RenderPipelineBuilder::validate_primitive(primitive, wgpu::Features::empty(),).is_err()
        );
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_render_pipeline_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let shader = gpu.shader("test render shader").wgsl(
            r#"
@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );

    return vec4<f32>(positions[vertex_index], 0.0, 1.0);
}
"#,
        );

        let layout = gpu.pipeline_layout("test render pipeline layout").build()?;

        let pipeline = gpu
            .render_pipeline("test render pipeline")
            .shader(&shader)
            .layout(&layout)
            .vertex_entry("vs_main")
            .without_fragment()
            .depth(wgpu::TextureFormat::Depth32Float)
            .build()?;

        assert_eq!(pipeline.label(), "test render pipeline");
        assert_eq!(pipeline.vertex_entry_point(), Some("vs_main"));
        assert_eq!(pipeline.fragment_entry_point(), None);
        assert!(pipeline.has_explicit_layout());
        assert_eq!(pipeline.vertex_buffer_count(), 0);
        assert_eq!(pipeline.color_target_count(), 0);
        assert!(pipeline.has_depth_stencil());
        assert_eq!(pipeline.sample_count(), 1);
        let _ = pipeline.raw();

        Ok(())
    }
}
