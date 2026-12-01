use anyhow::{Result, bail};

use crate::gpu::{AsWgpuPipelineLayout, AsWgpuShaderModule, GpuContext};

/// A compute pipeline created through [`GpuContext`].
///
/// This wrapper keeps lightweight metadata while still exposing the raw
/// [`wgpu::ComputePipeline`] when lower-level access is required.
pub struct GpuComputePipeline {
    raw: wgpu::ComputePipeline,
    label: String,
    entry_point: Option<String>,
    has_explicit_layout: bool,
}

impl GpuComputePipeline {
    pub(crate) fn new(
        raw: wgpu::ComputePipeline,
        label: String,
        entry_point: Option<String>,
        has_explicit_layout: bool,
    ) -> Self {
        Self {
            raw,
            label,
            entry_point,
            has_explicit_layout,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns the explicitly selected entry point.
    ///
    /// `None` means that `wgpu` inferred the only compute entry point in the
    /// shader module.
    pub fn entry_point(&self) -> Option<&str> {
        self.entry_point.as_deref()
    }

    pub fn has_explicit_layout(&self) -> bool {
        self.has_explicit_layout
    }

    pub fn raw(&self) -> &wgpu::ComputePipeline {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::ComputePipeline {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::ComputePipeline`].
pub trait AsWgpuComputePipeline {
    fn as_wgpu_compute_pipeline(&self) -> &wgpu::ComputePipeline;
}

impl AsWgpuComputePipeline for GpuComputePipeline {
    fn as_wgpu_compute_pipeline(&self) -> &wgpu::ComputePipeline {
        self.raw()
    }
}

impl AsWgpuComputePipeline for wgpu::ComputePipeline {
    fn as_wgpu_compute_pipeline(&self) -> &wgpu::ComputePipeline {
        self
    }
}

/// Builds a compute pipeline from a shader module and an optional explicit
/// pipeline layout.
pub struct ComputePipelineBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    shader: Option<&'a wgpu::ShaderModule>,
    layout: Option<&'a wgpu::PipelineLayout>,
    entry_point: Option<String>,
    constants: Vec<(String, f64)>,
    zero_initialize_workgroup_memory: bool,
}

impl<'a> ComputePipelineBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            shader: None,
            layout: None,
            entry_point: None,
            constants: Vec::new(),
            zero_initialize_workgroup_memory: true,
        }
    }

    pub fn shader<S>(mut self, shader: &'a S) -> Self
    where
        S: AsWgpuShaderModule + ?Sized,
    {
        self.shader = Some(shader.as_wgpu_shader_module());
        self
    }

    /// Uses an explicit pipeline layout.
    ///
    /// Explicit layouts are recommended when bind groups are shared between
    /// multiple pipelines.
    pub fn layout<L>(mut self, layout: &'a L) -> Self
    where
        L: AsWgpuPipelineLayout + ?Sized,
    {
        self.layout = Some(layout.as_wgpu_pipeline_layout());
        self
    }

    /// Requests a layout inferred from the shader module.
    ///
    /// This is the default. Bind groups created from an inferred layout are
    /// generally intended for use with this pipeline only.
    pub fn automatic_layout(mut self) -> Self {
        self.layout = None;
        self
    }

    pub fn entry(mut self, entry_point: impl Into<String>) -> Self {
        self.entry_point = Some(entry_point.into());
        self
    }

    pub fn infer_entry(mut self) -> Self {
        self.entry_point = None;
        self
    }

    /// Sets a pipeline-overridable WGSL constant.
    ///
    /// Repeated names are passed to `wgpu` in insertion order; the last value
    /// is used, matching the WebGPU pipeline-constant rules.
    pub fn constant(mut self, name: impl Into<String>, value: f64) -> Self {
        self.constants.push((name.into(), value));
        self
    }

    /// Controls zero initialization of workgroup memory.
    ///
    /// The WebGPU-compatible default is `true`. Disabling it may avoid the
    /// initialization cost in cross-platform applications that always write
    /// the memory before reading it.
    pub fn zero_initialize_workgroup_memory(mut self, enabled: bool) -> Self {
        self.zero_initialize_workgroup_memory = enabled;
        self
    }

    pub fn build(self) -> Result<GpuComputePipeline> {
        Self::validate(
            self.shader.is_some(),
            self.entry_point.as_deref(),
            &self.constants,
        )?;

        let shader = self
            .shader
            .expect("compute pipeline shader was validated above");

        let constant_refs = self
            .constants
            .iter()
            .map(|(name, value)| (name.as_str(), *value))
            .collect::<Vec<_>>();

        let raw = self
            .gpu
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(&self.label),
                layout: self.layout,
                module: shader,
                entry_point: self.entry_point.as_deref(),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constant_refs,
                    zero_initialize_workgroup_memory: self.zero_initialize_workgroup_memory,
                },
                cache: None,
            });

        Ok(GpuComputePipeline::new(
            raw,
            self.label,
            self.entry_point,
            self.layout.is_some(),
        ))
    }

    fn validate(
        has_shader: bool,
        entry_point: Option<&str>,
        constants: &[(String, f64)],
    ) -> Result<()> {
        if !has_shader {
            bail!("compute pipeline requires a shader module");
        }

        if entry_point.is_some_and(str::is_empty) {
            bail!("compute pipeline entry point must not be empty");
        }

        if let Some((index, _)) = constants
            .iter()
            .enumerate()
            .find(|(_, (name, _))| name.is_empty())
        {
            bail!(
                "compute pipeline constant at index {} has an empty name",
                index,
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_missing_shader() {
        assert!(ComputePipelineBuilder::validate(false, Some("main"), &[]).is_err());
    }

    #[test]
    fn rejects_empty_entry_point() {
        assert!(ComputePipelineBuilder::validate(true, Some(""), &[]).is_err());
    }

    #[test]
    fn accepts_inferred_entry_point() {
        assert!(ComputePipelineBuilder::validate(true, None, &[]).is_ok());
    }

    #[test]
    fn rejects_empty_constant_name() {
        let constants = vec![(String::new(), 1.0)];

        assert!(ComputePipelineBuilder::validate(true, Some("main"), &constants).is_err());
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_compute_pipeline_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let shader = gpu.shader("test compute shader").wgsl(
            r#"
@compute @workgroup_size(1)
fn main() {
}
"#,
        );

        let layout = gpu
            .pipeline_layout("test compute pipeline layout")
            .build()?;

        let pipeline = gpu
            .compute_pipeline("test compute pipeline")
            .shader(&shader)
            .layout(&layout)
            .entry("main")
            .build()?;

        assert_eq!(pipeline.label(), "test compute pipeline");
        assert_eq!(pipeline.entry_point(), Some("main"));
        assert!(pipeline.has_explicit_layout());
        let _ = pipeline.raw();

        Ok(())
    }
}
