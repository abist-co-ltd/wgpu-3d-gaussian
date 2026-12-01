use super::GpuContext;

/// A shader module created by [`GpuContext`].
pub struct GpuShader {
    raw: wgpu::ShaderModule,
    label: String,
}

impl GpuShader {
    pub(crate) fn new(raw: wgpu::ShaderModule, label: String) -> Self {
        Self { raw, label }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn raw(&self) -> &wgpu::ShaderModule {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::ShaderModule {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::ShaderModule`].
///
/// This allows future pipeline builders to accept either [`GpuShader`] or a
/// shader module created directly through `wgpu`.
pub trait AsWgpuShaderModule {
    fn as_wgpu_shader_module(&self) -> &wgpu::ShaderModule;
}

impl AsWgpuShaderModule for GpuShader {
    fn as_wgpu_shader_module(&self) -> &wgpu::ShaderModule {
        self.raw()
    }
}

impl AsWgpuShaderModule for wgpu::ShaderModule {
    fn as_wgpu_shader_module(&self) -> &wgpu::ShaderModule {
        self
    }
}

pub struct ShaderBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
}

impl<'a> ShaderBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
        }
    }

    /// Creates a shader module from WGSL source code.
    ///
    /// Both borrowed source such as `include_str!(...)` and owned `String`
    /// values can be passed through `AsRef<str>`.
    pub fn wgsl(self, source: impl AsRef<str>) -> GpuShader {
        let source = source.as_ref();
        let raw = self
            .gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(&self.label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            });

        GpuShader::new(raw, self.label)
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::*;

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_wgsl_shader_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let shader = gpu.shader("test compute shader").wgsl(
            r#"
@compute @workgroup_size(1)
fn main() {
}
"#,
        );

        assert_eq!(shader.label(), "test compute shader");
        let _ = shader.raw();

        Ok(())
    }
}
