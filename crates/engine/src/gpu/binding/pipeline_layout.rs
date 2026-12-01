use anyhow::{Result, bail};

use crate::gpu::{AsWgpuBindGroupLayout, GpuContext};

/// A pipeline layout created through [`GpuContext`].
///
/// The wrapper retains lightweight metadata so later pipeline builders can
/// inspect the number of bind groups and immediate-data storage without
/// depending on the opaque `wgpu::PipelineLayout` handle.
pub struct GpuPipelineLayout {
    raw: wgpu::PipelineLayout,
    label: String,
    bind_group_layout_count: usize,
    immediate_size: u32,
}

impl GpuPipelineLayout {
    pub(crate) fn new(
        raw: wgpu::PipelineLayout,
        label: String,
        bind_group_layout_count: usize,
        immediate_size: u32,
    ) -> Self {
        Self {
            raw,
            label,
            bind_group_layout_count,
            immediate_size,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn bind_group_layout_count(&self) -> usize {
        self.bind_group_layout_count
    }

    pub fn immediate_size(&self) -> u32 {
        self.immediate_size
    }

    pub fn raw(&self) -> &wgpu::PipelineLayout {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::PipelineLayout {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::PipelineLayout`].
pub trait AsWgpuPipelineLayout {
    fn as_wgpu_pipeline_layout(&self) -> &wgpu::PipelineLayout;
}

impl AsWgpuPipelineLayout for GpuPipelineLayout {
    fn as_wgpu_pipeline_layout(&self) -> &wgpu::PipelineLayout {
        self.raw()
    }
}

impl AsWgpuPipelineLayout for wgpu::PipelineLayout {
    fn as_wgpu_pipeline_layout(&self) -> &wgpu::PipelineLayout {
        self
    }
}

pub struct PipelineLayoutBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    bind_group_layouts: Vec<Option<&'a wgpu::BindGroupLayout>>,
    immediate_size: u32,
}

impl<'a> PipelineLayoutBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            bind_group_layouts: Vec::new(),
            immediate_size: 0,
        }
    }

    /// Appends a bind group layout.
    ///
    /// The insertion order defines the bind group index used by the pipeline:
    /// the first layout is group 0, the second is group 1, and so on.
    pub fn bind_group_layout<L>(mut self, layout: &'a L) -> Self
    where
        L: AsWgpuBindGroupLayout + ?Sized,
    {
        self.bind_group_layouts
            .push(Some(layout.as_wgpu_bind_group_layout()));
        self
    }

    /// Appends an unused bind group slot.
    ///
    /// This is useful when a shader uses a later bind group index while an
    /// earlier group is intentionally absent.
    pub fn empty_bind_group_layout(mut self) -> Self {
        self.bind_group_layouts.push(None);
        self
    }

    /// Reserves immediate-data storage for the pipeline.
    ///
    /// A non-zero size requires `wgpu::Features::IMMEDIATES` and must be
    /// aligned to `wgpu::IMMEDIATE_DATA_ALIGNMENT`.
    pub fn immediate_size(mut self, size: u32) -> Self {
        self.immediate_size = size;
        self
    }

    pub fn build(self) -> Result<GpuPipelineLayout> {
        Self::validate(
            self.bind_group_layouts.len(),
            self.immediate_size,
            self.gpu.features(),
            &self.gpu.limits(),
        )?;

        let raw = self
            .gpu
            .device()
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(&self.label),
                bind_group_layouts: &self.bind_group_layouts,
                immediate_size: self.immediate_size,
            });

        Ok(GpuPipelineLayout::new(
            raw,
            self.label,
            self.bind_group_layouts.len(),
            self.immediate_size,
        ))
    }

    fn validate(
        bind_group_layout_count: usize,
        immediate_size: u32,
        features: wgpu::Features,
        limits: &wgpu::Limits,
    ) -> Result<()> {
        if bind_group_layout_count > limits.max_bind_groups as usize {
            bail!(
                "pipeline layout contains {} bind group slots, but the device limit is {}",
                bind_group_layout_count,
                limits.max_bind_groups,
            );
        }

        if immediate_size == 0 {
            return Ok(());
        }

        if !features.contains(wgpu::Features::IMMEDIATES) {
            bail!(
                "pipeline layout requests {} bytes of immediate data, but IMMEDIATES is not enabled",
                immediate_size,
            );
        }

        if !immediate_size.is_multiple_of(wgpu::IMMEDIATE_DATA_ALIGNMENT) {
            bail!(
                "pipeline layout immediate size {} is not aligned to {} bytes",
                immediate_size,
                wgpu::IMMEDIATE_DATA_ALIGNMENT,
            );
        }

        if immediate_size > limits.max_immediate_size {
            bail!(
                "pipeline layout immediate size {} exceeds the device limit {}",
                immediate_size,
                limits.max_immediate_size,
            );
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(max_bind_groups: u32, max_immediate_size: u32) -> wgpu::Limits {
        wgpu::Limits {
            max_bind_groups,
            max_immediate_size,
            ..wgpu::Limits::default()
        }
    }

    #[test]
    fn accepts_empty_pipeline_layout() {
        assert!(
            PipelineLayoutBuilder::validate(0, 0, wgpu::Features::empty(), &limits(4, 0),).is_ok()
        );
    }

    #[test]
    fn rejects_too_many_bind_group_slots() {
        assert!(
            PipelineLayoutBuilder::validate(5, 0, wgpu::Features::empty(), &limits(4, 0),).is_err()
        );
    }

    #[test]
    fn rejects_immediate_data_without_feature() {
        assert!(
            PipelineLayoutBuilder::validate(0, 16, wgpu::Features::empty(), &limits(4, 64),)
                .is_err()
        );
    }

    #[test]
    fn rejects_misaligned_immediate_size() {
        assert!(
            PipelineLayoutBuilder::validate(0, 6, wgpu::Features::IMMEDIATES, &limits(4, 64),)
                .is_err()
        );
    }

    #[test]
    fn rejects_immediate_size_above_limit() {
        assert!(
            PipelineLayoutBuilder::validate(0, 68, wgpu::Features::IMMEDIATES, &limits(4, 64),)
                .is_err()
        );
    }

    #[test]
    fn accepts_supported_immediate_size() {
        assert!(
            PipelineLayoutBuilder::validate(2, 64, wgpu::Features::IMMEDIATES, &limits(4, 64),)
                .is_ok()
        );
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_pipeline_layout_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let globals = gpu
            .bind_group_layout("globals")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .build()?;

        let resources = gpu
            .bind_group_layout("resources")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, false)
            .build()?;

        let layout = gpu
            .pipeline_layout("simulation pipeline layout")
            .bind_group_layout(&globals)
            .bind_group_layout(&resources)
            .build()?;

        assert_eq!(layout.label(), "simulation pipeline layout");
        assert_eq!(layout.bind_group_layout_count(), 2);
        assert_eq!(layout.immediate_size(), 0);
        let _ = layout.raw();

        Ok(())
    }
}
