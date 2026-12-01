use std::collections::HashSet;

use anyhow::{Result, bail};

use crate::gpu::{AsWgpuBuffer, AsWgpuSampler, AsWgpuTextureView, GpuBindGroupLayout, GpuContext};

/// A bind group created through [`GpuContext`].
pub struct GpuBindGroup {
    raw: wgpu::BindGroup,
    label: String,
    bindings: Vec<u32>,
}

impl GpuBindGroup {
    pub(crate) fn new(raw: wgpu::BindGroup, label: String, bindings: Vec<u32>) -> Self {
        Self {
            raw,
            label,
            bindings,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn bindings(&self) -> &[u32] {
        &self.bindings
    }

    pub fn raw(&self) -> &wgpu::BindGroup {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::BindGroup {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::BindGroup`].
pub trait AsWgpuBindGroup {
    fn as_wgpu_bind_group(&self) -> &wgpu::BindGroup;
}

impl AsWgpuBindGroup for GpuBindGroup {
    fn as_wgpu_bind_group(&self) -> &wgpu::BindGroup {
        self.raw()
    }
}

impl AsWgpuBindGroup for wgpu::BindGroup {
    fn as_wgpu_bind_group(&self) -> &wgpu::BindGroup {
        self
    }
}

pub struct BindGroupBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    layout: &'a GpuBindGroupLayout,
    entries: Vec<wgpu::BindGroupEntry<'a>>,
}

impl<'a> BindGroupBuilder<'a> {
    pub(crate) fn new(
        gpu: &'a GpuContext,
        label: impl Into<String>,
        layout: &'a GpuBindGroupLayout,
    ) -> Self {
        Self {
            gpu,
            label: label.into(),
            layout,
            entries: Vec::new(),
        }
    }

    /// Adds a complete raw bind group entry.
    ///
    /// The convenience methods below cover the common scalar bindings. This
    /// method also allows binding arrays and future wgpu resource types.
    pub fn entry(mut self, entry: wgpu::BindGroupEntry<'a>) -> Self {
        self.entries.push(entry);
        self
    }

    pub fn buffer<B>(self, binding: u32, buffer: &'a B) -> Self
    where
        B: AsWgpuBuffer + ?Sized,
    {
        self.buffer_range(binding, buffer, 0, None)
    }

    pub fn buffer_range<B>(
        self,
        binding: u32,
        buffer: &'a B,
        offset: wgpu::BufferAddress,
        size: Option<wgpu::BufferSize>,
    ) -> Self
    where
        B: AsWgpuBuffer + ?Sized,
    {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: buffer.as_wgpu_buffer(),
                offset,
                size,
            }),
        })
    }

    pub fn texture_view<V>(self, binding: u32, view: &'a V) -> Self
    where
        V: AsWgpuTextureView + ?Sized,
    {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view.as_wgpu_texture_view()),
        })
    }

    pub fn sampler<S>(self, binding: u32, sampler: &'a S) -> Self
    where
        S: AsWgpuSampler + ?Sized,
    {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::Sampler(sampler.as_wgpu_sampler()),
        })
    }

    pub fn buffer_array(self, binding: u32, buffers: &'a [wgpu::BufferBinding<'a>]) -> Self {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::BufferArray(buffers),
        })
    }

    pub fn texture_view_array(self, binding: u32, views: &'a [&'a wgpu::TextureView]) -> Self {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureViewArray(views),
        })
    }

    pub fn sampler_array(self, binding: u32, samplers: &'a [&'a wgpu::Sampler]) -> Self {
        self.entry(wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::SamplerArray(samplers),
        })
    }

    pub fn build(mut self) -> Result<GpuBindGroup> {
        Self::validate_entries(self.layout.entries(), &self.entries, &self.gpu.limits())?;

        self.entries.sort_by_key(|entry| entry.binding);

        let bindings = self
            .entries
            .iter()
            .map(|entry| entry.binding)
            .collect::<Vec<_>>();

        let raw = self
            .gpu
            .device()
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&self.label),
                layout: self.layout.raw(),
                entries: &self.entries,
            });

        Ok(GpuBindGroup::new(raw, self.label, bindings))
    }

    fn validate_entries(
        layout_entries: &[wgpu::BindGroupLayoutEntry],
        entries: &[wgpu::BindGroupEntry<'_>],
        limits: &wgpu::Limits,
    ) -> Result<()> {
        let mut bindings = HashSet::with_capacity(entries.len());

        for entry in entries {
            if !bindings.insert(entry.binding) {
                bail!("bind group contains duplicate binding {}", entry.binding);
            }

            let layout_entry = layout_entries
                .iter()
                .find(|layout_entry| layout_entry.binding == entry.binding)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "bind group contains binding {}, but the layout has no matching entry",
                        entry.binding,
                    )
                })?;

            Self::validate_entry(layout_entry, &entry.resource, limits)?;
        }

        for layout_entry in layout_entries {
            if !bindings.contains(&layout_entry.binding) {
                bail!(
                    "bind group is missing resource for layout binding {}",
                    layout_entry.binding,
                );
            }
        }

        Ok(())
    }

    fn validate_entry(
        layout_entry: &wgpu::BindGroupLayoutEntry,
        resource: &wgpu::BindingResource<'_>,
        limits: &wgpu::Limits,
    ) -> Result<()> {
        let (actual_kind, actual_count, is_array) = Self::resource_shape(resource);

        let expected_kind = match layout_entry.ty {
            wgpu::BindingType::Buffer { .. } => BoundResourceKind::Buffer,
            wgpu::BindingType::Sampler(_) => BoundResourceKind::Sampler,
            wgpu::BindingType::Texture { .. } | wgpu::BindingType::StorageTexture { .. } => {
                BoundResourceKind::TextureView
            }
            _ => {
                bail!(
                    "bind group layout binding {} uses a resource type that is not supported by BindGroupBuilder",
                    layout_entry.binding,
                );
            }
        };

        if actual_kind != expected_kind {
            bail!(
                "bind group binding {} expects {}, but received {}",
                layout_entry.binding,
                expected_kind.label(),
                actual_kind.label(),
            );
        }

        match layout_entry.count {
            None if is_array => {
                bail!(
                    "bind group binding {} expects a single {}, but received an array",
                    layout_entry.binding,
                    expected_kind.label(),
                );
            }

            Some(_) if !is_array => {
                bail!(
                    "bind group binding {} expects a {} array, but received a single resource",
                    layout_entry.binding,
                    expected_kind.label(),
                );
            }

            Some(expected_count) => {
                let expected_count = expected_count.get() as usize;

                if actual_count == 0 {
                    bail!(
                        "bind group binding {} contains an empty resource array",
                        layout_entry.binding,
                    );
                }

                if actual_count != expected_count {
                    bail!(
                        "bind group binding {} array length {} does not match layout count {}",
                        layout_entry.binding,
                        actual_count,
                        expected_count,
                    );
                }
            }

            None => {}
        }

        if let (
            wgpu::BindingType::Buffer {
                ty,
                min_binding_size,
                ..
            },
            wgpu::BindingResource::Buffer(binding),
        ) = (&layout_entry.ty, resource)
        {
            Self::validate_buffer_binding(
                layout_entry.binding,
                *ty,
                *min_binding_size,
                binding,
                limits,
            )?;
        }

        if let (
            wgpu::BindingType::Buffer {
                ty,
                min_binding_size,
                ..
            },
            wgpu::BindingResource::BufferArray(bindings),
        ) = (&layout_entry.ty, resource)
        {
            for binding in *bindings {
                Self::validate_buffer_binding(
                    layout_entry.binding,
                    *ty,
                    *min_binding_size,
                    binding,
                    limits,
                )?;
            }
        }

        Ok(())
    }

    fn validate_buffer_binding(
        binding_index: u32,
        ty: wgpu::BufferBindingType,
        min_binding_size: Option<wgpu::BufferSize>,
        binding: &wgpu::BufferBinding<'_>,
        limits: &wgpu::Limits,
    ) -> Result<()> {
        let alignment = match ty {
            wgpu::BufferBindingType::Uniform => limits.min_uniform_buffer_offset_alignment as u64,
            wgpu::BufferBindingType::Storage { .. } => {
                limits.min_storage_buffer_offset_alignment as u64
            }
        };

        if alignment > 0 && !binding.offset.is_multiple_of(alignment) {
            bail!(
                "bind group binding {} offset {} is not aligned to {} bytes",
                binding_index,
                binding.offset,
                alignment,
            );
        }

        if let (Some(minimum), Some(actual)) = (min_binding_size, binding.size)
            && actual.get() < minimum.get()
        {
            bail!(
                "bind group binding {} size {} is smaller than layout minimum {}",
                binding_index,
                actual.get(),
                minimum.get(),
            );
        }

        Ok(())
    }

    fn resource_shape(resource: &wgpu::BindingResource<'_>) -> (BoundResourceKind, usize, bool) {
        match resource {
            wgpu::BindingResource::Buffer(_) => (BoundResourceKind::Buffer, 1, false),
            wgpu::BindingResource::BufferArray(resources) => {
                (BoundResourceKind::Buffer, resources.len(), true)
            }
            wgpu::BindingResource::Sampler(_) => (BoundResourceKind::Sampler, 1, false),
            wgpu::BindingResource::SamplerArray(resources) => {
                (BoundResourceKind::Sampler, resources.len(), true)
            }
            wgpu::BindingResource::TextureView(_) => (BoundResourceKind::TextureView, 1, false),
            wgpu::BindingResource::TextureViewArray(resources) => {
                (BoundResourceKind::TextureView, resources.len(), true)
            }
            _ => (BoundResourceKind::Unsupported, 1, false),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BoundResourceKind {
    Buffer,
    TextureView,
    Sampler,
    Unsupported,
}

impl BoundResourceKind {
    const fn label(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::TextureView => "texture view",
            Self::Sampler => "sampler",
            Self::Unsupported => "unsupported resource",
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use super::*;

    fn buffer_layout_entry(binding: u32, count: Option<NonZeroU32>) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: NonZeroU64::new(16),
            },
            count,
        }
    }

    #[test]
    fn accepts_matching_scalar_binding_shape() {
        let entry = buffer_layout_entry(0, None);

        assert_eq!(
            match entry.ty {
                wgpu::BindingType::Buffer { .. } => BoundResourceKind::Buffer,
                _ => BoundResourceKind::Unsupported,
            },
            BoundResourceKind::Buffer,
        );
    }

    #[test]
    fn identifies_array_layout_binding() {
        let entry = buffer_layout_entry(0, NonZeroU32::new(4));

        assert_eq!(entry.count.unwrap().get(), 4);
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_bind_group_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let params = gpu.buffer("params").uniform(&[1.0_f32, 2.0, 3.0, 4.0])?;

        let texture = gpu
            .texture("sampled texture")
            .size_2d(glam::UVec2::ONE)
            .format(wgpu::TextureFormat::Rgba8Unorm)
            .usage(wgpu::TextureUsages::TEXTURE_BINDING)
            .build()?;

        let sampler = gpu.sampler("sampled texture sampler").linear().build()?;

        let layout = gpu
            .bind_group_layout("params layout")
            .uniform_buffer(0, wgpu::ShaderStages::COMPUTE)
            .float_texture_2d(1, wgpu::ShaderStages::COMPUTE, true)
            .filtering_sampler(2, wgpu::ShaderStages::COMPUTE)
            .build()?;

        let bind_group = gpu
            .bind_group("params bind group", &layout)
            .buffer(0, &params)
            .texture_view(1, &texture)
            .sampler(2, &sampler)
            .build()?;

        assert_eq!(bind_group.label(), "params bind group");
        assert_eq!(bind_group.bindings(), &[0, 1, 2]);
        let _ = bind_group.raw();

        Ok(())
    }
}
