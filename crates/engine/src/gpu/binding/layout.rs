use std::{collections::HashSet, num::NonZeroU64};

use anyhow::{Result, bail};

use crate::gpu::GpuContext;

/// A bind group layout created through [`GpuContext`].
///
/// The original entries are retained so later builders can validate bind group
/// resources and pipeline layouts without relying on reflection from the opaque
/// `wgpu::BindGroupLayout` handle.
pub struct GpuBindGroupLayout {
    raw: wgpu::BindGroupLayout,
    label: String,
    entries: Vec<wgpu::BindGroupLayoutEntry>,
}

impl GpuBindGroupLayout {
    pub(crate) fn new(
        raw: wgpu::BindGroupLayout,
        label: String,
        entries: Vec<wgpu::BindGroupLayoutEntry>,
    ) -> Self {
        Self {
            raw,
            label,
            entries,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn entries(&self) -> &[wgpu::BindGroupLayoutEntry] {
        &self.entries
    }

    pub fn entry(&self, binding: u32) -> Option<&wgpu::BindGroupLayoutEntry> {
        self.entries
            .binary_search_by_key(&binding, |entry| entry.binding)
            .ok()
            .map(|index| &self.entries[index])
    }

    pub fn raw(&self) -> &wgpu::BindGroupLayout {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::BindGroupLayout {
        self.raw
    }
}

/// Provides access to a raw [`wgpu::BindGroupLayout`].
pub trait AsWgpuBindGroupLayout {
    fn as_wgpu_bind_group_layout(&self) -> &wgpu::BindGroupLayout;
}

impl AsWgpuBindGroupLayout for GpuBindGroupLayout {
    fn as_wgpu_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        self.raw()
    }
}

impl AsWgpuBindGroupLayout for wgpu::BindGroupLayout {
    fn as_wgpu_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        self
    }
}

pub struct BindGroupLayoutBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    entries: Vec<wgpu::BindGroupLayoutEntry>,
}

impl<'a> BindGroupLayoutBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            entries: Vec::new(),
        }
    }

    /// Adds a complete raw layout entry.
    ///
    /// Convenience methods below cover the common non-array binding types.
    pub fn entry(mut self, entry: wgpu::BindGroupLayoutEntry) -> Self {
        self.entries.push(entry);
        self
    }

    pub fn buffer(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::BufferBindingType,
        has_dynamic_offset: bool,
        min_binding_size: Option<NonZeroU64>,
    ) -> Self {
        self.entry(wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset,
                min_binding_size,
            },
            count: None,
        })
    }

    pub fn uniform_buffer(self, binding: u32, visibility: wgpu::ShaderStages) -> Self {
        self.buffer(
            binding,
            visibility,
            wgpu::BufferBindingType::Uniform,
            false,
            None,
        )
    }

    pub fn uniform_buffer_sized(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        min_binding_size: NonZeroU64,
    ) -> Self {
        self.buffer(
            binding,
            visibility,
            wgpu::BufferBindingType::Uniform,
            false,
            Some(min_binding_size),
        )
    }

    pub fn storage_buffer(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        read_only: bool,
    ) -> Self {
        self.buffer(
            binding,
            visibility,
            wgpu::BufferBindingType::Storage { read_only },
            false,
            None,
        )
    }

    pub fn storage_buffer_sized(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        read_only: bool,
        min_binding_size: NonZeroU64,
    ) -> Self {
        self.buffer(
            binding,
            visibility,
            wgpu::BufferBindingType::Storage { read_only },
            false,
            Some(min_binding_size),
        )
    }

    pub fn sampler(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        ty: wgpu::SamplerBindingType,
    ) -> Self {
        self.entry(wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Sampler(ty),
            count: None,
        })
    }

    pub fn filtering_sampler(self, binding: u32, visibility: wgpu::ShaderStages) -> Self {
        self.sampler(binding, visibility, wgpu::SamplerBindingType::Filtering)
    }

    pub fn non_filtering_sampler(self, binding: u32, visibility: wgpu::ShaderStages) -> Self {
        self.sampler(binding, visibility, wgpu::SamplerBindingType::NonFiltering)
    }

    pub fn comparison_sampler(self, binding: u32, visibility: wgpu::ShaderStages) -> Self {
        self.sampler(binding, visibility, wgpu::SamplerBindingType::Comparison)
    }

    pub fn texture(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        sample_type: wgpu::TextureSampleType,
        view_dimension: wgpu::TextureViewDimension,
        multisampled: bool,
    ) -> Self {
        self.entry(wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Texture {
                sample_type,
                view_dimension,
                multisampled,
            },
            count: None,
        })
    }

    pub fn texture_2d(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        sample_type: wgpu::TextureSampleType,
    ) -> Self {
        self.texture(
            binding,
            visibility,
            sample_type,
            wgpu::TextureViewDimension::D2,
            false,
        )
    }

    pub fn float_texture_2d(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        filterable: bool,
    ) -> Self {
        self.texture_2d(
            binding,
            visibility,
            wgpu::TextureSampleType::Float { filterable },
        )
    }

    pub fn depth_texture_2d(self, binding: u32, visibility: wgpu::ShaderStages) -> Self {
        self.texture_2d(binding, visibility, wgpu::TextureSampleType::Depth)
    }

    pub fn storage_texture(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        access: wgpu::StorageTextureAccess,
        format: wgpu::TextureFormat,
        view_dimension: wgpu::TextureViewDimension,
    ) -> Self {
        self.entry(wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::StorageTexture {
                access,
                format,
                view_dimension,
            },
            count: None,
        })
    }

    pub fn storage_texture_2d(
        self,
        binding: u32,
        visibility: wgpu::ShaderStages,
        access: wgpu::StorageTextureAccess,
        format: wgpu::TextureFormat,
    ) -> Self {
        self.storage_texture(
            binding,
            visibility,
            access,
            format,
            wgpu::TextureViewDimension::D2,
        )
    }

    pub fn build(mut self) -> Result<GpuBindGroupLayout> {
        Self::validate_entries(&self.entries, self.gpu.features())?;
        self.entries.sort_by_key(|entry| entry.binding);

        let raw = self
            .gpu
            .device()
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(&self.label),
                entries: &self.entries,
            });

        Ok(GpuBindGroupLayout::new(raw, self.label, self.entries))
    }

    fn validate_entries(
        entries: &[wgpu::BindGroupLayoutEntry],
        features: wgpu::Features,
    ) -> Result<()> {
        let mut bindings = HashSet::with_capacity(entries.len());
        let has_binding_array = entries.iter().any(|entry| entry.count.is_some());

        for entry in entries {
            if !bindings.insert(entry.binding) {
                bail!(
                    "bind group layout contains duplicate binding {}",
                    entry.binding
                );
            }

            if entry.visibility.is_empty() {
                bail!(
                    "bind group layout binding {} has empty shader visibility",
                    entry.binding,
                );
            }

            let Some(_) = entry.count else {
                continue;
            };

            match entry.ty {
                wgpu::BindingType::Buffer { ty, .. } => {
                    if !features.contains(wgpu::Features::BUFFER_BINDING_ARRAY) {
                        bail!(
                            "buffer binding array at binding {} requires BUFFER_BINDING_ARRAY",
                            entry.binding,
                        );
                    }

                    if matches!(ty, wgpu::BufferBindingType::Storage { .. })
                        && !features.contains(wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY)
                    {
                        bail!(
                            "storage buffer binding array at binding {} requires STORAGE_RESOURCE_BINDING_ARRAY",
                            entry.binding,
                        );
                    }
                }

                wgpu::BindingType::Texture { .. } | wgpu::BindingType::Sampler(_) => {
                    if !features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY) {
                        bail!(
                            "texture or sampler binding array at binding {} requires TEXTURE_BINDING_ARRAY",
                            entry.binding,
                        );
                    }
                }

                wgpu::BindingType::StorageTexture { .. }
                    if (!features.contains(wgpu::Features::TEXTURE_BINDING_ARRAY)
                        || !features.contains(wgpu::Features::STORAGE_RESOURCE_BINDING_ARRAY)) =>
                {
                    bail!(
                        "storage texture binding array at binding {} requires TEXTURE_BINDING_ARRAY and STORAGE_RESOURCE_BINDING_ARRAY",
                        entry.binding,
                    );
                }

                _ => {}
            }
        }

        if has_binding_array {
            for entry in entries {
                if let wgpu::BindingType::Buffer {
                    ty,
                    has_dynamic_offset,
                    ..
                } = entry.ty
                {
                    if has_dynamic_offset {
                        bail!(
                            "binding arrays cannot be combined with dynamic buffer binding {}",
                            entry.binding,
                        );
                    }

                    if ty == wgpu::BufferBindingType::Uniform {
                        bail!(
                            "binding arrays cannot be combined with uniform buffer binding {}",
                            entry.binding,
                        );
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::num::{NonZeroU32, NonZeroU64};

    use super::*;

    fn uniform_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }

    #[test]
    fn accepts_unique_entries() {
        let entries = [uniform_entry(0), uniform_entry(1)];

        assert!(
            BindGroupLayoutBuilder::validate_entries(&entries, wgpu::Features::empty(),).is_ok()
        );
    }

    #[test]
    fn rejects_duplicate_bindings() {
        let entries = [uniform_entry(0), uniform_entry(0)];

        assert!(
            BindGroupLayoutBuilder::validate_entries(&entries, wgpu::Features::empty(),).is_err()
        );
    }

    #[test]
    fn rejects_empty_visibility() {
        let mut entry = uniform_entry(0);
        entry.visibility = wgpu::ShaderStages::empty();

        assert!(
            BindGroupLayoutBuilder::validate_entries(&[entry], wgpu::Features::empty(),).is_err()
        );
    }

    #[test]
    fn rejects_texture_array_without_feature() {
        let entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: NonZeroU32::new(4),
        };

        assert!(
            BindGroupLayoutBuilder::validate_entries(&[entry], wgpu::Features::empty(),).is_err()
        );
    }

    #[test]
    fn accepts_texture_array_with_feature() {
        let entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: NonZeroU32::new(4),
        };

        assert!(
            BindGroupLayoutBuilder::validate_entries(
                &[entry],
                wgpu::Features::TEXTURE_BINDING_ARRAY,
            )
            .is_ok()
        );
    }

    #[test]
    fn stores_minimum_binding_size() {
        let size = NonZeroU64::new(64).unwrap();
        let entry = wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: false,
                min_binding_size: Some(size),
            },
            count: None,
        };

        assert!(
            BindGroupLayoutBuilder::validate_entries(&[entry], wgpu::Features::empty(),).is_ok()
        );
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn creates_bind_group_layout_on_headless_gpu() -> Result<()> {
        let gpu = pollster::block_on(GpuContext::new_headless())?;

        let layout = gpu
            .bind_group_layout("simulation layout")
            .storage_buffer(0, wgpu::ShaderStages::COMPUTE, false)
            .uniform_buffer(1, wgpu::ShaderStages::COMPUTE)
            .build()?;

        assert_eq!(layout.label(), "simulation layout");
        assert_eq!(layout.entries().len(), 2);
        assert_eq!(layout.entry(0).unwrap().binding, 0);
        assert_eq!(layout.entry(1).unwrap().binding, 1);
        let _ = layout.raw();

        Ok(())
    }
}
