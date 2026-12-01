use anyhow::{Result, bail};

use super::GpuContext;

pub trait AsWgpuSampler {
    fn as_wgpu_sampler(&self) -> &wgpu::Sampler;
}

impl AsWgpuSampler for wgpu::Sampler {
    fn as_wgpu_sampler(&self) -> &wgpu::Sampler {
        self
    }
}

pub struct GpuSampler {
    raw: wgpu::Sampler,
    label: String,
}

impl GpuSampler {
    pub(crate) fn new(raw: wgpu::Sampler, label: String) -> Self {
        Self { raw, label }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn raw(&self) -> &wgpu::Sampler {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::Sampler {
        self.raw
    }
}

impl AsWgpuSampler for GpuSampler {
    fn as_wgpu_sampler(&self) -> &wgpu::Sampler {
        self.raw()
    }
}

pub struct SamplerBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    descriptor: wgpu::SamplerDescriptor<'static>,
}

impl<'a> SamplerBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            descriptor: wgpu::SamplerDescriptor::default(),
        }
    }

    pub fn address_mode(mut self, mode: wgpu::AddressMode) -> Self {
        self.descriptor.address_mode_u = mode;
        self.descriptor.address_mode_v = mode;
        self.descriptor.address_mode_w = mode;
        self
    }

    pub fn address_mode_u(mut self, mode: wgpu::AddressMode) -> Self {
        self.descriptor.address_mode_u = mode;
        self
    }

    pub fn address_mode_v(mut self, mode: wgpu::AddressMode) -> Self {
        self.descriptor.address_mode_v = mode;
        self
    }

    pub fn address_mode_w(mut self, mode: wgpu::AddressMode) -> Self {
        self.descriptor.address_mode_w = mode;
        self
    }

    pub fn clamp_to_edge(self) -> Self {
        self.address_mode(wgpu::AddressMode::ClampToEdge)
    }

    pub fn repeat(self) -> Self {
        self.address_mode(wgpu::AddressMode::Repeat)
    }

    pub fn mirror_repeat(self) -> Self {
        self.address_mode(wgpu::AddressMode::MirrorRepeat)
    }

    pub fn clamp_to_border(self, color: wgpu::SamplerBorderColor) -> Self {
        self.address_mode(wgpu::AddressMode::ClampToBorder)
            .border_color(Some(color))
    }

    pub fn mag_filter(mut self, filter: wgpu::FilterMode) -> Self {
        self.descriptor.mag_filter = filter;
        self
    }

    pub fn min_filter(mut self, filter: wgpu::FilterMode) -> Self {
        self.descriptor.min_filter = filter;
        self
    }

    pub fn mipmap_filter(mut self, filter: wgpu::MipmapFilterMode) -> Self {
        self.descriptor.mipmap_filter = filter;
        self
    }

    pub fn nearest(mut self) -> Self {
        self.descriptor.mag_filter = wgpu::FilterMode::Nearest;
        self.descriptor.min_filter = wgpu::FilterMode::Nearest;
        self.descriptor.mipmap_filter = wgpu::MipmapFilterMode::Nearest;
        self
    }

    pub fn linear(mut self) -> Self {
        self.descriptor.mag_filter = wgpu::FilterMode::Linear;
        self.descriptor.min_filter = wgpu::FilterMode::Linear;
        self.descriptor.mipmap_filter = wgpu::MipmapFilterMode::Linear;
        self
    }

    pub fn lod_clamp(mut self, min: f32, max: f32) -> Self {
        self.descriptor.lod_min_clamp = min;
        self.descriptor.lod_max_clamp = max;
        self
    }

    pub fn compare(mut self, compare: wgpu::CompareFunction) -> Self {
        self.descriptor.compare = Some(compare);
        self
    }

    pub fn without_compare(mut self) -> Self {
        self.descriptor.compare = None;
        self
    }

    pub fn anisotropy_clamp(mut self, anisotropy_clamp: u16) -> Self {
        self.descriptor.anisotropy_clamp = anisotropy_clamp;
        self
    }

    pub fn border_color(mut self, border_color: Option<wgpu::SamplerBorderColor>) -> Self {
        self.descriptor.border_color = border_color;
        self
    }

    pub fn build(self) -> Result<GpuSampler> {
        Self::validate_descriptor(&self.descriptor, self.gpu.features())?;

        let label = self.label;
        let descriptor = wgpu::SamplerDescriptor {
            label: Some(&label),
            ..self.descriptor
        };
        let raw = self.gpu.device().create_sampler(&descriptor);

        Ok(GpuSampler::new(raw, label))
    }

    fn validate_descriptor(
        descriptor: &wgpu::SamplerDescriptor<'_>,
        features: wgpu::Features,
    ) -> Result<()> {
        if !descriptor.lod_min_clamp.is_finite() || !descriptor.lod_max_clamp.is_finite() {
            bail!("sampler LOD clamps must be finite");
        }

        if descriptor.lod_min_clamp < 0.0 {
            bail!(
                "sampler minimum LOD clamp must be non-negative: {}",
                descriptor.lod_min_clamp,
            );
        }

        if descriptor.lod_min_clamp > descriptor.lod_max_clamp {
            bail!(
                "sampler minimum LOD clamp {} exceeds maximum LOD clamp {}",
                descriptor.lod_min_clamp,
                descriptor.lod_max_clamp,
            );
        }

        if descriptor.anisotropy_clamp == 0 {
            bail!("sampler anisotropy clamp must be at least 1");
        }

        if descriptor.anisotropy_clamp > 1
            && (descriptor.mag_filter != wgpu::FilterMode::Linear
                || descriptor.min_filter != wgpu::FilterMode::Linear
                || descriptor.mipmap_filter != wgpu::MipmapFilterMode::Linear)
        {
            bail!("anisotropic filtering requires linear mag, min, and mipmap filters");
        }

        let uses_clamp_to_border = descriptor.address_mode_u == wgpu::AddressMode::ClampToBorder
            || descriptor.address_mode_v == wgpu::AddressMode::ClampToBorder
            || descriptor.address_mode_w == wgpu::AddressMode::ClampToBorder;

        if uses_clamp_to_border && !features.contains(wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER)
        {
            bail!("clamp-to-border sampling requires ADDRESS_MODE_CLAMP_TO_BORDER");
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_default_descriptor() {
        let descriptor = wgpu::SamplerDescriptor::default();

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_ok());
    }

    #[test]
    fn rejects_invalid_lod_range() {
        let descriptor = wgpu::SamplerDescriptor {
            lod_min_clamp: 2.0,
            lod_max_clamp: 1.0,
            ..Default::default()
        };

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_err());
    }

    #[test]
    fn rejects_zero_anisotropy() {
        let descriptor = wgpu::SamplerDescriptor {
            anisotropy_clamp: 0,
            ..Default::default()
        };

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_err());
    }

    #[test]
    fn rejects_anisotropy_without_linear_filters() {
        let descriptor = wgpu::SamplerDescriptor {
            anisotropy_clamp: 4,
            ..Default::default()
        };

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_err());
    }

    #[test]
    fn accepts_anisotropy_with_linear_filters() {
        let descriptor = wgpu::SamplerDescriptor {
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: 4,
            ..Default::default()
        };

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_ok());
    }

    #[test]
    fn rejects_clamp_to_border_without_feature() {
        let descriptor = wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToBorder,
            border_color: Some(wgpu::SamplerBorderColor::TransparentBlack),
            ..Default::default()
        };

        assert!(SamplerBuilder::validate_descriptor(&descriptor, wgpu::Features::empty()).is_err());
    }

    #[test]
    fn accepts_clamp_to_border_with_feature() {
        let descriptor = wgpu::SamplerDescriptor {
            address_mode_u: wgpu::AddressMode::ClampToBorder,
            border_color: Some(wgpu::SamplerBorderColor::TransparentBlack),
            ..Default::default()
        };

        assert!(
            SamplerBuilder::validate_descriptor(
                &descriptor,
                wgpu::Features::ADDRESS_MODE_CLAMP_TO_BORDER,
            )
            .is_ok()
        );
    }
}
