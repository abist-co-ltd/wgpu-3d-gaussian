use anyhow::{Result, bail};
use glam::UVec2;

use super::GpuContext;

pub trait AsWgpuTexture {
    fn as_wgpu_texture(&self) -> &wgpu::Texture;
}

impl AsWgpuTexture for wgpu::Texture {
    fn as_wgpu_texture(&self) -> &wgpu::Texture {
        self
    }
}

pub trait AsWgpuTextureView {
    fn as_wgpu_texture_view(&self) -> &wgpu::TextureView;
}

impl AsWgpuTextureView for wgpu::TextureView {
    fn as_wgpu_texture_view(&self) -> &wgpu::TextureView {
        self
    }
}

/// Row pitch and copy extent for a padded WebGPU texture-to-buffer transfer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextureReadbackLayout {
    size: UVec2,
    format: wgpu::TextureFormat,
    unpadded_bytes_per_row: u32,
    padded_bytes_per_row: u32,
    buffer_size: wgpu::BufferAddress,
}

impl TextureReadbackLayout {
    pub fn new_2d(size: UVec2, format: wgpu::TextureFormat) -> Result<Self> {
        if size.x == 0 || size.y == 0 {
            bail!("texture readback size must be greater than zero");
        }

        if format.is_compressed() {
            bail!(
                "compressed texture format {format:?} is not supported by the 2D readback layout"
            );
        }

        if format.is_depth_stencil_format() {
            bail!(
                "depth/stencil texture format {format:?} is not supported by the color readback layout"
            );
        }

        if format.is_multi_planar_format() {
            bail!(
                "multi-planar texture format {format:?} is not supported by the 2D readback layout"
            );
        }

        let bytes_per_texel = format.block_copy_size(None).ok_or_else(|| {
            anyhow::anyhow!("texture format {format:?} does not have a color copy footprint")
        })?;

        let unpadded_bytes_per_row = size.x.checked_mul(bytes_per_texel).ok_or_else(|| {
            anyhow::anyhow!(
                "texture readback row size overflows u32 for {}x{} {format:?}",
                size.x,
                size.y,
            )
        })?;

        let padded_bytes_per_row =
            align_up_u32(unpadded_bytes_per_row, wgpu::COPY_BYTES_PER_ROW_ALIGNMENT)?;

        let buffer_size = u64::from(padded_bytes_per_row)
            .checked_mul(u64::from(size.y))
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "texture readback buffer size overflows u64 for {}x{} {format:?}",
                    size.x,
                    size.y,
                )
            })?;

        Ok(Self {
            size,
            format,
            unpadded_bytes_per_row,
            padded_bytes_per_row,
            buffer_size,
        })
    }

    pub fn size(&self) -> UVec2 {
        self.size
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn unpadded_bytes_per_row(&self) -> u32 {
        self.unpadded_bytes_per_row
    }

    pub fn padded_bytes_per_row(&self) -> u32 {
        self.padded_bytes_per_row
    }

    pub fn buffer_size(&self) -> wgpu::BufferAddress {
        self.buffer_size
    }

    pub fn remove_padding(&self, bytes: &[u8]) -> Result<Vec<u8>> {
        let expected_size = usize::try_from(self.buffer_size).map_err(|_| {
            anyhow::anyhow!(
                "texture readback buffer size {} does not fit usize",
                self.buffer_size,
            )
        })?;

        if bytes.len() != expected_size {
            bail!(
                "texture readback byte length {} does not match expected padded size {}",
                bytes.len(),
                expected_size,
            );
        }

        let padded_row = self.padded_bytes_per_row as usize;
        let unpadded_row = self.unpadded_bytes_per_row as usize;
        let output_size = unpadded_row
            .checked_mul(self.size.y as usize)
            .ok_or_else(|| anyhow::anyhow!("texture readback output size overflows usize"))?;

        let mut output = Vec::with_capacity(output_size);

        for row in bytes.chunks_exact(padded_row) {
            output.extend_from_slice(&row[..unpadded_row]);
        }

        Ok(output)
    }

    /// Returns the aligned buffer layout for a direct texture-to-buffer copy.
    pub fn texel_copy_buffer_layout(&self) -> wgpu::TexelCopyBufferLayout {
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(self.padded_bytes_per_row),
            rows_per_image: None,
        }
    }

    /// Returns the extent of the single image covered by this readback layout.
    pub fn copy_extent(&self) -> wgpu::Extent3d {
        wgpu::Extent3d {
            width: self.size.x,
            height: self.size.y,
            depth_or_array_layers: 1,
        }
    }
}

fn align_up_u32(value: u32, alignment: u32) -> Result<u32> {
    debug_assert!(alignment > 0);

    let remainder = value % alignment;

    if remainder == 0 {
        return Ok(value);
    }

    value
        .checked_add(alignment - remainder)
        .ok_or_else(|| anyhow::anyhow!("aligned row size overflows u32"))
}

/// Owned texture, default view, descriptor metadata, and upload queue.
pub struct GpuTexture {
    raw: wgpu::Texture,
    default_view: wgpu::TextureView,
    label: String,
    size: wgpu::Extent3d,
    mip_level_count: u32,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
    view_formats: Vec<wgpu::TextureFormat>,
}

impl GpuTexture {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        raw: wgpu::Texture,
        default_view: wgpu::TextureView,
        label: String,
        size: wgpu::Extent3d,
        mip_level_count: u32,
        sample_count: u32,
        dimension: wgpu::TextureDimension,
        format: wgpu::TextureFormat,
        usage: wgpu::TextureUsages,
        view_formats: Vec<wgpu::TextureFormat>,
    ) -> Self {
        Self {
            raw,
            default_view,
            label,
            size,
            mip_level_count,
            sample_count,
            dimension,
            format,
            usage,
            view_formats,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn size(&self) -> wgpu::Extent3d {
        self.size
    }

    pub fn size_2d(&self) -> UVec2 {
        UVec2::new(self.size.width, self.size.height)
    }

    pub fn mip_level_count(&self) -> u32 {
        self.mip_level_count
    }

    pub fn sample_count(&self) -> u32 {
        self.sample_count
    }

    pub fn dimension(&self) -> wgpu::TextureDimension {
        self.dimension
    }

    pub fn format(&self) -> wgpu::TextureFormat {
        self.format
    }

    pub fn usage(&self) -> wgpu::TextureUsages {
        self.usage
    }

    pub fn view_formats(&self) -> &[wgpu::TextureFormat] {
        &self.view_formats
    }

    pub fn raw(&self) -> &wgpu::Texture {
        &self.raw
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.default_view
    }

    pub fn create_view(&self, descriptor: &wgpu::TextureViewDescriptor<'_>) -> wgpu::TextureView {
        self.raw.create_view(descriptor)
    }

    pub fn into_raw(self) -> wgpu::Texture {
        self.raw
    }

    pub fn readback_layout_2d(&self) -> Result<TextureReadbackLayout> {
        if self.dimension != wgpu::TextureDimension::D2 {
            bail!(
                "texture '{}' is not 2D and cannot use the 2D readback layout",
                self.label,
            );
        }

        if self.size.depth_or_array_layers != 1 {
            bail!(
                "texture '{}' has {} array layers; the 2D readback layout supports one layer",
                self.label,
                self.size.depth_or_array_layers,
            );
        }

        if self.sample_count != 1 {
            bail!(
                "texture '{}' is multisampled; resolve it before readback",
                self.label,
            );
        }

        TextureReadbackLayout::new_2d(self.size_2d(), self.format)
    }
}

impl AsWgpuTexture for GpuTexture {
    fn as_wgpu_texture(&self) -> &wgpu::Texture {
        self.raw()
    }
}

impl AsWgpuTextureView for GpuTexture {
    fn as_wgpu_texture_view(&self) -> &wgpu::TextureView {
        self.view()
    }
}

/// Builds textures with explicit format, dimensions, and usage validation.
pub struct TextureBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    size: Option<wgpu::Extent3d>,
    mip_level_count: u32,
    sample_count: u32,
    dimension: wgpu::TextureDimension,
    format: Option<wgpu::TextureFormat>,
    usage: wgpu::TextureUsages,
    view_formats: Vec<wgpu::TextureFormat>,
}

impl<'a> TextureBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            size: None,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: None,
            usage: wgpu::TextureUsages::empty(),
            view_formats: Vec::new(),
        }
    }

    pub fn size(mut self, size: wgpu::Extent3d) -> Self {
        self.size = Some(size);
        self
    }

    pub fn size_2d(self, size: UVec2) -> Self {
        self.size(wgpu::Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        })
    }

    pub fn mip_level_count(mut self, mip_level_count: u32) -> Self {
        self.mip_level_count = mip_level_count;
        self
    }

    pub fn sample_count(mut self, sample_count: u32) -> Self {
        self.sample_count = sample_count;
        self
    }

    pub fn dimension(mut self, dimension: wgpu::TextureDimension) -> Self {
        self.dimension = dimension;
        self
    }

    pub fn format(mut self, format: wgpu::TextureFormat) -> Self {
        self.format = Some(format);
        self
    }

    pub fn usage(mut self, usage: wgpu::TextureUsages) -> Self {
        self.usage = usage;
        self
    }

    pub fn add_usage(mut self, usage: wgpu::TextureUsages) -> Self {
        self.usage |= usage;
        self
    }

    pub fn view_formats(
        mut self,
        view_formats: impl IntoIterator<Item = wgpu::TextureFormat>,
    ) -> Self {
        self.view_formats = view_formats.into_iter().collect();
        self
    }

    pub fn render_target_2d(self, size: UVec2, format: wgpu::TextureFormat) -> Result<GpuTexture> {
        self.size_2d(size)
            .format(format)
            .with_required_usage(wgpu::TextureUsages::RENDER_ATTACHMENT)
            .build()
    }

    pub fn depth_2d(self, size: UVec2) -> Result<GpuTexture> {
        self.render_target_2d(size, wgpu::TextureFormat::Depth32Float)
    }

    pub fn storage_2d(self, size: UVec2, format: wgpu::TextureFormat) -> Result<GpuTexture> {
        self.size_2d(size)
            .format(format)
            .with_required_usage(wgpu::TextureUsages::STORAGE_BINDING)
            .build()
    }

    pub fn sampled_2d_with_data(
        self,
        size: UVec2,
        format: wgpu::TextureFormat,
        data: &[u8],
    ) -> Result<GpuTexture> {
        let bytes_per_row = Self::validate_2d_upload_data(size, format, data.len())?;
        let gpu = self.gpu;

        let texture = self
            .size_2d(size)
            .format(format)
            .with_required_usage(
                wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            )
            .build()?;

        gpu.queue().write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: texture.raw(),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(bytes_per_row),
                rows_per_image: Some(size.y),
            },
            texture.size(),
        );

        Ok(texture)
    }

    pub fn build(self) -> Result<GpuTexture> {
        let size = self
            .size
            .ok_or_else(|| anyhow::anyhow!("texture '{}' has no size", self.label))?;
        let format = self
            .format
            .ok_or_else(|| anyhow::anyhow!("texture '{}' has no format", self.label))?;

        let allowed_usages = self
            .gpu
            .adapter()
            .get_texture_format_features(format)
            .allowed_usages;

        Self::validate_descriptor(
            &self.label,
            size,
            self.mip_level_count,
            self.sample_count,
            self.dimension,
            self.usage,
            allowed_usages,
            &self.gpu.limits(),
        )?;

        let raw = self.gpu.device().create_texture(&wgpu::TextureDescriptor {
            label: Some(&self.label),
            size,
            mip_level_count: self.mip_level_count,
            sample_count: self.sample_count,
            dimension: self.dimension,
            format,
            usage: self.usage,
            view_formats: &self.view_formats,
        });

        let default_view = raw.create_view(&wgpu::TextureViewDescriptor::default());

        Ok(GpuTexture::new(
            raw,
            default_view,
            self.label,
            size,
            self.mip_level_count,
            self.sample_count,
            self.dimension,
            format,
            self.usage,
            self.view_formats,
        ))
    }

    fn with_required_usage(mut self, usage: wgpu::TextureUsages) -> Self {
        self.usage |= usage;
        self
    }

    #[allow(clippy::too_many_arguments)]
    fn validate_descriptor(
        label: &str,
        size: wgpu::Extent3d,
        mip_level_count: u32,
        sample_count: u32,
        dimension: wgpu::TextureDimension,
        usage: wgpu::TextureUsages,
        allowed_usages: wgpu::TextureUsages,
        limits: &wgpu::Limits,
    ) -> Result<()> {
        if size.width == 0 || size.height == 0 || size.depth_or_array_layers == 0 {
            bail!("texture '{label}' dimensions must be greater than zero");
        }

        if mip_level_count == 0 {
            bail!("texture '{label}' must have at least one mip level");
        }

        if sample_count == 0 {
            bail!("texture '{label}' must have at least one sample");
        }

        if usage.is_empty() {
            bail!("texture '{label}' must have at least one usage");
        }

        let unsupported_usages = usage & !allowed_usages;

        if !unsupported_usages.is_empty() {
            bail!("texture '{label}' format does not support usages: {unsupported_usages:?}");
        }

        if usage.contains(wgpu::TextureUsages::TRANSIENT_ATTACHMENT) {
            let allowed_transient_usages =
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TRANSIENT_ATTACHMENT;

            if !usage.contains(wgpu::TextureUsages::RENDER_ATTACHMENT)
                || !(usage & !allowed_transient_usages).is_empty()
            {
                bail!("texture '{label}' with TRANSIENT_ATTACHMENT may only use RENDER_ATTACHMENT");
            }
        }

        match dimension {
            wgpu::TextureDimension::D1 => {
                if size.height != 1 || size.depth_or_array_layers != 1 {
                    bail!("1D texture '{label}' must have height 1 and one array layer");
                }

                if size.width > limits.max_texture_dimension_1d {
                    bail!(
                        "1D texture '{label}' width {} exceeds device limit {}",
                        size.width,
                        limits.max_texture_dimension_1d,
                    );
                }
            }
            wgpu::TextureDimension::D2 => {
                if size.width > limits.max_texture_dimension_2d
                    || size.height > limits.max_texture_dimension_2d
                {
                    bail!(
                        "2D texture '{label}' size {}x{} exceeds device limit {}",
                        size.width,
                        size.height,
                        limits.max_texture_dimension_2d,
                    );
                }

                if size.depth_or_array_layers > limits.max_texture_array_layers {
                    bail!(
                        "2D texture '{label}' array layers {} exceed device limit {}",
                        size.depth_or_array_layers,
                        limits.max_texture_array_layers,
                    );
                }
            }
            wgpu::TextureDimension::D3 => {
                if size.width > limits.max_texture_dimension_3d
                    || size.height > limits.max_texture_dimension_3d
                    || size.depth_or_array_layers > limits.max_texture_dimension_3d
                {
                    bail!(
                        "3D texture '{label}' size {}x{}x{} exceeds device limit {}",
                        size.width,
                        size.height,
                        size.depth_or_array_layers,
                        limits.max_texture_dimension_3d,
                    );
                }
            }
        }

        let max_mip_level_count = Self::max_mip_level_count(size, dimension);

        if mip_level_count > max_mip_level_count {
            bail!(
                "texture '{label}' requests {mip_level_count} mip levels, but its size supports at most {max_mip_level_count}"
            );
        }

        if sample_count > 1 {
            if dimension != wgpu::TextureDimension::D2 {
                bail!("multisampled texture '{label}' must be 2D");
            }

            if mip_level_count != 1 {
                bail!("multisampled texture '{label}' must have exactly one mip level");
            }
        }

        Ok(())
    }

    fn max_mip_level_count(size: wgpu::Extent3d, dimension: wgpu::TextureDimension) -> u32 {
        let largest_dimension = match dimension {
            wgpu::TextureDimension::D1 => size.width,
            wgpu::TextureDimension::D2 => size.width.max(size.height),
            wgpu::TextureDimension::D3 => {
                size.width.max(size.height).max(size.depth_or_array_layers)
            }
        };

        u32::BITS - largest_dimension.leading_zeros()
    }

    fn validate_2d_upload_data(
        size: UVec2,
        format: wgpu::TextureFormat,
        data_len: usize,
    ) -> Result<u32> {
        if size.x == 0 || size.y == 0 {
            bail!("texture upload dimensions must be greater than zero");
        }

        if format.is_compressed() {
            bail!("compressed texture format {format:?} is not supported by 2D upload");
        }

        if format.is_depth_stencil_format() {
            bail!("depth/stencil texture format {format:?} is not supported by color upload");
        }

        if format.is_multi_planar_format() {
            bail!("multi-planar texture format {format:?} is not supported by 2D upload");
        }

        let bytes_per_texel = format.block_copy_size(None).ok_or_else(|| {
            anyhow::anyhow!("texture format {format:?} does not have a color copy footprint")
        })?;
        let bytes_per_row = size
            .x
            .checked_mul(bytes_per_texel)
            .ok_or_else(|| anyhow::anyhow!("texture upload row size overflows u32"))?;
        let expected_data_len = u64::from(bytes_per_row)
            .checked_mul(u64::from(size.y))
            .ok_or_else(|| anyhow::anyhow!("texture upload byte size overflows u64"))?;
        let actual_data_len = u64::try_from(data_len)
            .map_err(|_| anyhow::anyhow!("texture upload byte size does not fit u64"))?;

        if actual_data_len != expected_data_len {
            bail!(
                "texture upload byte length {actual_data_len} does not match expected size {expected_data_len}"
            );
        }

        Ok(bytes_per_row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn validate(
        size: wgpu::Extent3d,
        mip_level_count: u32,
        sample_count: u32,
        dimension: wgpu::TextureDimension,
        usage: wgpu::TextureUsages,
    ) -> Result<()> {
        TextureBuilder::validate_descriptor(
            "test",
            size,
            mip_level_count,
            sample_count,
            dimension,
            usage,
            wgpu::TextureUsages::all(),
            &wgpu::Limits::default(),
        )
    }

    #[test]
    fn accepts_basic_2d_texture() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 128,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                1,
                1,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .is_ok()
        );
    }

    #[test]
    fn rejects_zero_texture_extent() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 0,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                1,
                1,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_empty_texture_usage() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                1,
                1,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::empty(),
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_unsupported_texture_usage() {
        let result = TextureBuilder::validate_descriptor(
            "test",
            wgpu::Extent3d {
                width: 64,
                height: 64,
                depth_or_array_layers: 1,
            },
            1,
            1,
            wgpu::TextureDimension::D2,
            wgpu::TextureUsages::STORAGE_BINDING,
            wgpu::TextureUsages::TEXTURE_BINDING,
            &wgpu::Limits::default(),
        );

        assert!(result.is_err());
    }

    #[test]
    fn rejects_transient_attachment_with_other_usages() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                1,
                1,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TRANSIENT_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_too_many_mip_levels() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 8,
                    height: 8,
                    depth_or_array_layers: 1,
                },
                5,
                1,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::TEXTURE_BINDING,
            )
            .is_err()
        );
    }

    #[test]
    fn rejects_multisampled_texture_with_multiple_mips() {
        assert!(
            validate(
                wgpu::Extent3d {
                    width: 64,
                    height: 64,
                    depth_or_array_layers: 1,
                },
                2,
                4,
                wgpu::TextureDimension::D2,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            )
            .is_err()
        );
    }

    #[test]
    fn readback_layout_aligns_rows_to_256_bytes() {
        let layout =
            TextureReadbackLayout::new_2d(UVec2::new(32, 16), wgpu::TextureFormat::Rgba8Unorm)
                .unwrap();

        assert_eq!(layout.unpadded_bytes_per_row(), 128);
        assert_eq!(layout.padded_bytes_per_row(), 256);
        assert_eq!(layout.buffer_size(), 4096);
    }

    #[test]
    fn readback_layout_removes_row_padding() {
        let layout =
            TextureReadbackLayout::new_2d(UVec2::new(2, 2), wgpu::TextureFormat::Rgba8Unorm)
                .unwrap();

        let mut padded = vec![0_u8; layout.buffer_size() as usize];
        padded[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);

        let second_row = layout.padded_bytes_per_row() as usize;
        padded[second_row..second_row + 8].copy_from_slice(&[9, 10, 11, 12, 13, 14, 15, 16]);

        assert_eq!(
            layout.remove_padding(&padded).unwrap(),
            vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        );
    }

    #[test]
    fn readback_layout_rejects_depth_format() {
        assert!(
            TextureReadbackLayout::new_2d(UVec2::new(32, 32), wgpu::TextureFormat::Depth32Float,)
                .is_err()
        );
    }

    #[test]
    fn upload_layout_accepts_tightly_packed_rgba8_data() {
        assert_eq!(
            TextureBuilder::validate_2d_upload_data(
                UVec2::new(2, 2),
                wgpu::TextureFormat::Rgba8Unorm,
                16,
            )
            .unwrap(),
            8,
        );
    }

    #[test]
    fn upload_layout_rejects_wrong_data_length() {
        assert!(
            TextureBuilder::validate_2d_upload_data(
                UVec2::new(2, 2),
                wgpu::TextureFormat::Rgba8Unorm,
                15,
            )
            .is_err()
        );
    }

    #[test]
    fn upload_layout_rejects_depth_format() {
        assert!(
            TextureBuilder::validate_2d_upload_data(
                UVec2::new(2, 2),
                wgpu::TextureFormat::Depth32Float,
                16,
            )
            .is_err()
        );
    }
}
