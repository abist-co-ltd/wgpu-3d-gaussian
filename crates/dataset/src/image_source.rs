//! File-backed training inputs. Inspect headers at startup and decode on demand.
use anyhow::{Context, Result, ensure};
use glam::UVec2;
use splat::{
    camera::Camera,
    training::{TrainingImage, TrainingView},
};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

#[derive(Clone, Debug)]
pub enum ImageSource {
    File {
        path: PathBuf,
        source_size: UVec2,
        size: UVec2,
    },
    Memory(Arc<TrainingImage>),
}
impl ImageSource {
    pub fn file(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let (width, height) = image::image_dimensions(&path)
            .with_context(|| format!("failed to inspect target image: {}", path.display()))?;
        ensure!(
            width > 0 && height > 0,
            "empty target image: {}",
            path.display()
        );
        let size = UVec2::new(width, height);
        Ok(Self::File {
            path,
            source_size: size,
            size,
        })
    }

    /// Sets the decoded output size while keeping the original file dimensions for validation.
    pub fn with_output_size(self, size: UVec2) -> Result<Self> {
        ensure!(
            size.x > 0 && size.y > 0,
            "output image size must be nonzero"
        );
        match self {
            Self::File {
                path, source_size, ..
            } => Ok(Self::File {
                path,
                source_size,
                size,
            }),
            Self::Memory(_) => anyhow::bail!("cannot resize an in-memory image source"),
        }
    }

    pub fn size(&self) -> UVec2 {
        match self {
            Self::File { size, .. } => *size,
            Self::Memory(image) => image.size(),
        }
    }
    pub fn load(&self) -> Result<Arc<TrainingImage>> {
        match self {
            Self::Memory(image) => Ok(image.clone()),
            Self::File {
                path,
                source_size,
                size,
            } => {
                let rgba = image::open(path)
                    .with_context(|| format!("failed to decode target image: {}", path.display()))?
                    .to_rgba8();
                ensure!(
                    UVec2::new(rgba.width(), rgba.height()) == *source_size,
                    "target image dimensions changed: {}",
                    path.display()
                );
                let rgba = if size == source_size {
                    rgba
                } else {
                    image::imageops::resize(
                        &rgba,
                        size.x,
                        size.y,
                        image::imageops::FilterType::Lanczos3,
                    )
                };
                Ok(Arc::new(TrainingImage::new(*size, rgba.into_raw())?))
            }
        }
    }
}
impl From<TrainingImage> for ImageSource {
    fn from(image: TrainingImage) -> Self {
        Self::Memory(Arc::new(image))
    }
}

#[derive(Clone, Debug)]
pub struct ImageView {
    pub camera: Camera,
    pub image: ImageSource,
    pub time: f32,
}
impl ImageView {
    pub fn load(self) -> Result<TrainingView> {
        let image = self.image.load()?;
        Ok(TrainingView::new(
            self.camera,
            Arc::unwrap_or_clone(image),
            self.time,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};

    #[test]
    fn file_source_resizes_on_decode_without_changing_source_file() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("target.png");
        let original = RgbaImage::from_pixel(8, 6, Rgba([10, 20, 30, 255]));
        original.save(&path)?;

        let source = ImageSource::file(&path)?.with_output_size(UVec2::new(4, 3))?;
        assert_eq!(source.size(), UVec2::new(4, 3));
        let decoded = source.load()?;
        assert_eq!(decoded.size(), UVec2::new(4, 3));
        let expected = RgbaImage::from_pixel(4, 3, Rgba([10, 20, 30, 255]));
        assert_eq!(decoded.rgba8(), expected.as_raw().as_slice());
        assert_eq!(image::image_dimensions(path)?, (8, 6));
        Ok(())
    }

    #[test]
    fn metadata_does_not_retain_pixels_and_decode_preserves_rgba() -> Result<()> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("target.png");
        RgbaImage::from_pixel(3, 2, Rgba([10, 20, 30, 40])).save(&path)?;
        let source = ImageSource::file(&path)?;
        assert!(matches!(source, ImageSource::File { .. }));
        assert_eq!(source.size(), UVec2::new(3, 2));
        let replacement = RgbaImage::from_pixel(3, 2, Rgba([50, 60, 70, 80]));
        replacement.save(path)?;
        assert_eq!(source.load()?.rgba8(), replacement.as_raw());
        Ok(())
    }
}
