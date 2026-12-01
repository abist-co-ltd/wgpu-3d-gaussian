//! CPU training inputs independent of dataset storage and GPU execution.

use anyhow::{Context, Result, ensure};
use glam::UVec2;

use crate::camera::Camera;

/// Owns tightly packed row-major RGBA8 pixels with nonzero dimensions.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainingImage {
    size: UVec2,
    rgba8: Vec<u8>,
}

impl TrainingImage {
    /// Takes exactly width*height*4 bytes without color conversion.
    pub fn new(size: UVec2, rgba8: Vec<u8>) -> Result<Self> {
        ensure!(
            size.x > 0 && size.y > 0,
            "color target dimensions must be greater than zero"
        );

        let pixel_count = u64::from(size.x)
            .checked_mul(u64::from(size.y))
            .context("color target pixel count overflow")?;

        let expected_byte_size = pixel_count
            .checked_mul(4)
            .context("color target byte size overflow")?;

        let actual_byte_size =
            u64::try_from(rgba8.len()).context("color target byte size does not fit u64")?;

        ensure!(
            actual_byte_size == expected_byte_size,
            "color target byte length {actual_byte_size} \
             does not match expected RGBA8 size {expected_byte_size}"
        );

        Ok(Self { size, rgba8 })
    }

    /// Returns the image dimensions in pixels.
    pub fn size(&self) -> UVec2 {
        self.size
    }

    /// Borrows tightly packed RGBA8 bytes in row-major order.
    pub fn rgba8(&self) -> &[u8] {
        &self.rgba8
    }
}

/// Checks the shared nonempty, equally sized target policy without copying pixels.
pub fn validate_target_sizes<'a>(
    targets: impl IntoIterator<Item = &'a TrainingImage>,
) -> Result<UVec2> {
    let mut targets = targets.into_iter().peekable();
    let target_size = targets
        .peek()
        .context("color training dataset requires at least one training view")?
        .size();
    for (view_index, target) in targets.enumerate() {
        ensure!(
            target.size() == target_size,
            "training view {view_index} \
                 has target size {:?}, \
                 but expected {:?}",
            target.size(),
            target_size,
        );
    }
    Ok(target_size)
}

/// A prepared CPU camera and target, retaining the legacy manifest time value.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingView {
    camera: Camera,
    image: TrainingImage,
    time: f32,
}

impl TrainingView {
    /// Stores prepared input without introducing temporal rendering or extra validation.
    pub fn new(camera: Camera, image: TrainingImage, time: f32) -> Self {
        Self {
            camera,
            image,
            time,
        }
    }

    /// Returns the precomputed camera data.
    pub fn camera(&self) -> &Camera {
        &self.camera
    }

    /// Returns the target image.
    pub fn image(&self) -> &TrainingImage {
        &self.image
    }

    /// Returns the legacy scene time without normalization.
    pub fn time(&self) -> f32 {
        self.time
    }

    /// Transfers ownership of the camera, image and legacy time without copying pixels.
    pub fn into_parts(self) -> (Camera, TrainingImage, f32) {
        (self.camera, self.image, self.time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_rgba8_image_with_matching_size() {
        let image = TrainingImage::new(UVec2::new(2, 2), vec![255; 16]).unwrap();

        assert_eq!(image.size(), UVec2::new(2, 2));
        assert_eq!(image.rgba8(), &[255; 16]);
    }

    #[test]
    fn rejects_zero_sized_image() {
        assert!(TrainingImage::new(UVec2::new(0, 1), Vec::new(),).is_err());
    }

    #[test]
    fn rejects_rgba8_data_with_wrong_length() {
        assert!(TrainingImage::new(UVec2::new(2, 2), vec![0; 15],).is_err());
    }
}
