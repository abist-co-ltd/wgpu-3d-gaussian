//! Bounded CPU decoding, GPU target residency, and independent editor preview requests.
//!
//! All GPU writes stay on the caller's queue. CPU image references are dropped before
//! changing the decode window so evicted images cannot outlive the configured budget.
use super::GpuColorTarget;
use anyhow::{Result, ensure};
use dataset::{
    image_cache::{ImageCache, ImageCacheStats},
    image_source::ImageSource,
};
use engine::gpu::GpuContext;
use glam::UVec2;
use splat::training::TrainingImage;

/// Resident target limits. Editor display uses at most one additional GPU image.
#[derive(Clone, Copy, Debug)]
pub struct ImageCacheConfig {
    pub cpu_images: usize,
    pub gpu_images: usize,
}
impl Default for ImageCacheConfig {
    fn default() -> Self {
        Self {
            cpu_images: 4,
            gpu_images: 2,
        }
    }
}
impl ImageCacheConfig {
    pub fn validate(self) -> Result<Self> {
        ensure!(
            self.cpu_images > 0,
            "--cpu-cache-images must be greater than zero"
        );
        ensure!(
            self.gpu_images > 0,
            "--gpu-cache-images must be greater than zero"
        );
        Ok(self)
    }
}

/// The CLI waits for a decode; the editor polls and draws another frame on a miss.
pub(super) enum ImageLoadMode {
    Wait,
    Poll,
}

/// Holds image resources only; camera metadata and optimizer state belong to the trainer.
pub(super) struct TrainingImageCache {
    images: ImageCache,
    // Oldest entry first; a hit moves an entry to the end without reallocating its texture.
    targets: Vec<(usize, GpuColorTarget)>,
    cache_config: ImageCacheConfig,
    // The display slot must not be evicted by training while a camera is selected.
    preview_target: Option<(usize, GpuColorTarget)>,
    preview_pending: bool,
    view_count: usize,
    target_size: UVec2,
}

impl TrainingImageCache {
    pub(super) fn new(
        sources: Vec<ImageSource>,
        target_size: UVec2,
        config: ImageCacheConfig,
    ) -> Result<Self> {
        let cache_config = config.validate()?;
        let view_count = sources.len();
        let images = ImageCache::new(sources, cache_config.cpu_images)?;
        images.request(0..view_count)?;
        Ok(Self {
            images,
            targets: Vec::new(),
            cache_config,
            preview_target: None,
            preview_pending: false,
            view_count,
            target_size,
        })
    }

    /// Logical bytes of allocated textures, excluding the trainer's readback buffer.
    pub(super) fn tracked_memory(&self) -> u64 {
        (self.targets.len() + usize::from(self.preview_target.is_some())) as u64
            * u64::from(self.target_size.x)
            * u64::from(self.target_size.y)
            * 4
    }

    pub(super) fn stats(&self) -> ImageCacheStats {
        self.images.stats()
    }

    /// Borrows a resident target; evicted and not-yet-loaded views return None.
    pub(super) fn target(&self, view_index: usize) -> Option<&GpuColorTarget> {
        self.targets
            .iter()
            .find(|(index, _)| *index == view_index)
            .map(|(_, target)| target)
            .or_else(|| {
                self.preview_target
                    .as_ref()
                    .filter(|(index, _)| *index == view_index)
                    .map(|(_, target)| target)
            })
    }

    /// Requests a bounded sequential window, skipping targets already resident on the GPU.
    fn request_window(&self, first: usize) -> Result<()> {
        self.images.request(
            (0..self.view_count)
                .map(|offset| (first + offset) % self.view_count)
                .filter(|index| !self.targets.iter().any(|(resident, _)| resident == index)),
        )
    }

    pub(super) fn prepare_target(
        &mut self,
        gpu: &GpuContext,
        index: usize,
        mode: ImageLoadMode,
    ) -> Result<bool> {
        ensure!(index < self.view_count, "invalid training view {index}");
        if let Some(position) = self
            .targets
            .iter()
            .position(|(resident, _)| *resident == index)
        {
            let entry = self.targets.remove(position);
            self.targets.push(entry);
            self.request_window((index + 1) % self.view_count)?;
            return Ok(true);
        }
        self.request_window(index)?;
        let image = match mode {
            ImageLoadMode::Wait => Some(self.images.get(index)?),
            ImageLoadMode::Poll => self.images.try_get(index)?,
        };
        let Some(image) = image else {
            return Ok(false);
        };
        let reusable = if self.targets.len() == self.cache_config.gpu_images {
            Some(self.targets.remove(0).1)
        } else {
            None
        };
        let target = upload_target(gpu, &image, reusable)?;
        self.targets.push((index, target));
        drop(image);
        // Start CPU decoding for future steps before submitting the current GPU work.
        self.request_window((index + 1) % self.view_count)?;
        Ok(true)
    }

    /// Avoids blocking the editor's UI thread on disk reads or image decoding.
    pub(super) fn prepare_next_target(
        &mut self,
        gpu: &GpuContext,
        next_view_index: usize,
    ) -> Result<bool> {
        if self.preview_pending {
            return Ok(false);
        }
        self.prepare_target(gpu, next_view_index, ImageLoadMode::Poll)
    }

    pub(super) fn cancel_preview_request(&mut self) {
        self.preview_pending = false;
    }

    /// Returns None while the selected image is loading; the caller must retry next frame.
    pub(super) fn preview_target(
        &mut self,
        gpu: &GpuContext,
        index: usize,
        next_view_index: usize,
    ) -> Result<Option<&GpuColorTarget>> {
        ensure!(index < self.view_count, "invalid preview view {index}");
        if self
            .preview_target
            .as_ref()
            .is_some_and(|(resident, _)| *resident == index)
        {
            self.preview_pending = false;
            return Ok(self.preview_target.as_ref().map(|(_, target)| target));
        }
        // One display slot is independent of eviction from the training slots.
        self.preview_pending = true;
        self.images.request(std::iter::once(index).chain(
            (0..self.view_count).map(|offset| (next_view_index + offset) % self.view_count),
        ))?;
        let Some(image) = self.images.try_get(index)? else {
            return Ok(None);
        };
        let reusable = self.preview_target.take().map(|(_, target)| target);
        let target = upload_target(gpu, &image, reusable)?;
        drop(image);
        self.preview_target = Some((index, target));
        self.preview_pending = false;
        self.request_window(next_view_index)?;
        Ok(self.preview_target.as_ref().map(|(_, target)| target))
    }
}

/// Reuses a submitted slot without changing the target format or pixel conversion.
fn upload_target(
    gpu: &GpuContext,
    image: &TrainingImage,
    reusable: Option<GpuColorTarget>,
) -> Result<GpuColorTarget> {
    match reusable {
        Some(mut target) => {
            target.update(gpu, image)?;
            Ok(target)
        }
        None => GpuColorTarget::new(gpu, image),
    }
}
