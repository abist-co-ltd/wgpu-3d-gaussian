//! One decoding worker with a bounded window, including the in-flight reservation.
use crate::image_source::ImageSource;
use anyhow::{Context, Result, bail, ensure};
use splat::training::TrainingImage;
use std::{
    collections::HashMap,
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::Instant,
};

type Decoded = std::result::Result<Arc<TrainingImage>, String>;
// The single worker reserves one slot before dropping the mutex to decode.
// Request replacement may evict ready results, but never releases that reservation.
#[derive(Default)]
struct State {
    wanted: Vec<usize>,
    ready: HashMap<usize, Decoded>,
    in_flight: Option<usize>,
    stop: bool,
    decoded: u64,
    decode_ms: f64,
    peak_slots: usize,
}
struct Shared {
    state: Mutex<State>,
    changed: Condvar,
}

impl Shared {
    // Poison recovery lets the panic handler mark the worker stopped and wake waiters.
    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|error| error.into_inner())
    }

    fn wait<'a>(&self, state: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        self.changed
            .wait(state)
            .unwrap_or_else(|error| error.into_inner())
    }
}

/// Logical decoded-pixel usage. Decoder scratch and upload staging are not included.
#[derive(Clone, Copy, Debug, Default)]
pub struct ImageCacheStats {
    pub ready_images: usize,
    pub in_flight_images: usize,
    pub ready_bytes: u64,
    pub reserved_bytes: u64,
    pub peak_slots: usize,
    pub decoded_images: u64,
    pub decode_ms: f64,
}

/// One bounded decode window shared by a foreground caller and one worker.
///
/// Returned Arc values borrow a cache allocation logically: callers must release
/// them before replacing the request window, otherwise they retain evicted pixels.
pub struct ImageCache {
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    capacity: usize,
    sources: Arc<Vec<ImageSource>>,
}
impl ImageCache {
    pub fn new(sources: Vec<ImageSource>, capacity: usize) -> Result<Self> {
        ensure!(
            capacity > 0,
            "CPU image cache capacity must be greater than zero"
        );
        ensure!(
            !sources.is_empty(),
            "image cache requires at least one source"
        );
        let sources = Arc::new(sources);
        let shared = Arc::new(Shared {
            state: Mutex::new(State::default()),
            changed: Condvar::new(),
        });
        let worker_shared = shared.clone();
        let worker_sources = sources.clone();
        let worker = thread::Builder::new()
            .name("training-image-loader".into())
            .spawn(move || {
                // Turn an unexpected decoder panic into a stopped worker, so waiters cannot hang.
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    worker_loop(&worker_shared, &worker_sources, capacity);
                }));
                if outcome.is_err() {
                    let mut state = worker_shared.lock();
                    state.stop = true;
                    worker_shared.changed.notify_all();
                }
            })
            .context("failed to spawn training image loader")?;
        Ok(Self {
            shared,
            worker: Some(worker),
            capacity,
            sources,
        })
    }

    /// Replaces the request window; duplicates and requests beyond capacity are discarded.
    /// Caller-owned image references must be released before changing this window.
    pub fn request(&self, indices: impl IntoIterator<Item = usize>) -> Result<()> {
        let mut wanted = Vec::new();
        for index in indices {
            ensure!(
                index < self.sources.len(),
                "invalid training image index {index}"
            );
            if !wanted.contains(&index) {
                wanted.push(index);
            }
            if wanted.len() == self.capacity {
                break;
            }
        }
        let mut state = self.shared.lock();
        ensure!(!state.stop, "image loader stopped");
        state.ready.retain(|index, _| wanted.contains(index));
        state.wanted = wanted;
        self.shared.changed.notify_all();
        Ok(())
    }
    /// Nonblocking polling for the editor. Errors retain their image index and path.
    pub fn try_get(&self, index: usize) -> Result<Option<Arc<TrainingImage>>> {
        let state = self.shared.lock();
        ensure!(!state.stop, "image loader stopped");
        match state.ready.get(&index) {
            Some(Ok(image)) => Ok(Some(image.clone())),
            Some(Err(error)) => bail!("{error}"),
            None => Ok(None),
        }
    }
    /// Blocking CLI path. The requested image must belong to the current window.
    pub fn get(&self, index: usize) -> Result<Arc<TrainingImage>> {
        let mut state = self.shared.lock();
        loop {
            ensure!(!state.stop, "image loader stopped");
            ensure!(
                state.wanted.contains(&index),
                "image {index} was not requested"
            );
            if let Some(result) = state.ready.get(&index) {
                return result.clone().map_err(anyhow::Error::msg);
            }
            state = self.shared.wait(state);
        }
    }
    pub fn stats(&self) -> ImageCacheStats {
        let state = self.shared.lock();
        let ready_bytes = state
            .ready
            .values()
            .filter_map(|r| r.as_ref().ok())
            .map(|image| image.rgba8().len() as u64)
            .sum();
        let reserved_bytes = state.in_flight.map_or(0, |index| {
            let size = self.sources[index].size();
            u64::from(size.x) * u64::from(size.y) * 4
        });
        ImageCacheStats {
            ready_images: state.ready.len(),
            in_flight_images: usize::from(state.in_flight.is_some()),
            ready_bytes,
            reserved_bytes,
            peak_slots: state.peak_slots,
            decoded_images: state.decoded,
            decode_ms: state.decode_ms,
        }
    }
}
fn worker_loop(shared: &Shared, sources: &[ImageSource], capacity: usize) {
    loop {
        let mut state = shared.lock();
        let index = loop {
            if state.stop {
                return;
            }
            if state.ready.len() < capacity {
                if let Some(index) = state
                    .wanted
                    .iter()
                    .find(|index| !state.ready.contains_key(index))
                    .copied()
                {
                    break index;
                }
            }
            state = shared.wait(state);
        };
        state.in_flight = Some(index);
        state.peak_slots = state.peak_slots.max(state.ready.len() + 1);
        drop(state);
        let start = Instant::now();
        let result = sources[index]
            .load()
            .map_err(|e| format!("training view {index}: {e:#}"));
        let mut state = shared.lock();
        state.in_flight = None;
        state.decoded += 1;
        state.decode_ms += start.elapsed().as_secs_f64() * 1000.0;
        if state.stop {
            return;
        }
        if state.wanted.contains(&index) {
            state.ready.insert(index, result);
        }
        // A result for a superseded editor selection is dropped here.
        shared.changed.notify_all();
    }
}
impl Drop for ImageCache {
    fn drop(&mut self) {
        {
            let mut state = self.shared.lock();
            state.stop = true;
            self.shared.changed.notify_all();
        }
        // Finish at most the current decode; no worker or image outlives this cache.
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgba, RgbaImage};
    use tempfile::tempdir;

    fn files(count: usize) -> Result<(tempfile::TempDir, Vec<ImageSource>)> {
        let directory = tempdir()?;
        let mut sources = Vec::new();
        for index in 0..count {
            let path = directory.path().join(format!("{index}.png"));
            RgbaImage::from_pixel(8, 4, Rgba([index as u8, 12, 34, 255])).save(&path)?;
            sources.push(ImageSource::file(path)?);
        }
        Ok((directory, sources))
    }

    #[test]
    fn wraps_dataset_with_capacity_one_and_preserves_pixels() -> Result<()> {
        let (_directory, sources) = files(7)?;
        let cache = ImageCache::new(sources, 1)?;
        for step in 0..28 {
            let index = step % 7;
            cache.request((0..7).map(|offset| (index + offset) % 7))?;
            let image = cache.get(index)?;
            assert_eq!(&image.rgba8()[0..4], &[index as u8, 12, 34, 255]);
            drop(image);
            let stats = cache.stats();
            assert!(stats.ready_images + stats.in_flight_images <= 1);
            assert!(stats.ready_bytes + stats.reserved_bytes <= 8 * 4 * 4);
            assert_eq!(stats.peak_slots, 1);
        }
        Ok(())
    }

    #[test]
    fn prefetch_window_is_bounded_and_reuses_ready_images() -> Result<()> {
        let (_directory, sources) = files(9)?;
        let cache = ImageCache::new(sources, 3)?;
        cache.request(0..9)?;
        for index in 0..3 {
            drop(cache.get(index)?);
        }
        assert_eq!(cache.stats().decoded_images, 3);
        cache.request([2, 0, 1])?;
        drop(cache.get(2)?);
        assert_eq!(cache.stats().decoded_images, 3);
        assert!(cache.try_get(3)?.is_none());
        // Supersede requests, as when dragging the editor's camera selector.
        for index in 0..100 {
            cache.request([index % 9])?;
        }
        cache.request([8])?;
        assert_eq!(cache.get(8)?.rgba8()[0], 8);
        assert!(cache.stats().peak_slots <= 3);
        Ok(())
    }

    #[test]
    fn deleted_and_changed_files_report_index_and_path() -> Result<()> {
        let (directory, sources) = files(2)?;
        std::fs::remove_file(directory.path().join("0.png"))?;
        RgbaImage::new(2, 2).save(directory.path().join("1.png"))?;
        let cache = ImageCache::new(sources, 2)?;
        cache.request([0, 1])?;
        let error = cache.get(0).unwrap_err().to_string();
        assert!(error.contains("training view 0") && error.contains("0.png"));
        let error = cache.get(1).unwrap_err().to_string();
        assert!(error.contains("dimensions changed") && error.contains("1.png"));
        Ok(())
    }

    #[test]
    fn rejects_invalid_capacities_and_indices() -> Result<()> {
        let (_directory, sources) = files(1)?;
        assert!(ImageCache::new(sources.clone(), 0).is_err());
        let cache = ImageCache::new(sources, 1)?;
        assert!(cache.request([1]).is_err());
        assert!(cache.get(0).is_err());
        Ok(())
    }

    #[test]
    fn dropping_idle_or_active_cache_joins_worker() -> Result<()> {
        let (_directory, sources) = files(3)?;
        drop(ImageCache::new(sources.clone(), 2)?);
        let cache = ImageCache::new(sources, 2)?;
        cache.request([0, 1])?;
        drop(cache);
        Ok(())
    }
}
