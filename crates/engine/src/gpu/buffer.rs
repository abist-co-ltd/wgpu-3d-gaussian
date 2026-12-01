use std::{
    future::Future,
    marker::PhantomData,
    pin::Pin,
    sync::{Arc, Mutex},
    task::{Context as TaskContext, Poll, Waker},
};

use anyhow::{Context as _, Result, bail};
use wgpu::util::DeviceExt;

use super::GpuContext;

/// Borrows the underlying wgpu buffer without transferring ownership.
pub trait AsWgpuBuffer {
    fn as_wgpu_buffer(&self) -> &wgpu::Buffer;
}

impl AsWgpuBuffer for wgpu::Buffer {
    fn as_wgpu_buffer(&self) -> &wgpu::Buffer {
        self
    }
}

type BufferMapResult = std::result::Result<(), wgpu::BufferAsyncError>;

#[derive(Default)]
struct BufferMapState {
    result: Option<BufferMapResult>,
    waker: Option<Waker>,
}

struct BufferMapFuture {
    state: Arc<Mutex<BufferMapState>>,
}

impl Future for BufferMapFuture {
    type Output = BufferMapResult;

    fn poll(self: Pin<&mut Self>, context: &mut TaskContext<'_>) -> Poll<Self::Output> {
        let mut state = self.state.lock().expect("buffer map state mutex poisoned");

        if let Some(result) = state.result.take() {
            return Poll::Ready(result);
        }

        state.waker = Some(context.waker().clone());
        Poll::Pending
    }
}

/// Owned wgpu buffer with retained size, usage, label, and write queue.
/// Cloning shares the GPU allocation; it does not copy its contents.
#[derive(Clone)]
pub struct GpuBuffer {
    raw: wgpu::Buffer,
    queue: wgpu::Queue,
    label: String,
    size: wgpu::BufferAddress,
    usage: wgpu::BufferUsages,
}

impl GpuBuffer {
    pub(crate) fn new(
        raw: wgpu::Buffer,
        queue: wgpu::Queue,
        label: String,
        size: wgpu::BufferAddress,
        usage: wgpu::BufferUsages,
    ) -> Self {
        Self {
            raw,
            queue,
            label,
            size,
            usage,
        }
    }

    pub fn label(&self) -> &str {
        &self.label
    }

    pub fn size(&self) -> wgpu::BufferAddress {
        self.size
    }

    pub fn usage(&self) -> wgpu::BufferUsages {
        self.usage
    }

    pub fn raw(&self) -> &wgpu::Buffer {
        &self.raw
    }

    pub fn into_raw(self) -> wgpu::Buffer {
        self.raw
    }

    /// Maps a MAP_READ buffer, copies its bytes, and unmaps it.
    ///
    /// On native targets this waits for device completion. Copy commands must already be submitted.
    pub async fn read_bytes(&self, _gpu: &GpuContext) -> Result<Vec<u8>> {
        if !self.usage.contains(wgpu::BufferUsages::MAP_READ) {
            bail!(
                "buffer '{}' is not readable because it does not have MAP_READ usage",
                self.label,
            );
        }

        if self.size == 0 {
            return Ok(Vec::new());
        }

        let state = Arc::new(Mutex::new(BufferMapState::default()));
        let callback_state = Arc::clone(&state);
        let slice = self.raw.slice(..);

        slice.map_async(wgpu::MapMode::Read, move |result| {
            let waker = {
                let mut state = callback_state
                    .lock()
                    .expect("buffer map state mutex poisoned");

                state.result = Some(result);
                state.waker.take()
            };

            if let Some(waker) = waker {
                waker.wake();
            }
        });

        _gpu.device()
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .with_context(|| {
                format!(
                    "failed to poll GPU device while reading buffer '{}'",
                    self.label,
                )
            })?;

        BufferMapFuture { state }
            .await
            .with_context(|| format!("failed to map buffer '{}' for reading", self.label))?;

        let bytes = slice
            .get_mapped_range()
            .map(|mapped| mapped.to_vec())
            .with_context(|| format!("failed to access mapped range of buffer '{}'", self.label,));

        self.raw.unmap();
        bytes
    }

    /// Reads a MAP_READ buffer as POD values, rejecting a byte length incompatible with the element size.
    pub async fn read<T: bytemuck::Pod>(&self, gpu: &GpuContext) -> Result<Vec<T>> {
        let bytes = self.read_bytes(gpu).await?;
        Self::decode_pod_slice(&bytes)
    }

    /// Consumes a MAP_READ buffer and starts asynchronous mapping after its copy has been submitted.
    pub fn begin_read<T: bytemuck::Pod>(self) -> Result<PendingGpuReadback<T>> {
        if !self.usage.contains(wgpu::BufferUsages::MAP_READ) {
            bail!(
                "buffer '{}' is not readable because it does not have MAP_READ usage",
                self.label,
            );
        }

        let state = Arc::new(Mutex::new(BufferMapState::default()));

        let callback_state = Arc::clone(&state);

        self.raw
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let waker = {
                    let mut state = callback_state
                        .lock()
                        .expect("buffer map state mutex poisoned");

                    state.result = Some(result);
                    state.waker.take()
                };

                if let Some(waker) = waker {
                    waker.wake();
                }
            });

        Ok(PendingGpuReadback {
            buffer: self,
            state,
            completed: false,
            _marker: PhantomData,
        })
    }

    fn decode_pod_slice<T: bytemuck::Pod>(bytes: &[u8]) -> Result<Vec<T>> {
        let element_size = std::mem::size_of::<T>();

        if element_size == 0 {
            bail!("zero-sized readback element types are not supported");
        }

        if !bytes.len().is_multiple_of(element_size) {
            bail!(
                "readback byte length {} is not a multiple of element size {}",
                bytes.len(),
                element_size,
            );
        }

        Ok(bytes
            .chunks_exact(element_size)
            .map(bytemuck::pod_read_unaligned::<T>)
            .collect())
    }

    /// Queues POD data at offset zero; requires COPY_DST usage and sufficient capacity.
    pub fn write<T: bytemuck::Pod>(&self, data: &[T]) -> Result<()> {
        self.write_at(0, data)
    }

    /// Queues one POD value at offset zero after validating usage and capacity.
    pub fn write_value<T: bytemuck::Pod>(&self, value: &T) -> Result<()> {
        self.write_bytes_at(0, bytemuck::bytes_of(value))
    }

    /// Queues POD data at a byte offset; requires COPY_DST usage and an in-bounds range.
    pub fn write_at<T: bytemuck::Pod>(
        &self,
        offset: wgpu::BufferAddress,
        data: &[T],
    ) -> Result<()> {
        self.write_bytes_at(offset, bytemuck::cast_slice(data))
    }

    /// Queues bytes at offset zero after validating COPY_DST usage and capacity.
    pub fn write_bytes(&self, data: &[u8]) -> Result<()> {
        self.write_bytes_at(0, data)
    }

    /// Queues bytes after validating COPY_DST usage, range overflow, and capacity.
    ///
    /// The caller must also satisfy wgpu's copy-alignment requirements.
    pub fn write_bytes_at(&self, offset: wgpu::BufferAddress, data: &[u8]) -> Result<()> {
        Self::validate_write(self.usage, self.size, offset, data.len())?;

        if data.is_empty() {
            return Ok(());
        }

        self.queue.write_buffer(&self.raw, offset, data);

        Ok(())
    }

    fn validate_write(
        usage: wgpu::BufferUsages,
        buffer_size: wgpu::BufferAddress,
        offset: wgpu::BufferAddress,
        byte_len: usize,
    ) -> Result<()> {
        if !usage.contains(wgpu::BufferUsages::COPY_DST) {
            bail!("buffer is not writable because it does not have COPY_DST usage");
        }

        let byte_len = wgpu::BufferAddress::try_from(byte_len)
            .map_err(|_| anyhow::anyhow!("buffer write size does not fit in BufferAddress"))?;

        let end = offset
            .checked_add(byte_len)
            .ok_or_else(|| anyhow::anyhow!("buffer write range overflow"))?;

        if end > buffer_size {
            bail!(
                "buffer write is out of bounds: offset {offset} + size {byte_len} exceeds buffer size {buffer_size}"
            );
        }

        Ok(())
    }
}

impl AsWgpuBuffer for GpuBuffer {
    fn as_wgpu_buffer(&self) -> &wgpu::Buffer {
        self.raw()
    }
}

/// Configures buffer allocation and validates typed byte sizes and required usage flags.
pub struct BufferBuilder<'a> {
    gpu: &'a GpuContext,
    label: String,
    usage: wgpu::BufferUsages,
}

impl<'a> BufferBuilder<'a> {
    pub(crate) fn new(gpu: &'a GpuContext, label: impl Into<String>) -> Self {
        Self {
            gpu,
            label: label.into(),
            usage: wgpu::BufferUsages::empty(),
        }
    }

    pub fn usage(mut self, usage: wgpu::BufferUsages) -> Self {
        self.usage = usage;
        self
    }

    pub fn add_usage(mut self, usage: wgpu::BufferUsages) -> Self {
        self.usage |= usage;
        self
    }

    pub fn uniform<T: bytemuck::Pod>(self, value: &T) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)
            .initialized_value(value)
    }

    pub fn storage_read<T: bytemuck::Pod>(self, data: &[T]) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)
            .initialized(data)
    }

    pub fn storage_read_write<T: bytemuck::Pod>(self, data: &[T]) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)
            .initialized(data)
    }

    pub fn storage_read_write_empty<T: bytemuck::Pod>(self, count: usize) -> Result<GpuBuffer> {
        let size = Self::typed_byte_size::<T>(count)?;

        self.with_required_usage(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST)
            .empty(size)
    }

    pub fn vertex<T: bytemuck::Pod>(self, vertices: &[T]) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST)
            .initialized(vertices)
    }

    pub fn index<T: bytemuck::Pod>(self, indices: &[T]) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::INDEX | wgpu::BufferUsages::COPY_DST)
            .initialized(indices)
    }

    pub fn indirect<T: bytemuck::Pod>(self, arguments: &T) -> Result<GpuBuffer> {
        self.with_required_usage(wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST)
            .initialized_value(arguments)
    }

    pub fn readback(mut self, size: wgpu::BufferAddress) -> Result<GpuBuffer> {
        let allowed = wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST;
        let incompatible = self.usage & !allowed;

        if !incompatible.is_empty() {
            bail!(
                "readback buffer '{}' has incompatible usages: {incompatible:?}",
                self.label,
            );
        }

        self.usage |= allowed;
        self.empty(size)
    }

    pub fn readback_for<T: bytemuck::Pod>(self, count: usize) -> Result<GpuBuffer> {
        let size = Self::typed_byte_size::<T>(count)?;
        self.readback(size)
    }

    pub fn empty(self, size: wgpu::BufferAddress) -> Result<GpuBuffer> {
        self.validate(size)?;

        let raw = self.gpu.device().create_buffer(&wgpu::BufferDescriptor {
            label: Some(&self.label),
            size,
            usage: self.usage,
            mapped_at_creation: false,
        });

        Ok(GpuBuffer::new(
            raw,
            self.gpu.queue().clone(),
            self.label,
            size,
            self.usage,
        ))
    }

    pub fn initialized<T: bytemuck::Pod>(self, data: &[T]) -> Result<GpuBuffer> {
        self.initialized_bytes(bytemuck::cast_slice(data))
    }

    pub fn initialized_value<T: bytemuck::Pod>(self, value: &T) -> Result<GpuBuffer> {
        self.initialized_bytes(bytemuck::bytes_of(value))
    }

    pub fn initialized_bytes(self, data: &[u8]) -> Result<GpuBuffer> {
        let size = wgpu::BufferAddress::try_from(data.len())
            .map_err(|_| anyhow::anyhow!("buffer data size does not fit in BufferAddress"))?;

        self.validate(size)?;

        let raw = self
            .gpu
            .device()
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(&self.label),
                contents: data,
                usage: self.usage,
            });

        Ok(GpuBuffer::new(
            raw,
            self.gpu.queue().clone(),
            self.label,
            size,
            self.usage,
        ))
    }

    fn with_required_usage(mut self, usage: wgpu::BufferUsages) -> Self {
        self.usage |= usage;
        self
    }

    fn typed_byte_size<T>(count: usize) -> Result<wgpu::BufferAddress> {
        let element_size = std::mem::size_of::<T>();

        if element_size == 0 {
            bail!("zero-sized buffer element types are not supported");
        }

        let byte_size = element_size
            .checked_mul(count)
            .ok_or_else(|| anyhow::anyhow!("typed buffer size overflow"))?;

        wgpu::BufferAddress::try_from(byte_size)
            .map_err(|_| anyhow::anyhow!("typed buffer size does not fit in BufferAddress"))
    }

    fn validate(&self, size: wgpu::BufferAddress) -> Result<()> {
        if self.usage.is_empty() {
            bail!("buffer '{}' must have at least one usage", self.label);
        }

        if size > self.gpu.limits().max_buffer_size {
            bail!(
                "buffer '{}' size {} exceeds device max_buffer_size {}",
                self.label,
                size,
                self.gpu.limits().max_buffer_size,
            );
        }

        Ok(())
    }
}

/// Owns a mapped-read request that can be progressed without blocking a frame.
pub struct PendingGpuReadback<T> {
    buffer: GpuBuffer,
    state: Arc<Mutex<BufferMapState>>,
    completed: bool,
    _marker: PhantomData<T>,
}

impl<T: bytemuck::Pod> PendingGpuReadback<T> {
    pub fn try_read(&mut self) -> Result<Option<Vec<T>>> {
        if self.completed {
            return Ok(None);
        }

        let map_result = {
            self.state
                .lock()
                .expect("buffer map state mutex poisoned")
                .result
                .take()
        };

        let Some(map_result) = map_result else {
            return Ok(None);
        };

        map_result.with_context(|| {
            format!("failed to map buffer '{}' for reading", self.buffer.label,)
        })?;

        let bytes = self
            .buffer
            .raw
            .slice(..)
            .get_mapped_range()
            .map(|mapped| mapped.to_vec())
            .with_context(|| {
                format!(
                    "failed to access mapped range of buffer '{}'",
                    self.buffer.label,
                )
            })?;

        self.buffer.raw.unmap();

        self.completed = true;

        Ok(Some(GpuBuffer::decode_pod_slice::<T>(&bytes)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_typed_buffer_size() {
        assert_eq!(BufferBuilder::typed_byte_size::<u32>(16).unwrap(), 64);
    }

    #[test]
    fn rejects_typed_buffer_size_overflow() {
        assert!(BufferBuilder::typed_byte_size::<u64>(usize::MAX).is_err());
    }

    #[test]
    fn rejects_zero_sized_buffer_elements() {
        assert!(BufferBuilder::typed_byte_size::<()>(1).is_err());
    }

    #[test]
    fn accepts_in_bounds_write() {
        assert!(GpuBuffer::validate_write(wgpu::BufferUsages::COPY_DST, 64, 16, 32,).is_ok());
    }

    #[test]
    fn accepts_empty_write_at_end_of_buffer() {
        assert!(GpuBuffer::validate_write(wgpu::BufferUsages::COPY_DST, 64, 64, 0,).is_ok());
    }

    #[test]
    fn rejects_write_without_copy_dst_usage() {
        assert!(GpuBuffer::validate_write(wgpu::BufferUsages::STORAGE, 64, 0, 16,).is_err());
    }

    #[test]
    fn rejects_out_of_bounds_write() {
        assert!(GpuBuffer::validate_write(wgpu::BufferUsages::COPY_DST, 64, 48, 32,).is_err());
    }

    #[test]
    fn rejects_write_range_overflow() {
        assert!(
            GpuBuffer::validate_write(wgpu::BufferUsages::COPY_DST, u64::MAX, u64::MAX, 1,)
                .is_err()
        );
    }

    #[test]
    fn decodes_unaligned_pod_values() {
        let bytes = [1_u8, 0, 0, 0, 2_u8, 0, 0, 0, 3_u8, 0, 0, 0];

        let values = GpuBuffer::decode_pod_slice::<u32>(&bytes).unwrap();
        assert_eq!(values, vec![1, 2, 3]);
    }

    #[test]
    fn rejects_readback_bytes_with_partial_element() {
        assert!(GpuBuffer::decode_pod_slice::<u32>(&[0_u8; 6]).is_err());
    }

    #[test]
    fn rejects_zero_sized_readback_element() {
        assert!(GpuBuffer::decode_pod_slice::<()>(&[]).is_err());
    }

    #[test]
    #[ignore = "requires an available native GPU adapter"]
    fn pending_readback_returns_completed_value() -> Result<()> {
        pollster::block_on(async {
            let gpu = GpuContext::new_headless().await?;

            let source = gpu
                .buffer("pending readback source")
                .add_usage(wgpu::BufferUsages::COPY_SRC)
                .storage_read(&[42_u32])?;

            let readback = gpu.buffer("pending readback").readback_for::<u32>(1)?;

            let mut encoder =
                gpu.device()
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("pending readback copy"),
                    });

            encoder.copy_buffer_to_buffer(
                source.raw(),
                0,
                readback.raw(),
                0,
                std::mem::size_of::<u32>() as u64,
            );

            gpu.queue().submit([encoder.finish()]);

            let mut pending = readback.begin_read::<u32>()?;

            // Only the test waits for completion; production advances readback with nonblocking poll_once calls.
            gpu.device().poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })?;

            let values = pending.try_read()?.expect("readback should be complete");

            assert_eq!(values, vec![42]);

            Ok(())
        })
    }
}
