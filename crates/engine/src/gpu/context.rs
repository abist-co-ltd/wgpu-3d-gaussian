use anyhow::{Context, Result, bail};
use std::sync::Arc;
use winit::window::Window;

use super::{
    BindGroupBuilder, BindGroupLayoutBuilder, BufferBuilder, ComputePipelineBuilder,
    GpuBindGroupLayout, GpuContextDescriptor, PipelineLayoutBuilder, RenderPipelineBuilder,
    SamplerBuilder, ShaderBuilder, SurfaceContext, TextureBuilder,
};

/// Owns the wgpu instance, adapter, device, and submission queue used by resource builders.
pub struct GpuContext {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: wgpu::Adapter,
    instance: wgpu::Instance,
}

impl GpuContext {
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        Self::new_with_descriptor(window, GpuContextDescriptor::default()).await
    }

    pub async fn new_with_descriptor(
        window: Arc<Window>,
        descriptor: GpuContextDescriptor,
    ) -> Result<Self> {
        let instance = Self::create_instance();
        let surface = Self::create_surface(&instance, window)?;

        Self::create(instance, Some(&surface), descriptor).await
    }

    pub async fn new_with_surface(window: Arc<Window>) -> Result<(Self, SurfaceContext)> {
        Self::new_with_surface_and_descriptor(window, GpuContextDescriptor::default()).await
    }

    pub async fn new_with_surface_and_descriptor(
        window: Arc<Window>,
        descriptor: GpuContextDescriptor,
    ) -> Result<(Self, SurfaceContext)> {
        let instance = Self::create_instance();
        let surface = Self::create_surface(&instance, window.clone())?;
        let gpu = Self::create(instance, Some(&surface), descriptor).await?;
        let surface = SurfaceContext::from_surface(&gpu, surface, window)?;

        Ok((gpu, surface))
    }

    /// Requests a headless device with default features and limits.
    #[allow(dead_code)]
    pub async fn new_headless() -> Result<Self> {
        Self::new_headless_with_descriptor(GpuContextDescriptor::default()).await
    }

    /// Requests a headless adapter/device with explicit features and limits.
    ///
    /// Fails when the selected adapter cannot satisfy the requested capabilities.
    pub async fn new_headless_with_descriptor(descriptor: GpuContextDescriptor) -> Result<Self> {
        let instance = Self::create_instance();

        Self::create(instance, None, descriptor).await
    }

    async fn create(
        instance: wgpu::Instance,
        surface: Option<&wgpu::Surface<'static>>,
        descriptor: GpuContextDescriptor,
    ) -> Result<Self> {
        let adapter = Self::request_adapter(&instance, surface, &descriptor).await?;
        let info = adapter.get_info();
        log::info!(
            "Selected GPU: {} ({:?}, {:?})",
            info.name,
            info.device_type,
            info.backend,
        );
        let (device, queue) = Self::request_device(&adapter, &descriptor).await?;

        Ok(Self {
            device,
            queue,
            adapter,
            instance,
        })
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn adapter(&self) -> &wgpu::Adapter {
        &self.adapter
    }

    pub fn instance(&self) -> &wgpu::Instance {
        &self.instance
    }

    pub fn features(&self) -> wgpu::Features {
        self.device.features()
    }

    pub fn limits(&self) -> wgpu::Limits {
        self.device.limits()
    }

    pub fn supports(&self, features: wgpu::Features) -> bool {
        self.features().contains(features)
    }

    pub fn buffer(&self, label: impl Into<String>) -> BufferBuilder<'_> {
        BufferBuilder::new(self, label)
    }

    pub fn texture(&self, label: impl Into<String>) -> TextureBuilder<'_> {
        TextureBuilder::new(self, label)
    }

    pub fn sampler(&self, label: impl Into<String>) -> SamplerBuilder<'_> {
        SamplerBuilder::new(self, label)
    }

    pub fn shader(&self, label: impl Into<String>) -> ShaderBuilder<'_> {
        ShaderBuilder::new(self, label)
    }

    pub fn bind_group_layout(&self, label: impl Into<String>) -> BindGroupLayoutBuilder<'_> {
        BindGroupLayoutBuilder::new(self, label)
    }

    pub fn bind_group<'a>(
        &'a self,
        label: impl Into<String>,
        layout: &'a GpuBindGroupLayout,
    ) -> BindGroupBuilder<'a> {
        BindGroupBuilder::new(self, label, layout)
    }

    pub fn pipeline_layout(&self, label: impl Into<String>) -> PipelineLayoutBuilder<'_> {
        PipelineLayoutBuilder::new(self, label)
    }

    pub fn compute_pipeline(&self, label: impl Into<String>) -> ComputePipelineBuilder<'_> {
        ComputePipelineBuilder::new(self, label)
    }

    pub fn render_pipeline(&self, label: impl Into<String>) -> RenderPipelineBuilder<'_> {
        RenderPipelineBuilder::new(self, label)
    }

    fn create_surface(
        instance: &wgpu::Instance,
        window: Arc<Window>,
    ) -> Result<wgpu::Surface<'static>> {
        instance
            .create_surface(window)
            .with_context(|| "failed to create surface")
    }

    fn create_instance() -> wgpu::Instance {
        #[cfg(target_os = "windows")]
        let backends = wgpu::Backends::DX12.with_env();

        #[cfg(target_os = "macos")]
        let backends = wgpu::Backends::METAL.with_env();

        #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
        let backends = wgpu::Backends::PRIMARY.with_env();

        #[cfg(target_os = "windows")]
        let backend_options = {
            let mut options = wgpu::BackendOptions::default();
            // Prefer DXC so DX12 can expose the required SUBGROUP feature.
            options.dx12.shader_compiler = wgpu::Dx12Compiler::default_dynamic_dxc();
            options.with_env()
        };

        #[cfg(not(target_os = "windows"))]
        let backend_options = wgpu::BackendOptions::from_env_or_default();

        wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            flags: Default::default(),
            memory_budget_thresholds: Default::default(),
            backend_options,
            display: None,
        })
    }

    async fn request_adapter(
        instance: &wgpu::Instance,
        surface: Option<&wgpu::Surface<'static>>,
        descriptor: &GpuContextDescriptor,
    ) -> Result<wgpu::Adapter> {
        if !descriptor.force_fallback_adapter {
            let mut adapters = instance.enumerate_adapters(wgpu::Backends::all()).await;
            adapters.retain(|adapter| {
                adapter.features().contains(descriptor.required_features)
                    && surface.is_none_or(|surface| adapter.is_surface_supported(surface))
            });

            // Prefer capable discrete GPUs over integrated and software adapters.
            adapters.sort_by_key(|adapter| match adapter.get_info().device_type {
                wgpu::DeviceType::DiscreteGpu => 0,
                wgpu::DeviceType::IntegratedGpu => 1,
                wgpu::DeviceType::VirtualGpu => 2,
                wgpu::DeviceType::Other => 3,
                wgpu::DeviceType::Cpu => 4,
            });

            if let Some(adapter) = adapters.into_iter().next() {
                return Ok(adapter);
            }
        }

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: descriptor.power_preference,
                compatible_surface: surface,
                force_fallback_adapter: descriptor.force_fallback_adapter,
                apply_limit_buckets: false,
            })
            .await
            .with_context(|| {
                if surface.is_some() {
                    "failed to find a GPU adapter compatible with the surface"
                } else {
                    "failed to find a GPU adapter"
                }
            })?;

        let missing_features = descriptor.required_features & !adapter.features();
        anyhow::ensure!(
            missing_features.is_empty(),
            "GPU {} does not support required features: {missing_features:?}",
            adapter.get_info().name,
        );

        Ok(adapter)
    }

    async fn request_device(
        adapter: &wgpu::Adapter,
        descriptor: &GpuContextDescriptor,
    ) -> Result<(wgpu::Device, wgpu::Queue)> {
        let adapter_features = adapter.features();

        if !adapter_features.contains(descriptor.required_features) {
            let missing_features = descriptor.required_features & !adapter_features;

            bail!("GPU adapter does not support required features: {missing_features:?}");
        }

        let required_features = descriptor.required_features;
        let adapter_limits = adapter.limits();
        let required_limits = descriptor
            .required_limits
            .clone()
            .unwrap_or_else(|| Self::default_required_limits(&adapter_limits));

        log::info!("adapter features: {adapter_features:?}");
        log::info!("required features: {required_features:?}");
        log::info!(
            "adapter max_storage_buffer_binding_size={} MB, max_buffer_size={} MB",
            adapter_limits.max_storage_buffer_binding_size / 1024 / 1024,
            adapter_limits.max_buffer_size / 1024 / 1024,
        );
        log::info!(
            "required max_storage_buffer_binding_size={} MB, max_buffer_size={} MB",
            required_limits.max_storage_buffer_binding_size / 1024 / 1024,
            required_limits.max_buffer_size / 1024 / 1024,
        );

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: None,
                required_features,
                experimental_features: wgpu::ExperimentalFeatures::disabled(),
                required_limits,
                memory_hints: Default::default(),
                trace: wgpu::Trace::Off,
            })
            .await?;

        Ok((device, queue))
    }

    fn default_required_limits(adapter_limits: &wgpu::Limits) -> wgpu::Limits {
        wgpu::Limits {
            max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
            max_buffer_size: adapter_limits.max_buffer_size,
            ..wgpu::Limits::default()
        }
    }

    pub fn create_buffer(
        &self,
        label: &str,
        size: wgpu::BufferAddress,
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage,
            mapped_at_creation: false,
        })
    }

    pub fn create_buffer_init<T: bytemuck::Pod>(
        &self,
        label: &str,
        data: &[T],
        usage: wgpu::BufferUsages,
    ) -> wgpu::Buffer {
        use wgpu::util::DeviceExt;

        self.device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(label),
                contents: bytemuck::cast_slice(data),
                usage,
            })
    }

    pub fn write_buffer<T: bytemuck::Pod>(
        &self,
        buffer: &wgpu::Buffer,
        offset: wgpu::BufferAddress,
        data: &[T],
    ) {
        self.queue
            .write_buffer(buffer, offset, bytemuck::cast_slice(data));
    }

    pub fn write_value<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer, value: &T) {
        self.queue
            .write_buffer(buffer, 0, bytemuck::bytes_of(value));
    }

    pub fn create_bind_group_layout(
        &self,
        label: &str,
        entries: &[wgpu::BindGroupLayoutEntry],
    ) -> wgpu::BindGroupLayout {
        self.device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries,
            })
    }

    pub fn create_bind_group(
        &self,
        label: &str,
        layout: &wgpu::BindGroupLayout,
        entries: &[wgpu::BindGroupEntry<'_>],
    ) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout,
            entries,
        })
    }

    pub fn create_pipeline_layout(
        &self,
        label: &str,
        bind_group_layouts: &[Option<&wgpu::BindGroupLayout>],
    ) -> wgpu::PipelineLayout {
        self.device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts,
                immediate_size: 0,
            })
    }

    pub fn create_compute_pipeline(
        &self,
        descriptor: &wgpu::ComputePipelineDescriptor,
    ) -> wgpu::ComputePipeline {
        self.device.create_compute_pipeline(descriptor)
    }

    pub fn create_render_pipeline(
        &self,
        descriptor: &wgpu::RenderPipelineDescriptor,
    ) -> wgpu::RenderPipeline {
        self.device.create_render_pipeline(descriptor)
    }

    pub fn create_shader_module(
        &self,
        descriptor: wgpu::ShaderModuleDescriptor,
    ) -> wgpu::ShaderModule {
        self.device.create_shader_module(descriptor)
    }

    pub fn create_texture(&self, descriptor: &wgpu::TextureDescriptor<'_>) -> wgpu::Texture {
        self.device.create_texture(descriptor)
    }

    pub fn create_sampler(&self, descriptor: &wgpu::SamplerDescriptor<'_>) -> wgpu::Sampler {
        self.device.create_sampler(descriptor)
    }

    /// Creates an encoder; callers control pass order and submit its finished command buffer.
    pub fn create_command_encoder(&self, label: &str) -> wgpu::CommandEncoder {
        self.device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) })
    }

    pub fn submit(&self, command_buffer: wgpu::CommandBuffer) -> wgpu::SubmissionIndex {
        self.queue.submit([command_buffer])
    }

    pub fn on_submitted_work_done<F>(&self, callback: F)
    where
        F: FnOnce() + Send + 'static,
    {
        self.queue.on_submitted_work_done(callback);
    }

    pub fn submit_with_callback<F>(
        &self,
        command_buffer: wgpu::CommandBuffer,
        callback: F,
    ) -> wgpu::SubmissionIndex
    where
        F: FnOnce() + Send + 'static,
    {
        let submission_index = self.submit(command_buffer);
        self.on_submitted_work_done(callback);
        submission_index
    }

    pub fn poll_once(&self) -> Result<()> {
        self.device.poll(wgpu::PollType::Poll)?;
        Ok(())
    }
}
