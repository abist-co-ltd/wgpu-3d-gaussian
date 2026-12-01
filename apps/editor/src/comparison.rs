//! Display-only difference pass borrowing the trainer's uploaded GT view.
use anyhow::Result;
use engine::gpu::{GpuBuffer, GpuContext, GpuTexture};
use glam::UVec2;

pub struct Comparison {
    output: GpuTexture,
    settings: GpuBuffer,
    pipeline: wgpu::ComputePipeline,
}
impl Comparison {
    pub fn new(gpu: &GpuContext, size: UVec2) -> Result<Self> {
        let shader = gpu
            .device()
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("editor comparison"),
                source: wgpu::ShaderSource::Wgsl(include_str!("comparison.wgsl").into()),
            });
        let pipeline = gpu
            .device()
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("editor comparison"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            });
        Ok(Self {
            output: gpu
                .texture("editor difference output")
                .usage(wgpu::TextureUsages::TEXTURE_BINDING)
                .storage_2d(size, wgpu::TextureFormat::Rgba8Unorm)?,
            settings: gpu.buffer("editor comparison settings").uniform(&[
                size.x,
                size.y,
                1.0f32.to_bits(),
                1u32,
            ])?,
            pipeline,
        })
    }
    pub fn render(
        &self,
        gpu: &GpuContext,
        target: &wgpu::TextureView,
        rendered: Option<&wgpu::TextureView>,
        mode: u8,
        gain: f32,
    ) -> Result<()> {
        let size = self.output.size_2d();
        self.settings.write_value(&[
            size.x,
            size.y,
            gain.clamp(0.1, 20.0).to_bits(),
            u32::from(mode),
        ])?;
        let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("editor comparison inputs"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(rendered.unwrap_or(target)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(target),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(self.output.view()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.settings.raw().as_entire_binding(),
                },
            ],
        });
        let limit = gpu.limits().max_compute_workgroups_per_dimension;
        anyhow::ensure!(
            size.x.div_ceil(8) <= limit && size.y.div_ceil(8) <= limit,
            "comparison dispatch exceeds device limits"
        );
        let mut encoder = gpu.create_command_encoder("editor comparison");
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("editor GT / difference"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &bind, &[]);
            pass.dispatch_workgroups(size.x.div_ceil(8), size.y.div_ceil(8), 1);
        }
        gpu.queue().submit(Some(encoder.finish()));
        Ok(())
    }
    pub fn tracked_memory(&self) -> u64 {
        let output = self.output.size_2d();
        u64::from(output.x) * u64::from(output.y) * 4 + self.settings.size()
    }
    pub fn size(&self) -> UVec2 {
        self.output.size_2d()
    }
    pub fn view(&self) -> &wgpu::TextureView {
        self.output.view()
    }
}
#[cfg(test)]
mod tests {
    #[test]
    fn comparison_shader_validates_without_gpu() {
        let module = naga::front::wgsl::parse_str(include_str!("comparison.wgsl")).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}
