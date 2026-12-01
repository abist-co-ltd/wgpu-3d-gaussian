use super::*;

const CURRENT: &str =
    include_str!("../../renderer/shaders/color_backward_from_pixel_gradients.wgsl");
const REFERENCE: &str = include_str!("reference_shaders/backward_three_pass.wgsl");

#[test]
fn backward_fusion_shaders_validate() {
    for source in [CURRENT, REFERENCE] {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn backward_fusion_matches_three_pass_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        // Partial edge tiles and multiple batches for both 128- and 256-entry loaders.
        let size = UVec2::new(17, 19);
        let n = 515usize;
        let mut scene = identity_scene(size);
        scene.gaussian_count = n as u32;
        let renderer = TileRenderer::new_3d(
            &gpu,
            &vec![centered_gaussian(); n],
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            TileRenderer::practical_capacity(n as u32)?,
        )?;
        let r = &renderer.resources;
        r.scene.write(&[scene])?;
        r.pair_values_a.write(&(0..n as u32).collect::<Vec<_>>())?;
        r.total_pairs.write(&[TotalPairs {
            raw_total_pairs: n as u32,
            sort_pair_count: n as u32,
            visible_count: n as u32,
            overflow: 0,
        }])?;
        let pixels: Vec<[f32; 4]> = (0..size.x * size.y)
            .map(|i| {
                [
                    ((i % 11) as f32 - 5.0) * 0.001,
                    ((i % 7) as f32 - 3.0) * 0.002,
                    ((i % 3) as f32 - 1.0) * 0.003,
                    0.0,
                ]
            })
            .collect();
        r.pixel_gradients.write(&pixels)?;
        let readback = gpu
            .buffer("backward fusion comparison")
            .readback(r.gaussian_gradients.size())?;
        let mut pipelines = Vec::new();
        for source in [REFERENCE, CURRENT] {
            let shader = gpu
                .device()
                .create_shader_module(wgpu::ShaderModuleDescriptor {
                    label: Some("backward fusion reference"),
                    source: wgpu::ShaderSource::Wgsl(source.into()),
                });
            let pipeline = gpu
                .device()
                .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                    label: Some("backward fusion comparison"),
                    layout: None,
                    module: &shader,
                    entry_point: Some("main"),
                    compilation_options: Default::default(),
                    cache: None,
                });
            let buffers = [
                &r.scene,
                &r.preprocess_outputs,
                &r.tile_ranges,
                &r.pair_values_a,
                &r.pixel_gradients,
                &r.total_pairs,
                &r.gaussian_gradients,
            ];
            let entries: Vec<_> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.raw().as_entire_binding(),
                })
                .collect();
            let bind = gpu.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("backward fusion comparison"),
                layout: &pipeline.get_bind_group_layout(0),
                entries: &entries,
            });
            pipelines.push((pipeline, bind));
        }
        // Low alpha traverses batch boundaries; high alpha exercises clamping and early termination.
        // Cover absolute offsets, partial final batches, and empty tiles.
        for (start, end) in [(0, n as u32), (7, n as u32 - 1), (n as u32, n as u32)] {
            r.tile_ranges
                .write(&vec![crate::renderer::types::TileRange { start, end }; 4])?;
            for opacity in [0.0, 0.002, 0.01, 0.15, 1.0] {
                let attributes: Vec<PreprocessOutput> = (0..n)
                    .map(|i| PreprocessOutput {
                        conic_opacity: [
                            0.004,
                            0.0001,
                            0.003,
                            if i % 13 == 0 { 0.0 } else { opacity },
                        ],
                        color_radius: [if i % 3 == 0 { 0.0 } else { 0.3 }, 0.5, 0.7, 100.0],
                        tile_rect: [0, 0, 2, 2],
                        uv_depth: [8.5 + (i % 3) as f32, 9.5, 2.0],
                        gaussian_id: i as u32,
                    })
                    .collect();
                r.preprocess_outputs.write(&attributes)?;
                let mut results = Vec::new();
                for (pipeline, bind) in &pipelines {
                    let mut encoder = gpu.create_command_encoder("backward fusion comparison");
                    encoder.clear_buffer(r.gaussian_gradients.raw(), 0, None);
                    {
                        let mut pass =
                            encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                        pass.set_pipeline(pipeline);
                        pass.set_bind_group(0, bind, &[]);
                        pass.dispatch_workgroups(2, 2, 1);
                    }
                    encoder.copy_buffer_to_buffer(
                        r.gaussian_gradients.raw(),
                        0,
                        readback.raw(),
                        0,
                        readback.size(),
                    );
                    gpu.queue().submit(Some(encoder.finish()));
                    results.push(readback.read::<f32>(&gpu).await?);
                }
                for (i, (&expected, &actual)) in results[0].iter().zip(&results[1]).enumerate() {
                    assert!(expected.is_finite() && actual.is_finite());
                    assert!(
                        (expected - actual).abs() <= 2e-6 + 2e-5 * expected.abs(),
                        "range={start}..{end} opacity={opacity} word={i} expected={expected} actual={actual}"
                    );
                }
                if opacity == 0.01 && start == 0 {
                    assert!(
                        results[0][256 * 12..259 * 12]
                            .iter()
                            .any(|v| v.abs() > 1e-8),
                        "fixture must exercise the second batch"
                    );
                }
            }
        }
        Ok(())
    })
}
