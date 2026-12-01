use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn forward_clears_repeated_frames() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        let size = UVec2::new(32, 24);
        for gaussian_count in [1, 257] {
            let gaussians: Vec<_> = (0..gaussian_count)
                .map(|index| {
                    let mut gaussian = localized_gaussian();
                    gaussian.position = [
                        (index % 17) as f32 * 0.1 - 0.8,
                        (index / 17) as f32 * 0.1 - 0.7,
                        -1.0 - index as f32 * 0.003,
                    ];
                    gaussian.sh[0] = (index % 3) as f32 * 0.3;
                    gaussian.sh[1] = (index % 5) as f32 * 0.2;
                    gaussian.sh[2] = (index % 7) as f32 * 0.1;
                    gaussian
                })
                .collect();
            let renderer = TileRenderer::new_3d(
                &gpu,
                &gaussians,
                translated_camera_scene(size, 0.0),
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRenderer::practical_capacity(gaussian_count)?,
            )?;
            let first = renderer
                .render_to_rgba8(&gpu, translated_camera_scene(size, 0.0))
                .await?;
            assert!(
                first
                    .chunks_exact(4)
                    .any(|pixel| pixel[..3].iter().any(|channel| *channel > 0))
            );
            let shifted = renderer
                .render_to_rgba8(&gpu, translated_camera_scene(size, 0.2))
                .await?;
            assert_ne!(shifted, first);
            let culled = renderer
                .render_to_rgba8(&gpu, translated_camera_scene(size, 100.0))
                .await?;
            assert!(culled.chunks_exact(4).all(|pixel| pixel[..3] == [0; 3]));
            let restored = renderer
                .render_to_rgba8(&gpu, translated_camera_scene(size, 0.0))
                .await?;
            assert_eq!(restored, first);
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn training_forward_matches_single_gaussian_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let capacity = TileRenderer::practical_capacity(1)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let pixel_count = (size.x * size.y) as usize;

        let readback = gpu
            .buffer("training forward readback")
            .readback_for::<[f32; 4]>(pixel_count)?;

        let mut encoder = gpu.create_command_encoder("training forward test");
        crate::renderer::execution::differentiable_forward(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.renderer.kernels,
            1,
        );
        encoder.copy_buffer_to_buffer(
            renderer.renderer.resources.training_rendered_pixels.raw(),
            0,
            readback.raw(),
            0,
            (pixel_count * std::mem::size_of::<[f32; 4]>()) as u64,
        );
        gpu.queue().submit(Some(encoder.finish()));

        let actual = readback.read::<[f32; 4]>(&gpu).await?;

        assert_eq!(actual.len(), pixel_count,);

        /*
         * CPU reference。
         */
        let uv = identity_projected_uv(size, gaussian.position);

        let covariance = cov2d_from_identity_scene(&scene, &gaussian, gaussian.position);

        let [cov_a, cov_b, cov_c] = covariance;

        let determinant = cov_a * cov_c - cov_b * cov_b;

        assert!(determinant > 0.0);

        let conic = [
            cov_c / determinant,
            -cov_b / determinant,
            cov_a / determinant,
        ];

        let color = [
            (0.5 + SH0 * gaussian.sh[0]).clamp(0.0, 1.0),
            (0.5 + SH0 * gaussian.sh[1]).clamp(0.0, 1.0),
            (0.5 + SH0 * gaussian.sh[2]).clamp(0.0, 1.0),
        ];

        let opacity = sigmoid(gaussian.opacity);

        for y in 0..size.y {
            for x in 0..size.x {
                let pixel_index = (y * size.x + x) as usize;

                let curr = [x as f32 + 0.5, y as f32 + 0.5];

                let dx = uv[0] - curr[0];

                let dy = uv[1] - curr[1];

                let power =
                    -0.5 * (conic[0] * dx * dx + 2.0 * conic[1] * dx * dy + conic[2] * dy * dy);

                let alpha = (opacity * power.exp()).min(0.99);

                let expected = if power > 0.0 || alpha < 1.0 / 255.0 {
                    [0.0; 3]
                } else {
                    [color[0] * alpha, color[1] * alpha, color[2] * alpha]
                };

                for channel in 0..3 {
                    let error = (actual[pixel_index][channel] - expected[channel]).abs();

                    assert!(
                        error <= 1e-5,
                        "training forward mismatch: \
                         pixel=({}, {}), \
                         channel={}, \
                         actual={}, \
                         expected={}, \
                         error={}",
                        x,
                        y,
                        channel,
                        actual[pixel_index][channel],
                        expected[channel],
                        error,
                    );
                }
            }
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_training_grows_pair_capacity_after_overflow() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(64, 64);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.scale = [0.0, 0.0, 0.0];

        gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(1, 1)?,
            )?,
        )?;

        let mut trainer = ColorTrainer::new_single_view(
            &gpu,
            scene,
            black_target(size)?,
            ColorTrainingConfig::new(1e-6),
        )?;

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 1,);

        // The pair-count gate measures demand and grows capacity before rasterization,
        // so the overflowing step itself already trains at the grown capacity.
        trainer.step(&gpu, &mut renderer).await?;

        assert!(
            renderer.renderer.resources.capacity.max_pairs > 1,
            "training path did not grow \
             pair capacity after overflow",
        );

        // The training path grows synchronously; it never defers growth to a readback.
        assert!(renderer.renderer.pending_pair_readback.is_none(),);

        // A later step runs at the established capacity without further growth.
        let grown_capacity = renderer.renderer.resources.capacity.max_pairs;

        trainer.step(&gpu, &mut renderer).await?;

        assert_eq!(
            renderer.renderer.resources.capacity.max_pairs,
            grown_capacity,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn completed_pair_readback_grows_renderer_capacity() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(64, 64);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.scale = [0.0; 3];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(1, 1)?,
            )?,
        )?;

        let readback = gpu
            .buffer("pair monitor readback")
            .readback_for::<TotalPairs>(1)?;

        {
            let mut encoder = gpu.create_command_encoder("pair monitor test");

            crate::renderer::execution::forward(
                &mut encoder,
                &renderer.renderer.resources,
                &renderer.renderer.kernels,
                1,
            );

            TileRenderer::record_pair_readback(
                &mut encoder,
                &renderer.renderer.resources,
                &readback,
            )?;

            gpu.queue().submit(Some(encoder.finish()));
        }

        renderer.renderer.pending_pair_readback = Some(readback.begin_read::<TotalPairs>()?);

        // Only the test waits for completion; production polling remains nonblocking.
        gpu.device().poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })?;

        renderer.renderer.process_pending_pair_readback(&gpu)?;

        assert!(
            renderer.renderer.resources.capacity.max_pairs > 1,
            "renderer pair capacity was not grown",
        );

        assert!(renderer.renderer.pending_pair_readback.is_none(),);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn pair_capacity_growth_recovers_from_forward_overflow() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(64, 64);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.position = [0.0, 0.0, -2.0];

        gaussian.scale = [0.0, 0.0, 0.0];

        gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        // Start below the required pair count to exercise capacity growth.
        let capacity = TileRendererCapacity::new(1, 1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let before = run_forward_and_read_total_pairs(&gpu, &renderer).await?;

        assert!(
            before.raw_total_pairs > 1,
            "test Gaussian did not produce enough pairs: \
             total_pairs={before:?}",
        );

        assert_eq!(
            before.sort_pair_count, 1,
            "sort pair count should be clamped to capacity",
        );

        assert_ne!(before.overflow, 0, "expected pair overflow: {before:?}",);

        let grew = renderer
            .renderer
            .grow_pair_capacity(&gpu, before.raw_total_pairs)?;

        assert!(grew);

        assert!(renderer.renderer.resources.capacity.max_pairs >= before.raw_total_pairs);

        let after = run_forward_and_read_total_pairs(&gpu, &renderer).await?;

        assert_eq!(
            after.raw_total_pairs, before.raw_total_pairs,
            "same scene should require the same pair count",
        );

        assert_eq!(
            after.overflow, 0,
            "pair overflow remained after capacity growth: \
             before={before:?}, after={after:?}",
        );

        assert_eq!(
            after.sort_pair_count, after.raw_total_pairs,
            "all generated pairs should fit after growth",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn tile_renderer_does_not_grow_sufficient_pair_capacity() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(1, 8)?,
            )?,
        )?;

        let grew = renderer.renderer.grow_pair_capacity(&gpu, 7)?;

        assert!(!grew);

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 8,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn tile_renderer_grows_pair_capacity() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(1, 4)?,
            )?,
        )?;

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 4,);

        let grew = renderer.renderer.grow_pair_capacity(&gpu, 5)?;

        assert!(grew);

        /*
         * 4 -> 8
         */
        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 8,);

        assert_eq!(
            renderer.renderer.resources.pair_keys_a.size(),
            std::mem::size_of::<PairKey>() as u64 * 8,
        );

        assert_eq!(
            renderer.renderer.resources.pair_values_a.size(),
            std::mem::size_of::<u32>() as u64 * 8,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn pair_capacity_growth_is_noop_when_capacity_is_sufficient() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let capacity = TileRendererCapacity::new(1, 8)?;

        let mut resources =
            TileResources::new(&gpu, &[gaussian], &[[0.0; 4]], scene, size, capacity)?;

        let grew = resources.grow_pair_capacity(&gpu, 7)?;

        assert!(!grew);

        assert_eq!(resources.capacity.max_pairs, 8,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn pair_capacity_growth_recreates_pair_buffers() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let capacity = TileRendererCapacity::new(1, 4)?;

        let mut resources =
            TileResources::new(&gpu, &[gaussian], &[[0.0; 4]], scene, size, capacity)?;

        assert_eq!(resources.capacity.max_pairs, 4,);

        assert_eq!(
            resources.pair_keys_a.size(),
            std::mem::size_of::<PairKey>() as u64 * 4,
        );

        assert_eq!(
            resources.pair_values_a.size(),
            std::mem::size_of::<u32>() as u64 * 4,
        );

        /*
         * current=4
         * required=5
         *
         * → doubled to 8
         */
        let grew = resources.grow_pair_capacity(&gpu, 5)?;

        assert!(grew);

        assert_eq!(resources.capacity.max_pairs, 8,);

        assert_eq!(
            resources.pair_keys_a.size(),
            std::mem::size_of::<PairKey>() as u64 * 8,
        );

        assert_eq!(
            resources.pair_keys_b.size(),
            std::mem::size_of::<PairKey>() as u64 * 8,
        );

        assert_eq!(
            resources.pair_values_a.size(),
            std::mem::size_of::<u32>() as u64 * 8,
        );

        assert_eq!(
            resources.pair_values_b.size(),
            std::mem::size_of::<u32>() as u64 * 8,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn readback_gaussians_merges_trained_sh_dc() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        let mut initial_gaussian = centered_gaussian();

        initial_gaussian.position = [0.0, 0.0, -2.0];

        initial_gaussian.sh[0] = -0.2;

        initial_gaussian.sh[1] = 0.1;

        initial_gaussian.sh[2] = -0.1;

        let mut target_gaussian = initial_gaussian;

        target_gaussian.sh[0] = 0.8;

        target_gaussian.sh[1] = -0.35;

        target_gaussian.sh[2] = 0.45;

        let target = single_gaussian_target_from_gaussian(size, &scene, &target_gaussian)?;

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[initial_gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let config = ColorTrainingConfig::new(0.1);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, target, config)?;

        for _ in 0..16 {
            trainer.step(&gpu, &mut renderer).await?;
        }

        let raw_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        let trained_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let trained_gaussians = renderer.renderer.readback_gaussians(&gpu).await?;

        assert_eq!(trained_gaussians.len(), 1,);

        let trained = trained_gaussians[0];

        assert_eq!(trained.position, raw_gaussian.position,);

        assert_eq!(trained.opacity, raw_gaussian.opacity,);

        assert_eq!(trained.scale, raw_gaussian.scale,);

        assert_eq!(trained.rotation, raw_gaussian.rotation,);

        // Export must merge the independently trained SH DC buffer into the Gaussian payload.
        for (channel, component_value) in trained_sh_dc.iter().enumerate().take(3) {
            assert_eq!(
                trained.sh[channel], *component_value,
                "SH DC channel {channel} mismatch",
            );
        }

        let sh_change = (trained.sh[0] - initial_gaussian.sh[0]).abs()
            + (trained.sh[1] - initial_gaussian.sh[1]).abs()
            + (trained.sh[2] - initial_gaussian.sh[2]).abs();

        assert!(
            sh_change > 1e-6,
            "readback SH DC was not trained: \
             initial={:?}, trained={:?}",
            &initial_gaussian.sh[..3],
            &trained.sh[..3],
        );

        // Higher SH coefficients must remain those of the original Gaussian payload.
        assert_eq!(&trained.sh[3..], &raw_gaussian.sh[3..],);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn preview_reuses_pipelines_and_tracks_replaced_parameters() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        let size = UVec2::new(32, 24);
        let scene = identity_scene(size);
        let mut gaussian = centered_gaussian();
        gaussian.position = [0.0, 0.0, -2.0];
        let make_source = |gaussians: &[Gaussian3d]| {
            TileRenderer::new_3d(
                &gpu,
                gaussians,
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRenderer::practical_capacity(gaussians.len() as u32)?,
            )
        };
        let source = make_source(&[gaussian])?;
        let mut preview = source.create_preview(&gpu, scene, size)?;
        let pipeline = preview.kernels.preprocess.raw().clone();
        let before = preview.render_to_rgba8(&gpu, scene).await?;
        // In-place optimizer writes must be visible through the existing bindings.
        source.resources.sh_dc.write(&[[3.0f32, -2.0, 1.0, 0.0]])?;
        preview.sync_preview(&gpu, &source, scene, size)?;
        assert_eq!(preview.kernels.preprocess.raw(), &pipeline);
        let after = preview.render_to_rgba8(&gpu, scene).await?;
        assert_ne!(before, after);
        assert_eq!(
            after,
            source
                .create_preview(&gpu, scene, size)?
                .render_to_rgba8(&gpu, scene)
                .await?
        );

        // Replace both parameters at the same count, then change count and dimensions.
        gaussian.sh[0] = -3.0;
        for count in [1usize, 2] {
            let replacement = make_source(&vec![gaussian; count])?;
            for new_size in [size, UVec2::new(16, 16)] {
                preview.sync_preview(&gpu, &replacement, scene, new_size)?;
                let fresh = replacement.create_preview(&gpu, scene, new_size)?;
                assert_eq!(
                    preview.render_to_rgba8(&gpu, scene).await?,
                    fresh.render_to_rgba8(&gpu, scene).await?
                );
            }
        }
        Ok(())
    })
}
