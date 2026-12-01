use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn separable_dssim_backward_matches_cpu_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(4, 3);

        let pixel_count = (size.x * size.y) as usize;

        let scene = identity_scene(size);

        let capacity = TileRenderer::practical_capacity(1)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let rendered_cpu = vec![
            [0.15, 0.25, 0.35],
            [0.22, 0.31, 0.48],
            [0.37, 0.46, 0.51],
            [0.43, 0.58, 0.64],
            [0.52, 0.41, 0.32],
            [0.64, 0.53, 0.47],
            [0.71, 0.62, 0.56],
            [0.82, 0.74, 0.68],
            [0.24, 0.45, 0.63],
            [0.34, 0.56, 0.72],
            [0.45, 0.67, 0.81],
            [0.57, 0.78, 0.88],
        ];

        let target_u8 = [
            [26_u8, 51, 77],
            [51, 77, 102],
            [77, 102, 128],
            [102, 128, 153],
            [128, 102, 77],
            [153, 128, 102],
            [179, 153, 128],
            [204, 179, 153],
            [51, 102, 153],
            [77, 128, 179],
            [102, 153, 204],
            [128, 179, 230],
        ];

        let target_cpu = target_u8
            .iter()
            .map(|pixel| {
                [
                    pixel[0] as f32 / 255.0,
                    pixel[1] as f32 / 255.0,
                    pixel[2] as f32 / 255.0,
                ]
            })
            .collect::<Vec<_>>();

        // With lambda = 1, compare only the gradient of 1 - SSIM.
        let (_expected_loss, expected_gradients) =
            crate::training::loss::l1_dssim_loss_and_gradient(
                &rendered_cpu,
                &target_cpu,
                size,
                1.0,
            )?;

        let rendered_gpu = rendered_cpu
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2], 0.0])
            .collect::<Vec<_>>();

        renderer
            .renderer
            .resources
            .training_rendered_pixels
            .write(&rendered_gpu)?;

        renderer
            .resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new([size.x, size.y], 1.0))?;

        // DSSIM backward adds to existing gradients; clear them to isolate its contribution.
        renderer
            .renderer
            .resources
            .pixel_gradients
            .write(&vec![GpuPixelGradient::default(); pixel_count])?;

        let mut rgba = Vec::with_capacity(pixel_count * 4);

        for pixel in target_u8 {
            rgba.push(pixel[0]);
            rgba.push(pixel[1]);
            rgba.push(pixel[2]);
            rgba.push(255);
        }

        let target_image = TrainingImage::new(size, rgba)?;

        let target = GpuColorTarget::new(&gpu, &target_image)?;

        let horizontal_moments_bind_group = renderer.kernels.ssim_horizontal_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let coefficients_bind_group = renderer
            .kernels
            .ssim_backward_coefficients_bind_group(&gpu, &renderer.resources)?;

        let horizontal_backward_bind_group = renderer
            .kernels
            .ssim_backward_blur_horizontal_bind_group(&gpu, &renderer.resources)?;

        let final_backward_bind_group = renderer.kernels.dssim_backward_separable_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let readback = gpu
            .buffer("separable DSSIM gradient readback")
            .readback_for::<GpuPixelGradient>(pixel_count)?;

        let mut encoder = gpu.create_command_encoder("separable DSSIM backward reference test");

        let pixel_gradients = renderer.renderer.resources.pixel_gradients.raw();

        crate::training::execution::encode_ssim_horizontal(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &horizontal_moments_bind_group,
        )?;

        crate::training::execution::encode_ssim_backward_coefficients(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &coefficients_bind_group,
        )?;

        crate::training::execution::encode_ssim_backward_blur_horizontal(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &horizontal_backward_bind_group,
        )?;

        crate::training::execution::encode_dssim_backward_separable(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &final_backward_bind_group,
        )?;

        encoder.copy_buffer_to_buffer(
            pixel_gradients,
            0,
            readback.raw(),
            0,
            (pixel_count * std::mem::size_of::<GpuPixelGradient>()) as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let actual = readback.read::<GpuPixelGradient>(&gpu).await?;

        assert_eq!(actual.len(), pixel_count,);

        let mut max_error = 0.0_f32;

        for pixel in 0..pixel_count {
            let gpu_gradient = actual[pixel].value;

            let cpu_gradient = expected_gradients[pixel];

            println!(
                "pixel {pixel}: \
                 gpu={gpu_gradient:?}, \
                 cpu={cpu_gradient:?}",
            );

            for channel in 0..3 {
                let error = (gpu_gradient[channel] - cpu_gradient[channel]).abs();

                max_error = max_error.max(error);

                assert!(
                    error <= 3e-4,
                    "separable DSSIM gradient mismatch: \
                     pixel={pixel}, \
                     channel={channel}, \
                     gpu={}, \
                     cpu={}, \
                     error={error}",
                    gpu_gradient[channel],
                    cpu_gradient[channel],
                );
            }

            assert!(
                actual[pixel]._pad.abs() <= 1e-8,
                "pixel gradient padding is not zero: \
     pixel={pixel}, pad={}",
                actual[pixel]._pad,
            );
        }

        println!(
            "separable DSSIM gradient \
             max error={max_error}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn separable_dssim_loss_matches_cpu_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(4, 3);
        let scene = identity_scene(size);

        let capacity = TileRenderer::practical_capacity(1)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let rendered_cpu = vec![
            [0.15, 0.25, 0.35],
            [0.22, 0.31, 0.48],
            [0.37, 0.46, 0.51],
            [0.43, 0.58, 0.64],
            [0.52, 0.41, 0.32],
            [0.64, 0.53, 0.47],
            [0.71, 0.62, 0.56],
            [0.82, 0.74, 0.68],
            [0.24, 0.45, 0.63],
            [0.34, 0.56, 0.72],
            [0.45, 0.67, 0.81],
            [0.57, 0.78, 0.88],
        ];

        let target_cpu = vec![[0.0_f32; 3]; 12];

        let (expected_loss, _) = crate::training::loss::l1_dssim_loss_and_gradient(
            &rendered_cpu,
            &target_cpu,
            size,
            1.0,
        )?;

        let rendered_gpu = rendered_cpu
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2], 0.0])
            .collect::<Vec<_>>();

        renderer
            .renderer
            .resources
            .training_rendered_pixels
            .write(&rendered_gpu)?;

        renderer
            .resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new([size.x, size.y], 1.0))?;

        let target = GpuColorTarget::new(&gpu, &black_target(size)?)?;

        let horizontal_bind_group = renderer.kernels.ssim_horizontal_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let vertical_bind_group = renderer
            .kernels
            .dssim_loss_separable_bind_group(&gpu, &renderer.resources)?;

        let readback = gpu
            .buffer("separable DSSIM loss readback")
            .readback_for::<GpuColorTrainingStats>(1)?;

        let mut encoder = gpu.create_command_encoder("separable DSSIM reference test");

        let zero_stats = renderer.resources.zero_color_training_stats.raw();

        let stats_v0 = renderer.resources.color_training_stats.raw();

        let stats_reset = stats_v0;

        encoder.copy_buffer_to_buffer(
            zero_stats,
            0,
            stats_reset,
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        crate::training::execution::encode_ssim_horizontal(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &horizontal_bind_group,
        )?;

        crate::training::execution::encode_dssim_loss_separable(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &vertical_bind_group,
        )?;

        encoder.copy_buffer_to_buffer(
            stats_reset,
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let actual = readback.read::<GpuColorTrainingStats>(&gpu).await?;

        let actual_loss = actual[0].loss;

        let error = (actual_loss - expected_loss).abs();

        println!(
            "separable DSSIM: \
             gpu={actual_loss}, \
             cpu={expected_loss}, \
             error={error}",
        );

        assert!(
            error <= 2e-5,
            "separable DSSIM mismatch: \
             gpu={actual_loss}, \
             cpu={expected_loss}, \
             error={error}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn separable_ssim_backward_coefficients_match_cpu_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(4, 3);
        let pixel_count = (size.x * size.y) as usize;

        let scene = identity_scene(size);

        let capacity = TileRenderer::practical_capacity(1)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let rendered_cpu = vec![
            [0.15, 0.25, 0.35],
            [0.22, 0.31, 0.48],
            [0.37, 0.46, 0.51],
            [0.43, 0.58, 0.64],
            [0.52, 0.41, 0.32],
            [0.64, 0.53, 0.47],
            [0.71, 0.62, 0.56],
            [0.82, 0.74, 0.68],
            [0.24, 0.45, 0.63],
            [0.34, 0.56, 0.72],
            [0.45, 0.67, 0.81],
            [0.57, 0.78, 0.88],
        ];

        // Reconstruct the CPU target from the same Rgba8Unorm bytes as the GPU.
        // A nonzero target also exercises the E[xy] derivative.
        let target_u8 = [
            [26_u8, 51, 77],
            [51, 77, 102],
            [77, 102, 128],
            [102, 128, 153],
            [128, 102, 77],
            [153, 128, 102],
            [179, 153, 128],
            [204, 179, 153],
            [51, 102, 153],
            [77, 128, 179],
            [102, 153, 204],
            [128, 179, 230],
        ];

        let target_cpu = target_u8
            .iter()
            .map(|pixel| {
                [
                    pixel[0] as f32 / 255.0,
                    pixel[1] as f32 / 255.0,
                    pixel[2] as f32 / 255.0,
                ]
            })
            .collect::<Vec<_>>();

        let expected = reference_ssim_backward_coefficients(&rendered_cpu, &target_cpu, size);

        assert_eq!(expected.len(), pixel_count,);

        let rendered_gpu = rendered_cpu
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2], 0.0])
            .collect::<Vec<_>>();

        renderer
            .renderer
            .resources
            .training_rendered_pixels
            .write(&rendered_gpu)?;

        renderer
            .resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new([size.x, size.y], 1.0))?;

        let mut rgba = Vec::with_capacity(pixel_count * 4);

        for pixel in target_u8 {
            rgba.push(pixel[0]);
            rgba.push(pixel[1]);
            rgba.push(pixel[2]);
            rgba.push(255);
        }

        let target_image = TrainingImage::new(size, rgba)?;

        let target = GpuColorTarget::new(&gpu, &target_image)?;

        let horizontal_bind_group = renderer.kernels.ssim_horizontal_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let coefficients_bind_group = renderer
            .kernels
            .ssim_backward_coefficients_bind_group(&gpu, &renderer.resources)?;

        let readback = gpu
            .buffer("SSIM backward coefficients readback")
            .readback_for::<GpuSsimBackwardCoefficients>(pixel_count)?;

        let mut encoder = gpu.create_command_encoder("SSIM backward coefficients reference test");

        let coefficients = renderer.resources.ssim_backward_coefficients.raw();

        crate::training::execution::encode_ssim_horizontal(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &horizontal_bind_group,
        )?;

        crate::training::execution::encode_ssim_backward_coefficients(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &coefficients_bind_group,
        )?;

        encoder.copy_buffer_to_buffer(
            coefficients,
            0,
            readback.raw(),
            0,
            (pixel_count * std::mem::size_of::<GpuSsimBackwardCoefficients>()) as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let actual = readback.read::<GpuSsimBackwardCoefficients>(&gpu).await?;

        assert_eq!(actual.len(), pixel_count,);

        // Direct 2D and separable convolution sum in different orders; allow the existing numerical tolerance.
        let mut max_error = 0.0_f32;

        for pixel in 0..pixel_count {
            println!(
                "pixel {pixel}: \
                 gpu={:?}, cpu={:?}",
                actual[pixel], expected[pixel],
            );

            for channel in 0..3 {
                let mu_x_error =
                    (actual[pixel].mu_x[channel] - expected[pixel].mu_x[channel]).abs();

                let ex2_error = (actual[pixel].ex2[channel] - expected[pixel].ex2[channel]).abs();

                let exy_error = (actual[pixel].exy[channel] - expected[pixel].exy[channel]).abs();

                max_error = max_error.max(mu_x_error).max(ex2_error).max(exy_error);

                assert!(
                    mu_x_error <= 2e-4,
                    "SSIM mu_x coefficient mismatch: \
                     pixel={pixel}, \
                     channel={channel}, \
                     gpu={}, cpu={}, \
                     error={mu_x_error}",
                    actual[pixel].mu_x[channel],
                    expected[pixel].mu_x[channel],
                );

                assert!(
                    ex2_error <= 2e-4,
                    "SSIM ex2 coefficient mismatch: \
                     pixel={pixel}, \
                     channel={channel}, \
                     gpu={}, cpu={}, \
                     error={ex2_error}",
                    actual[pixel].ex2[channel],
                    expected[pixel].ex2[channel],
                );

                assert!(
                    exy_error <= 2e-4,
                    "SSIM exy coefficient mismatch: \
                     pixel={pixel}, \
                     channel={channel}, \
                     gpu={}, cpu={}, \
                     error={exy_error}",
                    actual[pixel].exy[channel],
                    expected[pixel].exy[channel],
                );
            }

            assert!(actual[pixel].mu_x[3].abs() <= 1e-8);

            assert!(actual[pixel].ex2[3].abs() <= 1e-8);

            assert!(actual[pixel].exy[3].abs() <= 1e-8);
        }

        println!("SSIM backward coefficient max error={max_error}",);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn separated_l1_loss_matches_legacy_color_backward_loss() -> Result<()> {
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

        let target = GpuColorTarget::new(&gpu, &black_target(size)?)?;

        // The fused shader is an independent reference for separated loss and backward passes.
        let legacy_readback = gpu
            .buffer("legacy L1 loss readback")
            .readback_for::<GpuColorTrainingStats>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("legacy L1 loss");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        encoder.copy_buffer_to_buffer(
            renderer.resources.color_training_stats.raw(),
            0,
            legacy_readback.raw(),
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let legacy_stats = legacy_readback.read::<GpuColorTrainingStats>(&gpu).await?;

        let legacy_loss = legacy_stats[0].loss;

        // Compare the float raster and separate L1 pass against the fused reference.
        renderer
            .resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new([size.x, size.y], 0.0))?;

        let separated_readback = gpu
            .buffer("separated L1 loss readback")
            .readback_for::<GpuColorTrainingStats>(1)?;

        let l1_bind_group = renderer.kernels.l1_loss_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("separated L1 loss");

        /*
         * Gaussian
         *   ↓
         * float RGB
         */
        crate::renderer::execution::differentiable_forward(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.renderer.kernels,
            1,
        );

        encoder.copy_buffer_to_buffer(
            renderer.resources.zero_color_training_stats.raw(),
            0,
            renderer.resources.color_training_stats.raw(),
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        /*
         * float RGB
         *   ↓
         * L1 + dL/dRGB
         */
        crate::training::execution::encode_l1_loss(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &l1_bind_group,
        )?;

        encoder.copy_buffer_to_buffer(
            renderer.resources.color_training_stats.raw(),
            0,
            separated_readback.raw(),
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let separated_stats = separated_readback
            .read::<GpuColorTrainingStats>(&gpu)
            .await?;

        let separated_loss = separated_stats[0].loss;

        let error = (legacy_loss - separated_loss).abs();

        println!(
            "legacy L1 loss={legacy_loss}, \
             separated L1 loss={separated_loss}, \
             error={error}",
        );

        assert!(legacy_loss > 1e-8, "legacy loss unexpectedly zero",);

        assert!(separated_loss > 1e-8, "separated loss unexpectedly zero",);

        // Reduction order differs, so compare with a numerical tolerance rather than bit equality.
        assert!(
            error <= 1e-6,
            "separated L1 loss does not match \
             legacy loss: \
             legacy={legacy_loss}, \
             separated={separated_loss}, \
             error={error}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn l1_image_loss_matches_cpu_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(2, 2);
        let scene = identity_scene(size);

        let capacity = TileRenderer::practical_capacity(1)?;

        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        // The GPU uses vec4 storage; alpha is excluded from the loss.
        let rendered_gpu = [
            [0.2, 0.4, 0.6, 0.0],
            [0.8, 0.3, 0.1, 0.0],
            [0.0, 0.5, 1.0, 0.0],
            [0.25, 0.0, 0.75, 0.0],
        ];

        let rendered_cpu = rendered_gpu
            .iter()
            .map(|pixel| [pixel[0], pixel[1], pixel[2]])
            .collect::<Vec<_>>();

        let target_cpu = vec![[0.0_f32; 3]; 4];

        // Lambda = 0 isolates L1 from the DSSIM term.
        let (expected_loss, expected_gradients) =
            crate::training::loss::l1_dssim_loss_and_gradient(
                &rendered_cpu,
                &target_cpu,
                size,
                0.0,
            )?;

        renderer
            .resources
            .image_loss_params
            .write_value(&GpuImageLossParams::new([size.x, size.y], 0.0))?;

        renderer
            .renderer
            .resources
            .training_rendered_pixels
            .write(&rendered_gpu)?;

        let target = GpuColorTarget::new(&gpu, &black_target(size)?)?;

        let bind_group = renderer.kernels.l1_loss_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let gradient_readback = gpu
            .buffer("L1 pixel gradient readback")
            .readback_for::<GpuPixelGradient>(4)?;

        let stats_readback = gpu
            .buffer("L1 loss readback")
            .readback_for::<GpuColorTrainingStats>(1)?;

        let mut encoder = gpu.create_command_encoder("L1 image loss reference test");

        let pixel_gradients = renderer.renderer.resources.pixel_gradients.raw();

        let zero_color_training_stats = renderer.resources.zero_color_training_stats.raw();

        let color_training_stats_v0 = renderer.resources.color_training_stats.raw();

        let color_training_stats_reset = color_training_stats_v0;

        let color_training_stats_out = color_training_stats_reset;

        // Atomic accumulation requires cleared statistics for each step.
        encoder.copy_buffer_to_buffer(
            zero_color_training_stats,
            0,
            color_training_stats_reset,
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        crate::training::execution::encode_l1_loss(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.kernels,
            &bind_group,
        )?;

        /*
         * Gradient readback.
         */
        encoder.copy_buffer_to_buffer(
            pixel_gradients,
            0,
            gradient_readback.raw(),
            0,
            (4 * std::mem::size_of::<GpuPixelGradient>()) as u64,
        );

        /*
         * Loss readback.
         */
        encoder.copy_buffer_to_buffer(
            color_training_stats_out,
            0,
            stats_readback.raw(),
            0,
            std::mem::size_of::<GpuColorTrainingStats>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let actual_gradients = gradient_readback.read::<GpuPixelGradient>(&gpu).await?;

        let actual_stats = stats_readback.read::<GpuColorTrainingStats>(&gpu).await?;

        assert_eq!(actual_gradients.len(), 4);
        assert_eq!(actual_stats.len(), 1);

        /*
         * Scalar loss.
         */
        let actual_loss = actual_stats[0].loss;

        let loss_error = (actual_loss - expected_loss).abs();

        println!(
            "L1 loss: \
             gpu={}, cpu={}, error={}",
            actual_loss, expected_loss, loss_error,
        );

        assert!(
            loss_error <= 1e-6,
            "L1 loss mismatch: \
             gpu={}, cpu={}, error={}",
            actual_loss,
            expected_loss,
            loss_error,
        );

        /*
         * dLoss / dRGB.
         */
        for pixel in 0..4 {
            let actual = actual_gradients[pixel].value;

            let expected = expected_gradients[pixel];

            println!(
                "pixel {pixel}: \
                 gpu={actual:?}, \
                 cpu={expected:?}",
            );

            for channel in 0..3 {
                let error = (actual[channel] - expected[channel]).abs();

                assert!(
                    error <= 1e-6,
                    "pixel gradient mismatch: \
                     pixel={pixel}, \
                     channel={channel}, \
                     gpu={}, cpu={}, \
                     error={error}",
                    actual[channel],
                    expected[channel],
                );
            }
        }

        Ok(())
    })
}

#[test]
fn staged_loss_shaders_validate_without_gpu() {
    for source in [
        include_str!("../../training/shaders/l1_loss.wgsl"),
        include_str!("../../training/shaders/dssim_loss_separable.wgsl"),
        include_str!("../../training/shaders/reduce_loss.wgsl"),
    ] {
        let module = naga::front::wgsl::parse_str(source).unwrap();
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap();
    }
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn staged_loss_reduction_matches_cpu_and_reuses_scratch() -> Result<()> {
    pollster::block_on(async {
        use crate::training::execution::{self, ImageLossBindGroups};
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        // Exercise a partial group and multiple groups, with no image-aligned assumptions.
        for size in [UVec2::new(1, 1), UVec2::new(17, 19)] {
            let n = (size.x * size.y) as usize;
            let renderer = TrainingBackend::new(
                &gpu,
                TileRenderer::new_3d(
                    &gpu,
                    &[centered_gaussian()],
                    identity_scene(size),
                    size,
                    wgpu::TextureFormat::Rgba8Unorm,
                    TileRenderer::practical_capacity(1)?,
                )?,
            )?;
            let target = GpuColorTarget::new(&gpu, &black_target(size)?)?;
            let r = &renderer.renderer.resources;
            let t = &renderer.resources;
            let k = &renderer.kernels;
            let l1 = k.l1_loss_bind_group(&gpu, r, t, target.texture())?;
            let horizontal = k.ssim_horizontal_bind_group(&gpu, r, t, target.texture())?;
            let dssim = k.dssim_loss_separable_bind_group(&gpu, t)?;
            let coefficients = k.ssim_backward_coefficients_bind_group(&gpu, t)?;
            let blur = k.ssim_backward_blur_horizontal_bind_group(&gpu, t)?;
            let backward = k.dssim_backward_separable_bind_group(&gpu, r, t, target.texture())?;
            let bindings = ImageLossBindGroups {
                l1: &l1,
                ssim_horizontal: &horizontal,
                dssim_loss_separable: &dssim,
                ssim_backward_coefficients: &coefficients,
                ssim_backward_blur_horizontal: &blur,
                dssim_backward_separable: &backward,
            };
            let readback = gpu
                .buffer("staged loss test")
                .readback_for::<GpuColorTrainingStats>(1)?;
            let gradient_readback = gpu
                .buffer("staged gradient test")
                .readback_for::<GpuPixelGradient>(n)?;
            // Reuse the buffers with different weights, then overwrite nonzero partials with zero.
            for (lambda, zero) in [(0.0, false), (0.2, false), (1.0, false), (0.2, true)] {
                let pixels: Vec<[f32; 4]> = (0..n)
                    .map(|i| {
                        if zero {
                            [0.0; 4]
                        } else {
                            [((i * 7 + 1) % 97) as f32 / 97.0, 0.3, 0.7, 0.0]
                        }
                    })
                    .collect();
                let rgb: Vec<_> = pixels.iter().map(|p| [p[0], p[1], p[2]]).collect();
                let (expected, gradients) = crate::training::loss::l1_dssim_loss_and_gradient(
                    &rgb,
                    &vec![[0.0; 3]; n],
                    size,
                    lambda,
                )?;
                r.training_rendered_pixels.write(&pixels)?;
                t.image_loss_params
                    .write_value(&GpuImageLossParams::new(size.to_array(), lambda))?;
                let mut encoder = gpu.create_command_encoder("staged loss reference");
                execution::image_loss(&mut encoder, r, t, k, &bindings)?;
                encoder.copy_buffer_to_buffer(
                    t.color_training_stats.raw(),
                    0,
                    readback.raw(),
                    0,
                    4,
                );
                encoder.copy_buffer_to_buffer(
                    r.pixel_gradients.raw(),
                    0,
                    gradient_readback.raw(),
                    0,
                    (n * std::mem::size_of::<GpuPixelGradient>()) as u64,
                );
                gpu.queue().submit(Some(encoder.finish()));
                let actual = readback.read::<GpuColorTrainingStats>(&gpu).await?[0].loss;
                assert!(
                    (actual - expected).abs() < 2e-5,
                    "size={size:?}, lambda={lambda}, zero={zero}, GPU={actual}, CPU={expected}"
                );
                let actual_gradients = gradient_readback.read::<GpuPixelGradient>(&gpu).await?;
                for (actual, expected) in actual_gradients.iter().zip(&gradients) {
                    // Compare raw RGB components of the POD vec4 without depending on field names.
                    let values: &[f32] = bytemuck::cast_slice(std::slice::from_ref(actual));
                    for c in 0..3 {
                        assert!(
                            (values[c] - expected[c]).abs() < 2e-5,
                            "pixel gradient mismatch: GPU={}, CPU={}",
                            values[c],
                            expected[c]
                        );
                    }
                }
            }
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn staged_loss_reduction_handles_strided_partials() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;
        // 259 partials require a second read by some lanes in the final reducer.
        let size = UVec2::new(257, 257);
        let renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                identity_scene(size),
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRenderer::practical_capacity(1)?,
            )?,
        )?;
        let t = &renderer.resources;
        let n = (t.loss_partials.size() / 4) as usize;
        assert_eq!(n, 259);
        let readback = gpu
            .buffer("strided loss test")
            .readback_for::<GpuColorTrainingStats>(1)?;
        for scale in [1.0f32, 0.0] {
            let partials: Vec<f32> = (0..n)
                .map(|i| scale * ((i % 7) as f32 - 3.0) / 1024.0)
                .collect();
            let expected = 0.25 + partials.iter().copied().sum::<f32>();
            t.loss_partials.write(&partials)?;
            t.color_training_stats
                .write(&[GpuColorTrainingStats { loss: 0.25 }])?;
            let mut encoder = gpu.create_command_encoder("strided loss reference");
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
                pass.set_pipeline(renderer.kernels.reduce_loss.raw());
                pass.set_bind_group(0, renderer.kernels.reduce_loss_bind_group.raw(), &[]);
                pass.dispatch_workgroups(1, 1, 1);
            }
            encoder.copy_buffer_to_buffer(t.color_training_stats.raw(), 0, readback.raw(), 0, 4);
            gpu.queue().submit(Some(encoder.finish()));
            assert_eq!(
                readback.read::<GpuColorTrainingStats>(&gpu).await?[0].loss,
                expected
            );
        }
        Ok(())
    })
}
