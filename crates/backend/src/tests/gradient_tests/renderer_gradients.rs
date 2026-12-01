use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn separated_color_backward_matches_legacy_gradient() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();
        gaussian.position = [0.18, -0.12, -2.0];
        gaussian.opacity = 0.2;
        gaussian.scale = [-1.2, -0.8, -0.4];
        gaussian.rotation = [0.8, 0.2, -0.3, 0.4];
        gaussian.sh[0] = 0.4;
        gaussian.sh[1] = -0.2;
        gaussian.sh[2] = 0.1;

        let target = single_white_pixel_target(size, 11, 4)?;

        let legacy = compute_gaussian_gradients(&gpu, size, scene, &[gaussian], &target).await?;

        let separated =
            compute_gaussian_gradients_separated(&gpu, size, scene, &[gaussian], &target).await?;

        assert_eq!(legacy.len(), 1);
        assert_eq!(separated.len(), 1);

        let expected = legacy[0];
        let actual = separated[0];

        let expected_values = expected
            .color_opacity
            .into_iter()
            .chain(expected.uv_conic_ab)
            .chain(expected.conic_c_cov2d);

        let actual_values = actual
            .color_opacity
            .into_iter()
            .chain(actual.uv_conic_ab)
            .chain(actual.conic_c_cov2d);

        for (index, (expected, actual)) in expected_values.zip(actual_values).enumerate() {
            let error = (actual - expected).abs();

            assert!(
                error <= 1e-5,
                "separated backward mismatch: index={index}, actual={actual}, expected={expected}, error={error}",
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn front_gaussian_reduces_back_opacity_gradient() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        let back = occlusion_test_gaussian(-2.0, 0.0, [-0.8, -0.8, -0.8]);

        // sigmoid(-10) is about 0.000045, below the alpha threshold.
        let transparent_front = occlusion_test_gaussian(-1.5, -10.0, [-0.4, -0.4, -0.4]);

        let opaque_front = occlusion_test_gaussian(-1.5, 2.0, [-0.4, -0.4, -0.4]);

        let target = black_target(size)?;

        let back_only = compute_gaussian_gradients(&gpu, size, scene, &[back], &target).await?;

        // Input order is back, then front; correct depth sorting must reverse the compositing order.
        let with_transparent_front =
            compute_gaussian_gradients(&gpu, size, scene, &[back, transparent_front], &target)
                .await?;

        let with_opaque_front =
            compute_gaussian_gradients(&gpu, size, scene, &[back, opaque_front], &target).await?;

        let back_only_gradient = back_only[0].color_opacity[3];

        let transparent_gradient = with_transparent_front[0].color_opacity[3];

        let occluded_gradient = with_opaque_front[0].color_opacity[3];

        let opaque_front_gradient = with_opaque_front[1].color_opacity[3];

        let transparent_error = (transparent_gradient - back_only_gradient).abs();

        let transparent_tolerance = 1e-7_f32.max(back_only_gradient.abs() * 1e-4);

        let occlusion_ratio = occluded_gradient.abs() / back_only_gradient.abs().max(1e-12);

        println!("back opacity gradient:");

        println!("  back only       = {}", back_only_gradient,);

        println!("  transparent     = {}", transparent_gradient,);

        println!("  opaque front    = {}", occluded_gradient,);

        println!("  occlusion ratio = {}", occlusion_ratio,);

        println!("front opacity gradient = {}", opaque_front_gradient,);

        // Positive color over a black target gives a positive opacity-loss derivative.
        assert!(
            back_only_gradient > 0.0,
            "back-only opacity gradient should \
             be positive: {}",
            back_only_gradient,
        );

        assert!(
            transparent_gradient > 0.0,
            "transparent-front back gradient \
             should be positive: {}",
            transparent_gradient,
        );

        assert!(
            occluded_gradient > 0.0,
            "occluded back gradient should \
             remain positive: {}",
            occluded_gradient,
        );

        assert!(
            transparent_error <= transparent_tolerance,
            "transparent front changed back \
             opacity gradient: \
             back_only={}, transparent={}, \
             error={}, tolerance={}",
            back_only_gradient,
            transparent_gradient,
            transparent_error,
            transparent_tolerance,
        );

        // An opaque foreground reduces transmittance and therefore the background gradient.
        assert!(
            occluded_gradient.abs() < back_only_gradient.abs(),
            "opaque front did not reduce back \
             opacity gradient: \
             back_only={}, occluded={}",
            back_only_gradient,
            occluded_gradient,
        );

        assert!(
            occlusion_ratio < 0.75,
            "back opacity gradient was not \
             sufficiently attenuated: \
             ratio={}, back_only={}, \
             occluded={}",
            occlusion_ratio,
            back_only_gradient,
            occluded_gradient,
        );

        assert!(
            opaque_front_gradient.is_finite() && opaque_front_gradient.abs() > 1e-8,
            "front Gaussian has invalid opacity \
             gradient: {}",
            opaque_front_gradient,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn front_opacity_gradient_matches_finite_difference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        let back = occlusion_test_gaussian(-2.0, 0.0, [-0.8, -0.8, -0.8]);

        let front = occlusion_test_gaussian(-1.5, 1.0, [-0.4, -0.4, -0.4]);

        let target = black_target(size)?;

        let gradients =
            compute_gaussian_gradients(&gpu, size, scene, &[back, front], &target).await?;

        assert_eq!(gradients.len(), 2);

        let actual = gradients[1].color_opacity[3];

        // A background Gaussian changes the foreground gradient through occlusion.
        let front_only_gradients =
            compute_gaussian_gradients(&gpu, size, scene, &[front], &target).await?;

        let front_only_gradient = front_only_gradients[0].color_opacity[3];

        // Opacity is stored as a logit, so finite differences perturb the logit, not alpha.
        let epsilon = 1e-2_f32;

        let mut plus_front = front;

        plus_front.opacity += epsilon;

        let mut minus_front = front;

        minus_front.opacity -= epsilon;

        let plus_loss = compute_color_loss(&gpu, size, scene, &[back, plus_front], &target).await?;

        let minus_loss =
            compute_color_loss(&gpu, size, scene, &[back, minus_front], &target).await?;

        let expected = (plus_loss - minus_loss) / (2.0 * epsilon);

        let error = (actual - expected).abs();

        let tolerance = 2e-5_f32.max(expected.abs() * 2e-2);

        println!("front opacity gradient:");

        println!("  backward       = {}", actual,);

        println!("  finite diff    = {}", expected,);

        println!("  front only     = {}", front_only_gradient,);

        println!("  plus loss      = {}", plus_loss,);

        println!("  minus loss     = {}", minus_loss,);

        println!("  error          = {}", error,);

        assert!(
            actual.is_finite(),
            "front opacity gradient is \
             not finite: {actual}",
        );

        assert!(
            expected.is_finite(),
            "finite-difference gradient \
             is not finite: {expected}",
        );

        assert!(actual.abs() > 1e-8, "front opacity gradient is zero",);

        assert!(
            error <= tolerance,
            "front opacity gradient mismatch: \
             actual={}, expected={}, \
             error={}, tolerance={}",
            actual,
            expected,
            error,
            tolerance,
        );

        // For equal colors over black, dC/dalpha_front = C_front - alpha_back * C_back.
        // The background therefore reduces the foreground opacity derivative.
        assert!(
            actual.abs() < front_only_gradient.abs(),
            "back Gaussian did not affect \
             front opacity gradient: \
             with_back={}, front_only={}",
            actual,
            front_only_gradient,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn covariance_position_backward_matches_finite_difference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.position = [0.18, -0.12, -2.0];

        gaussian.scale = [-1.2, -0.8, -0.4];

        gaussian.rotation = [0.8, 0.2, -0.3, 0.4];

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

        let target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        let uv_position_readback = gpu
            .buffer("UV position gradient readback")
            .readback_for::<GpuPositionGradient>(1)?;

        let final_position_readback = gpu
            .buffer("final position gradient readback")
            .readback_for::<GpuPositionGradient>(1)?;

        let gaussian_gradient_readback = gpu
            .buffer("Gaussian gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("covariance position backward test");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        crate::renderer::execution::encode_cov2d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        record_single_value_readback(
            &mut encoder,
            renderer.renderer.resources.position_gradients.raw(),
            &uv_position_readback,
            std::mem::size_of::<GpuPositionGradient>() as u64,
        )?;

        record_single_value_readback(
            &mut encoder,
            renderer.renderer.resources.gaussian_gradients.raw(),
            &gaussian_gradient_readback,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        )?;

        crate::renderer::execution::encode_cov_position_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        record_single_value_readback(
            &mut encoder,
            renderer.renderer.resources.position_gradients.raw(),
            &final_position_readback,
            std::mem::size_of::<GpuPositionGradient>() as u64,
        )?;

        gpu.queue().submit(Some(encoder.finish()));

        let uv_values = uv_position_readback
            .read::<GpuPositionGradient>(&gpu)
            .await?;

        let final_values = final_position_readback
            .read::<GpuPositionGradient>(&gpu)
            .await?;

        let gaussian_gradients = gaussian_gradient_readback
            .read::<GpuGaussianGradient>(&gpu)
            .await?;

        let cov2d_gradient = gaussian_gradients[0].conic_c_cov2d[1..4]
            .try_into()
            .unwrap();

        let expected = finite_difference_cov_position_gradient(&scene, &gaussian, cov2d_gradient);

        let actual = [
            final_values[0].x - uv_values[0].x,
            final_values[0].y - uv_values[0].y,
            final_values[0].z - uv_values[0].z,
        ];

        for axis in 0..3 {
            let error = (actual[axis] - expected[axis]).abs();

            let tolerance = 5e-4_f32.max(expected[axis].abs() * 1e-2);

            assert!(
                error <= tolerance,
                "covariance position gradient \
                 axis {axis} mismatch: \
                 actual={}, expected={}, \
                 error={}, tolerance={}",
                actual[axis],
                expected[axis],
                error,
                tolerance,
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn rotation_backward_matches_finite_difference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.scale = [-1.2, -0.8, -0.4];

        // An unnormalized quaternion exercises the normalization derivative.
        gaussian.rotation = [0.8, 0.2, -0.3, 0.4];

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

        let target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        let cov3d_readback = gpu
            .buffer("cov3d gradient readback")
            .readback_for::<GpuCov3dGradient>(1)?;

        let rotation_readback = gpu
            .buffer("rotation gradient readback")
            .readback_for::<GpuRotationGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("rotation backward test");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        crate::renderer::execution::encode_cov2d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        crate::renderer::execution::encode_cov3d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        crate::renderer::execution::encode_rotation_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        gpu.queue().submit(Some(encoder.finish()));

        let cov3d_values = cov3d_readback.read::<GpuCov3dGradient>(&gpu).await?;

        let rotation_values = rotation_readback.read::<GpuRotationGradient>(&gpu).await?;

        let cov3d_gradient = [
            cov3d_values[0].upper0[0],
            cov3d_values[0].upper0[1],
            cov3d_values[0].upper0[2],
            cov3d_values[0].upper0[3],
            cov3d_values[0].upper1[0],
            cov3d_values[0].upper1[1],
        ];

        let expected =
            finite_difference_rotation_gradient(gaussian.scale, gaussian.rotation, cov3d_gradient);

        let actual = rotation_values[0].value;

        for component in 0..4 {
            let error = (actual[component] - expected[component]).abs();

            let tolerance = 2e-4_f32.max(expected[component].abs() * 5e-3);

            assert!(
                error <= tolerance,
                "rotation gradient component \
                 {component} mismatch: \
                 actual={}, expected={}, \
                 error={}, tolerance={}",
                actual[component],
                expected[component],
                error,
                tolerance,
            );
        }

        let radial_gradient = gaussian.rotation[0] * actual[0]
            + gaussian.rotation[1] * actual[1]
            + gaussian.rotation[2] * actual[2]
            + gaussian.rotation[3] * actual[3];

        assert!(
            radial_gradient.abs() <= 1e-5,
            "rotation gradient contains radial \
             component: {radial_gradient}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn scale_backward_matches_cov3d_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let white_x = 11;
        let white_y = 4;

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.scale = [-1.2, -0.8, -0.4];

        let axis = glam::Vec3::new(1.0, 2.0, 3.0).normalize();

        let half_angle = 0.4_f32;

        let sin_half = half_angle.sin();

        gaussian.rotation = [
            half_angle.cos(),
            axis.x * sin_half,
            axis.y * sin_half,
            axis.z * sin_half,
        ];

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

        let target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, white_x, white_y)?)?;

        let cov3d_readback = gpu
            .buffer("cov3d gradient readback")
            .readback_for::<GpuCov3dGradient>(1)?;

        let scale_readback = gpu
            .buffer("scale gradient readback")
            .readback_for::<GpuScaleGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("scale backward test");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        crate::renderer::execution::encode_cov2d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        crate::renderer::execution::encode_cov3d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        crate::renderer::execution::encode_scale_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        encoder.copy_buffer_to_buffer(
            renderer.renderer.resources.cov3d_gradients.raw(),
            0,
            cov3d_readback.raw(),
            0,
            std::mem::size_of::<GpuCov3dGradient>() as u64,
        );

        encoder.copy_buffer_to_buffer(
            renderer.renderer.resources.scale_gradients.raw(),
            0,
            scale_readback.raw(),
            0,
            std::mem::size_of::<GpuScaleGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let cov3d_values = cov3d_readback.read::<GpuCov3dGradient>(&gpu).await?;

        let scale_values = scale_readback.read::<GpuScaleGradient>(&gpu).await?;

        assert_eq!(cov3d_values.len(), 1);
        assert_eq!(scale_values.len(), 1);

        let cov3d_gradient = [
            cov3d_values[0].upper0[0],
            cov3d_values[0].upper0[1],
            cov3d_values[0].upper0[2],
            cov3d_values[0].upper0[3],
            cov3d_values[0].upper1[0],
            cov3d_values[0].upper1[1],
        ];

        let expected =
            expected_log_scale_gradient(gaussian.scale, gaussian.rotation, cov3d_gradient);

        let actual = scale_values[0].value;

        for axis in 0..3 {
            let error = (actual[axis] - expected[axis]).abs();

            assert!(
                error <= 5e-5,
                "log-scale gradient axis \
                 {axis} mismatch: \
                 actual={}, expected={}, \
                 error={error}",
                actual[axis],
                expected[axis],
            );

            assert!(
                actual[axis].is_finite(),
                "log-scale gradient axis \
                 {axis} is not finite",
            );
        }

        assert_eq!(scale_values[0]._pad, 0.0,);

        assert!(
            actual.iter().any(|value| value.abs() > 1e-8),
            "all log-scale gradients are zero: \
             {actual:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn cov3d_backward_matches_projection_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let white_x = 11;
        let white_y = 4;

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

        let target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, white_x, white_y)?)?;

        let readback = gpu
            .buffer("cov3d gradient readback")
            .readback_for::<GpuCov3dGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("cov3d backward test");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        crate::renderer::execution::encode_cov2d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        crate::renderer::execution::encode_cov3d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        encoder.copy_buffer_to_buffer(
            renderer.renderer.resources.cov3d_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuCov3dGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let values = readback.read::<GpuCov3dGradient>(&gpu).await?;

        assert_eq!(values.len(), 1);

        let conic_gradient =
            expected_centered_conic_gradient_for_white_pixel(size, white_x, white_y);

        let covariance = size.x as f32 * size.x as f32 * 0.25 + 0.3;

        let conic = [covariance.recip(), 0.0, covariance.recip()];

        let cov2d_gradient = conic_to_cov2d_gradient(conic, conic_gradient);

        let depth = -gaussian.position[2];

        let expected = expected_centered_cov3d_gradient(&scene, depth, cov2d_gradient);

        let actual = [
            values[0].upper0[0],
            values[0].upper0[1],
            values[0].upper0[2],
            values[0].upper0[3],
            values[0].upper1[0],
            values[0].upper1[1],
        ];

        for component in 0..6 {
            let error = (actual[component] - expected[component]).abs();

            assert!(
                error <= 5e-5,
                "cov3d gradient component \
                 {component} mismatch: \
                 actual={}, expected={}, \
                 error={error}",
                actual[component],
                expected[component],
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn cov2d_backward_matches_inverse_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let white_x = 11;
        let white_y = 4;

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

        let target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, white_x, white_y)?)?;

        let readback = gpu
            .buffer("Gaussian gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("cov2d backward test");

        crate::training::execution::record_color_backward_frame(
            &mut encoder,
            &renderer.renderer.resources,
            &renderer.resources,
            &renderer.renderer.kernels,
            &renderer.kernels,
            &backward_bind_group,
            1,
        )?;

        crate::renderer::execution::encode_cov2d_backward(
            &mut encoder,
            &renderer.renderer.kernels,
            1,
        )?;

        encoder.copy_buffer_to_buffer(
            renderer.renderer.resources.gaussian_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuGaussianGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let conic_gradient =
            expected_centered_conic_gradient_for_white_pixel(size, white_x, white_y);

        let covariance = size.x as f32 * size.x as f32 * 0.25 + 0.3;

        let conic = [covariance.recip(), 0.0, covariance.recip()];

        let expected = conic_to_cov2d_gradient(conic, conic_gradient);

        let actual = [
            gradients[0].conic_c_cov2d[1],
            gradients[0].conic_c_cov2d[2],
            gradients[0].conic_c_cov2d[3],
        ];

        for component in 0..3 {
            let error = (actual[component] - expected[component]).abs();

            assert!(
                error <= 2e-5,
                "cov2d gradient component \
                 {component} mismatch: \
                 actual={}, expected={}, \
                 error={error}",
                actual[component],
                expected[component],
            );
        }

        assert!(
            actual[1].abs() > 1e-8,
            "covariance B gradient \
             should not be zero: {actual:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn conic_backward_matches_single_gaussian_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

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

        let target = GpuColorTarget::new(&gpu, &black_target(size)?)?;

        let readback = gpu
            .buffer("conic gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("conic backward test");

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
            renderer.renderer.resources.gaussian_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuGaussianGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let expected = expected_centered_conic_gradient(size);

        let actual = [
            gradients[0].uv_conic_ab[2],
            gradients[0].uv_conic_ab[3],
            gradients[0].conic_c_cov2d[0],
        ];

        for component in 0..3 {
            let error = (actual[component] - expected[component]).abs();

            assert!(
                error <= 1e-5,
                "conic gradient component \
                 {component} mismatch: \
                 actual={}, expected={}, \
                 error={error}",
                actual[component],
                expected[component],
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn position_backward_matches_projection_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let white_x = 11;
        let white_y = 4;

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

        let target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, white_x, white_y)?)?;

        let readback = gpu
            .buffer("position gradient readback")
            .readback_for::<GpuPositionGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("position backward test");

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
            renderer.renderer.resources.position_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuPositionGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuPositionGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let expected_uv = expected_centered_uv_gradient(size, white_x, white_y);

        let expected = expected_identity_position_gradient(size, expected_uv);

        let actual = [gradients[0].x, gradients[0].y, gradients[0].z];

        for axis in 0..3 {
            let error = (actual[axis] - expected[axis]).abs();

            assert!(
                error <= 1e-5,
                "position gradient axis {axis} \
                 mismatch: actual={}, \
                 expected={}, error={error}",
                actual[axis],
                expected[axis],
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn position_backward_zeros_gradients_for_culled_gaussians() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        for (case, position, projection) in [
            ("near plane", [0.0, 0.0, 0.0], Mat4::IDENTITY),
            ("zero clip w", [0.0, 0.0, -1.0], Mat4::ZERO),
        ] {
            let mut scene = identity_scene(size);
            scene.proj = projection.to_cols_array_2d();
            let mut gaussian = centered_gaussian();
            gaussian.position = position;

            let renderer = TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRenderer::practical_capacity(1)?,
            )?;

            let mut gaussian_gradient = GpuGaussianGradient::default();
            gaussian_gradient.uv_conic_ab[..2].copy_from_slice(&[1.0, -0.5]);
            gpu.write_buffer(
                renderer.resources.gaussian_gradients.raw(),
                0,
                &[gaussian_gradient],
            );
            gpu.write_buffer(
                renderer.resources.position_gradients.raw(),
                0,
                &[GpuPositionGradient {
                    x: 1.0,
                    y: 1.0,
                    z: 1.0,
                    _pad: 0.0,
                }],
            );

            let readback = gpu
                .buffer("culled position gradient readback")
                .readback_for::<GpuPositionGradient>(1)?;
            let mut encoder = gpu.create_command_encoder("culled position backward test");
            crate::renderer::execution::encode_position_backward(
                &mut encoder,
                &renderer.kernels,
                1,
            )?;
            encoder.copy_buffer_to_buffer(
                renderer.resources.position_gradients.raw(),
                0,
                readback.raw(),
                0,
                std::mem::size_of::<GpuPositionGradient>() as u64,
            );
            gpu.queue().submit(Some(encoder.finish()));

            let gradient = readback.read::<GpuPositionGradient>(&gpu).await?[0];
            assert_eq!(
                [gradient.x, gradient.y, gradient.z],
                [0.0; 3],
                "{case} should produce zero position gradients",
            );
        }
        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn uv_backward_matches_single_gaussian_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let white_x = 11;
        let white_y = 7;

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

        let target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, white_x, white_y)?)?;

        let readback = gpu
            .buffer("UV gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("UV backward test");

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
            renderer.renderer.resources.gaussian_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuGaussianGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let expected = expected_centered_uv_gradient(size, white_x, white_y);

        let actual = [gradients[0].uv_conic_ab[0], gradients[0].uv_conic_ab[1]];

        for axis in 0..2 {
            let error = (actual[axis] - expected[axis]).abs();

            assert!(
                error <= 1e-5,
                "UV gradient axis {axis} \
                 mismatch: actual={}, \
                 expected={}, error={error}",
                actual[axis],
                expected[axis],
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn opacity_backward_matches_single_gaussian_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let gaussian = centered_gaussian();
        let scene = identity_scene(size);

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

        let readback = gpu
            .buffer("opacity gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("opacity backward test");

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
            renderer.renderer.resources.gaussian_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuGaussianGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let expected = expected_centered_opacity_gradient(size);

        let actual = gradients[0].color_opacity[3];
        let error = (actual - expected).abs();

        assert!(
            error <= 1e-5,
            "opacity gradient mismatch: \
             actual={actual}, \
             expected={expected}, \
             error={error}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_backward_matches_single_gaussian_reference() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let gaussian = centered_gaussian();
        let scene = identity_scene(size);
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

        let target_image = TrainingImage::new(size, vec![0; (size.x * size.y * 4) as usize])?;

        let target = GpuColorTarget::new(&gpu, &target_image)?;

        let readback = gpu
            .buffer("color gradient readback")
            .readback_for::<GpuGaussianGradient>(1)?;

        let backward_bind_group = renderer.kernels.color_backward_bind_group(
            &gpu,
            &renderer.renderer.resources,
            &renderer.resources,
            target.texture(),
        )?;

        let mut encoder = gpu.create_command_encoder("color backward test");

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
            renderer.renderer.resources.gaussian_gradients.raw(),
            0,
            readback.raw(),
            0,
            std::mem::size_of::<GpuGaussianGradient>() as u64,
        );

        gpu.queue().submit(Some(encoder.finish()));

        let gradients = readback.read::<GpuGaussianGradient>(&gpu).await?;

        assert_eq!(gradients.len(), 1);

        let expected = expected_centered_gaussian_gradient(size);

        let actual = gradients[0].color_opacity;

        for (channel, component_value) in actual.iter().enumerate().take(3) {
            let error = (*component_value - expected).abs();

            assert!(
                error <= 1e-5,
                "channel {channel} gradient mismatch: \
                 actual={}, expected={}, error={error}",
                actual[channel],
                expected,
            );
        }

        Ok(())
    })
}
