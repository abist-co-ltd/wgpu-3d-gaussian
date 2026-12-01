use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_applies_position_learning_rate_schedule() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        // An off-center Gaussian produces a measurable position gradient.
        gaussian.position = [-0.12, 0.06, -2.0];

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut trainer_renderer = TrainingBackend::new(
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

        // Keep independent moment buffers in the direct-Adam reference backend.
        let reference_renderer = TrainingBackend::new(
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

        // A two-step schedule exposes decay immediately: 0.01, then 0.001.
        let schedule = PositionLearningRateSchedule::new(0.01, 0.001, 1);

        let config = ColorTrainingConfig::new(0.0).with_position_learning_rate_schedule(schedule);

        let dataset = ColorTrainingDataset::new(vec![ColorTrainingView::new(
            scene,
            single_white_pixel_target(size, 11, 4)?,
        )])?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        let initial_trainer_position = read_first_gaussian(&gpu, &trainer_renderer).await?.position;

        let initial_reference_position = read_first_gaussian(&gpu, &reference_renderer)
            .await?
            .position;

        assert_eq!(initial_trainer_position, initial_reference_position,);

        // Schedule step 0 uses LR 0.01; Adam step 1 uses the first bias correction.
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1);

        let reference_step1 = run_position_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(0.01, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 1, 1),
        )
        .await?;

        let trainer_position_step1 = read_first_gaussian(&gpu, &trainer_renderer).await?.position;

        for (axis, component_value) in trainer_position_step1.iter().enumerate().take(3) {
            let error = (*component_value - reference_step1.position[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 1 position axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_position_step1[axis],
                reference_step1.position[axis],
            );
        }

        // Schedule step 1 uses LR 0.001; Adam step 2 must reuse the previous moments.
        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2);

        let reference_step2 = run_position_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(0.001, ADAM_BETA1, ADAM_BETA2, ADAM_EPSILON, 2, 1),
        )
        .await?;

        let trainer_position_step2 = read_first_gaussian(&gpu, &trainer_renderer).await?.position;

        for (axis, component_value) in trainer_position_step2.iter().enumerate().take(3) {
            let error = (*component_value - reference_step2.position[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 2 position axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_position_step2[axis],
                reference_step2.position[axis],
            );
        }

        let position_change = distance3(initial_trainer_position, trainer_position_step2);

        assert!(
            position_change > 1e-6,
            "position was not updated: \
             initial={initial_trainer_position:?}, \
             final={trainer_position_step2:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_rotation_with_adam() -> Result<()> {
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

        // Anisotropic scales make rotation observable in the rendered image.
        gaussian.scale = [-1.2, -0.8, -0.4];

        // Start with an unnormalized quaternion to exercise the normalization path.
        gaussian.rotation = [0.8, 0.2, -0.3, 0.4];

        let learning_rate = 0.01_f32;
        let beta1 = ADAM_BETA1;
        let beta2 = ADAM_BETA2;
        let epsilon = ADAM_EPSILON;

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut trainer_renderer = TrainingBackend::new(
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

        let reference_renderer = TrainingBackend::new(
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

        let target_image = single_white_pixel_target(size, 11, 4)?;

        let dataset = ColorTrainingDataset::new(vec![ColorTrainingView::new(scene, target_image)])?;

        let config = ColorTrainingConfig::new(0.0)
            .with_rotation_learning_rate(learning_rate)
            .with_lambda_dssim(0.0);

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        /*
         * Step 1
         */
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1);

        let reference_step1 = run_rotation_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        let trainer_rotation_step1 = read_first_gaussian(&gpu, &trainer_renderer).await?.rotation;

        for (component, component_value) in trainer_rotation_step1.iter().enumerate().take(4) {
            let error = (*component_value - reference_step1.rotation[component]).abs();

            assert!(
                error <= 1e-5,
                "step 1 rotation component \
                 {component} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_rotation_step1[component],
                reference_step1.rotation[component],
            );
        }

        /*
         * Step 2
         */
        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2);

        let reference_step2 = run_rotation_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        let trainer_rotation_step2 = read_first_gaussian(&gpu, &trainer_renderer).await?.rotation;

        for (component, component_value) in trainer_rotation_step2.iter().enumerate().take(4) {
            let error = (*component_value - reference_step2.rotation[component]).abs();

            assert!(
                error <= 1e-5,
                "step 2 rotation component \
                 {component} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_rotation_step2[component],
                reference_step2.rotation[component],
            );
        }

        let norm = (trainer_rotation_step2[0] * trainer_rotation_step2[0]
            + trainer_rotation_step2[1] * trainer_rotation_step2[1]
            + trainer_rotation_step2[2] * trainer_rotation_step2[2]
            + trainer_rotation_step2[3] * trainer_rotation_step2[3])
            .sqrt();

        assert!(
            (norm - 1.0).abs() <= 1e-5,
            "production rotation is not normalized: \
             rotation={trainer_rotation_step2:?}, \
             norm={norm}",
        );

        // Compare orientation alignment because the initial quaternion is intentionally not normalized.
        let initial_normalized = normalize_rotation_after_update(gaussian.rotation);

        let change = 1.0 - quaternion_alignment(initial_normalized, trainer_rotation_step2);

        assert!(
            change > 1e-6,
            "ColorTrainer did not update rotation: \
             initial={initial_normalized:?}, \
             final={trainer_rotation_step2:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn rotation_adam_matches_cpu_reference_after_two_steps() -> Result<()> {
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

        // Anisotropy makes the image sensitive to rotation.
        gaussian.scale = [-1.2, -0.8, -0.4];

        // The initial quaternion is intentionally not normalized.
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

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let mut expected = RotationAdamReference::new(gaussian.rotation);

        /*
         * Step 1
         */
        let actual_step1 = run_rotation_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        expected.step(
            actual_step1.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            1,
        );

        assert_rotation_adam_matches_reference(&actual_step1, &expected);

        assert!(
            actual_step1.gradient.iter().any(|g| g.abs() > 1e-8),
            "all rotation gradients are zero: {:?}",
            actual_step1.gradient,
        );

        let actual_step2 = run_rotation_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        // Use the new GPU gradient after the first rotation update for the second CPU-reference step.
        expected.step(
            actual_step2.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            2,
        );

        assert_rotation_adam_matches_reference(&actual_step2, &expected);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_scale_with_adam() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        // Rotated anisotropic scales produce measurable derivatives along multiple axes.
        gaussian.scale = [-1.2, -0.8, -0.4];

        gaussian.rotation = [0.8, 0.2, -0.3, 0.4];

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let trainer_capacity = TileRenderer::practical_capacity(1)?;

        let mut trainer_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                trainer_capacity,
            )?,
        )?;

        let reference_capacity = TileRenderer::practical_capacity(1)?;

        let reference_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                reference_capacity,
            )?,
        )?;

        let views = vec![ColorTrainingView::new(
            scene,
            single_white_pixel_target(size, 11, 4)?,
        )];

        let config = ColorTrainingConfig::new(0.0).with_scale_learning_rate(learning_rate);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        let initial_trainer_scale = read_first_gaussian(&gpu, &trainer_renderer).await?.scale;

        let initial_reference_scale = read_first_gaussian(&gpu, &reference_renderer).await?.scale;

        assert_eq!(initial_trainer_scale, initial_reference_scale,);

        /*
         * Step 1
         */
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1,);

        let reference_step1 = run_scale_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        let trainer_scale_step1 = read_first_gaussian(&gpu, &trainer_renderer).await?.scale;

        for (axis, component_value) in trainer_scale_step1.iter().enumerate().take(3) {
            let error = (*component_value - reference_step1.scale[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 1 scale axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_scale_step1[axis],
                reference_step1.scale[axis],
            );
        }

        /*
         * Step 2
         */
        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2,);

        let reference_step2 = run_scale_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        let trainer_scale_step2 = read_first_gaussian(&gpu, &trainer_renderer).await?.scale;

        for (axis, component_value) in trainer_scale_step2.iter().enumerate().take(3) {
            let error = (*component_value - reference_step2.scale[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 2 scale axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_scale_step2[axis],
                reference_step2.scale[axis],
            );
        }

        let scale_change = distance3(initial_trainer_scale, trainer_scale_step2);

        assert!(
            scale_change > 1e-6,
            "ColorTrainer did not update scale: \
             initial={initial_trainer_scale:?}, \
             final={trainer_scale_step2:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn scale_adam_matches_cpu_reference_after_two_steps() -> Result<()> {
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

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let mut expected = ScaleAdamReference::new(gaussian.scale);

        /*
         * Step 1
         */
        let actual_step1 = run_scale_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        expected.step(
            actual_step1.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            1,
        );

        assert_scale_adam_matches_reference(&actual_step1, &expected);

        assert!(
            actual_step1.gradient.iter().any(|g| g.abs() > 1e-8),
            "all scale gradients are zero: {:?}",
            actual_step1.gradient,
        );

        let scale_change = distance3(gaussian.scale, actual_step1.scale);

        assert!(
            scale_change > 1e-6,
            "scale was not updated: \
             initial={:?}, actual={:?}, gradient={:?}",
            gaussian.scale,
            actual_step1.scale,
            actual_step1.gradient,
        );

        let actual_step2 = run_scale_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        // Recompute gradients after the scale update; reusing the first step's gradient would mask stale bindings.
        expected.step(
            actual_step2.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            2,
        );

        assert_scale_adam_matches_reference(&actual_step2, &expected);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_position_with_adam() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let trainer_capacity = TileRenderer::practical_capacity(1)?;

        let mut trainer_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                trainer_capacity,
            )?,
        )?;

        let reference_capacity = TileRenderer::practical_capacity(1)?;

        let reference_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                reference_capacity,
            )?,
        )?;

        // An off-center white target produces a nonzero position derivative.
        let trainer_target = single_white_pixel_target(size, 11, 11)?;

        let views = vec![ColorTrainingView::new(scene, trainer_target)];

        let config = ColorTrainingConfig::new(0.0).with_position_learning_rate(learning_rate);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target =
            GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 11)?)?;

        let initial_trainer_position = read_first_position(&gpu, &trainer_renderer).await?;

        let initial_reference_position = read_first_position(&gpu, &reference_renderer).await?;

        assert_eq!(initial_trainer_position, initial_reference_position,);

        /*
         * Step 1
         */
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1,);

        let reference_step1 = run_position_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        let trainer_position_step1 = read_first_position(&gpu, &trainer_renderer).await?;

        for (axis, component_value) in trainer_position_step1.iter().enumerate().take(3) {
            let error = (*component_value - reference_step1.position[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 1 position axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_position_step1[axis],
                reference_step1.position[axis],
            );
        }

        /*
         * Step 2
         */
        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2,);

        let reference_step2 = run_position_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        let trainer_position_step2 = read_first_position(&gpu, &trainer_renderer).await?;

        for (axis, component_value) in trainer_position_step2.iter().enumerate().take(3) {
            let error = (*component_value - reference_step2.position[axis]).abs();

            assert!(
                error <= 1e-5,
                "step 2 position axis {axis} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_position_step2[axis],
                reference_step2.position[axis],
            );
        }

        let position_change = distance3(initial_trainer_position, trainer_position_step2);

        assert!(
            position_change > 1e-6,
            "ColorTrainer did not update position: \
             initial={initial_trainer_position:?}, \
             final={trainer_position_step2:?}",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn position_adam_matches_cpu_reference_after_two_steps() -> Result<()> {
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

        // An off-center white target breaks the positional symmetry.
        let target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 11)?)?;

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let mut expected = PositionAdamReference::new(gaussian.position);

        /*
         * Step 1
         */
        let actual_step1 = run_position_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        expected.step(
            actual_step1.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            1,
        );

        assert_position_adam_matches_reference(&actual_step1, &expected);

        let position_change = distance3(gaussian.position, actual_step1.position);

        assert!(
            position_change > 1e-6,
            "position was not updated: \
             initial={:?}, actual={:?}, gradient={:?}",
            gaussian.position,
            actual_step1.position,
            actual_step1.gradient,
        );

        let actual_step2 = run_position_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        // The second step must differentiate at the updated position.
        expected.step(
            actual_step2.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            2,
        );

        assert_position_adam_matches_reference(&actual_step2, &expected);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_opacity_with_adam() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussian = centered_gaussian();

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut trainer_renderer = TrainingBackend::new(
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

        let reference_capacity = TileRenderer::practical_capacity(1)?;

        let reference_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                reference_capacity,
            )?,
        )?;

        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(learning_rate);

        let trainer_view = ColorTrainingView::new(scene, black_target(size)?);

        let dataset = ColorTrainingDataset::new(vec![trainer_view])?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target_image = black_target(size)?;

        let reference_target = GpuColorTarget::new(&gpu, &reference_target_image)?;

        let initial_trainer_opacity = read_first_opacity_logit(&gpu, &trainer_renderer).await?;

        let initial_reference_opacity = read_first_opacity_logit(&gpu, &reference_renderer).await?;

        assert_eq!(initial_trainer_opacity, initial_reference_opacity,);

        /*
         * Step 1
         */
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1);

        let reference_step1 = run_opacity_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        let trainer_opacity_step1 = read_first_opacity_logit(&gpu, &trainer_renderer).await?;

        let step1_error = (trainer_opacity_step1 - reference_step1.opacity).abs();

        assert!(
            step1_error <= 1e-5,
            "step 1 opacity mismatch: \
             trainer={}, reference={}, error={}",
            trainer_opacity_step1,
            reference_step1.opacity,
            step1_error,
        );

        // The second Adam step must use step = 2 and the moments retained from step 1.
        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2);

        let reference_step2 = run_opacity_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        let trainer_opacity_step2 = read_first_opacity_logit(&gpu, &trainer_renderer).await?;

        let step2_error = (trainer_opacity_step2 - reference_step2.opacity).abs();

        assert!(
            step2_error <= 1e-5,
            "step 2 opacity mismatch: \
             trainer={}, reference={}, error={}",
            trainer_opacity_step2,
            reference_step2.opacity,
            step2_error,
        );

        // A black target should reduce the opacity logit.
        assert!(
            trainer_opacity_step2 < initial_trainer_opacity,
            "opacity logit did not decrease: \
             initial={}, final={}",
            initial_trainer_opacity,
            trainer_opacity_step2,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn opacity_adam_matches_cpu_reference_after_two_steps() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        // The centered fixture starts at opacity logit zero, matching the CPU reference.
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

        let learning_rate = 0.01_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let mut expected = ScalarAdamReference::new(gaussian.opacity);

        /*
         * Step 1
         */
        let actual_step1 = run_opacity_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        expected.step(
            actual_step1.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            1,
        );

        assert_opacity_adam_matches_reference(&actual_step1, &expected);

        assert!(
            actual_step1.opacity < gaussian.opacity,
            "opacity logit did not decrease: \
             initial={}, actual={}",
            gaussian.opacity,
            actual_step1.opacity,
        );

        let actual_step2 = run_opacity_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        expected.step(
            actual_step2.gradient,
            learning_rate,
            beta1,
            beta2,
            epsilon,
            2,
        );

        assert_opacity_adam_matches_reference(&actual_step2, &expected);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_sh_dc_with_adam() -> Result<()> {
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

        let mut trainer_renderer = TrainingBackend::new(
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

        let reference_capacity = TileRenderer::practical_capacity(1)?;

        let reference_renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                reference_capacity,
            )?,
        )?;

        let target_image = black_target(size)?;

        let trainer_target = ColorTrainingView::new(scene, black_target(size)?);

        let dataset = ColorTrainingDataset::new(vec![trainer_target])?;

        let learning_rate = 0.0025_f32;

        let config = ColorTrainingConfig::new(learning_rate);

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let reference_target = GpuColorTarget::new(&gpu, &target_image)?;

        /*
         * Step 1
         */
        let trainer_step1 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step1.step, 0);
        assert_eq!(trainer.completed_steps(), 1);

        let reference_step1 = run_color_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, 0.9, 0.999, 1e-8, 1, 1),
        )
        .await?;

        let trainer_sh_dc = read_first_sh_dc(&gpu, &trainer_renderer).await?;

        for (channel, component_value) in trainer_sh_dc.iter().enumerate().take(4) {
            let error = (*component_value - reference_step1.sh_dc[channel]).abs();

            assert!(
                error <= 1e-5,
                "step 1 SH DC channel {channel} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_sh_dc[channel],
                reference_step1.sh_dc[channel],
            );
        }

        let trainer_step2 = trainer.step(&gpu, &mut trainer_renderer).await?;

        assert_eq!(trainer_step2.step, 1);
        assert_eq!(trainer.completed_steps(), 2);

        let reference_step2 = run_color_adam_step(
            &gpu,
            &reference_renderer,
            scene,
            &reference_target,
            GpuAdamParams::new(learning_rate, 0.9, 0.999, 1e-8, 2, 1),
        )
        .await?;

        let trainer_sh_dc = read_first_sh_dc(&gpu, &trainer_renderer).await?;

        for (channel, component_value) in trainer_sh_dc.iter().enumerate().take(4) {
            let error = (*component_value - reference_step2.sh_dc[channel]).abs();

            assert!(
                error <= 1e-5,
                "step 2 SH DC channel {channel} mismatch: \
                 trainer={}, reference={}, error={error}",
                trainer_sh_dc[channel],
                reference_step2.sh_dc[channel],
            );
        }

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_adam_matches_cpu_reference_after_two_steps() -> Result<()> {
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

        let learning_rate = 1e-2_f32;
        let beta1 = 0.9_f32;
        let beta2 = 0.999_f32;
        let epsilon = 1e-8_f32;

        let mut expected = ColorAdamReference::new([0.0; 4]);

        /*
         * Step 1
         */
        let actual_step1 = run_color_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 1, 1),
        )
        .await?;

        let gradient1 = [
            actual_step1.gradient[0],
            actual_step1.gradient[1],
            actual_step1.gradient[2],
            0.0,
        ];

        expected.step(gradient1, learning_rate, beta1, beta2, epsilon, 1);

        assert_color_adam_matches_reference(&actual_step1, &expected);

        // Reusing GPU resources checks that both moments survive across steps.
        let actual_step2 = run_color_adam_step(
            &gpu,
            &renderer,
            scene,
            &target,
            GpuAdamParams::new(learning_rate, beta1, beta2, epsilon, 2, 1),
        )
        .await?;

        let gradient2 = [
            actual_step2.gradient[0],
            actual_step2.gradient[1],
            actual_step2.gradient[2],
            0.0,
        ];

        expected.step(gradient2, learning_rate, beta1, beta2, epsilon, 2);

        assert_color_adam_matches_reference(&actual_step2, &expected);

        // The unused fourth SH DC lane must remain zero in parameters and both moments.
        assert_eq!(actual_step2.sh_dc[3], 0.0);
        assert_eq!(actual_step2.first_moment[3], 0.0);
        assert_eq!(actual_step2.second_moment[3], 0.0);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_updates_opacity_and_reduces_loss() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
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

        let initial_opacity_logit = read_first_opacity_logit(&gpu, &renderer).await?;

        assert_eq!(initial_opacity_logit, 0.0,);

        let views = vec![ColorTrainingView::new(scene, black_target(size)?)];

        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(1.0);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;
        let mut losses = Vec::new();

        for _ in 0..8 {
            let result = trainer.step(&gpu, &mut renderer).await?;

            losses.push(result.loss);
        }

        let final_opacity_logit = read_first_opacity_logit(&gpu, &renderer).await?;

        println!("opacity-only losses: {losses:?}");

        println!(
            "opacity logit: \
             {initial_opacity_logit} \
             -> {final_opacity_logit}"
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "opacity training did not reduce \
             loss: {losses:?}",
        );

        assert!(
            final_opacity_logit < initial_opacity_logit,
            "opacity logit did not decrease: \
             initial={initial_opacity_logit}, \
             final={final_opacity_logit}",
        );

        let final_opacity = 1.0 / (1.0 + (-final_opacity_logit).exp());

        assert!(
            final_opacity < 0.5,
            "sigmoid opacity should be below \
             its initial value: \
             opacity={final_opacity}",
        );

        Ok(())
    })
}
