use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn scheduled_training_runs_actions_after_completed_iteration() -> Result<()> {
    pollster::block_on(async {
        use rand::{SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.position = [0.0, 0.0, -2.0];

        gaussian.opacity = 0.0;
        // sigmoid(0) = 0.5

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRenderer::practical_capacity(1)?,
            )?,
        )?;

        // Disable opacity updates so the scheduled reset, not optimization, changes the initial 0.5 alpha.
        let training_config = ColorTrainingConfig::new(1e-6);

        let mut trainer =
            ColorTrainer::new_single_view(&gpu, scene, black_target(size)?, training_config)?;

        let densification_config = TrainingDensificationConfig {
            schedule: DensificationSchedule {
                densify_from_step: 0,
                densify_until_step: 10,
                densification_interval: 2,
                opacity_reset_interval: 3,
            },

            gradient_threshold: 1e30,

            percent_dense: 0.01,

            scene_extent: 10.0,

            min_opacity: 0.0,

            split_count: 2,

            opacity_reset_max: 0.01,
        };

        let mut rng = StdRng::seed_from_u64(42);

        /*
         * iteration 1
         */
        let step1 = trainer
            .step_with_densification(&gpu, &mut renderer, densification_config, &mut rng)
            .await?;

        assert_eq!(step1.training.step, 0,);

        assert!(step1.densification.is_none(),);

        assert!(step1.opacity_reset_count.is_none(),);

        /*
         * iteration 2
         *
         * densification interval。
         */
        let step2 = trainer
            .step_with_densification(&gpu, &mut renderer, densification_config, &mut rng)
            .await?;

        assert_eq!(step2.training.step, 1,);

        let densification = step2
            .densification
            .expect("iteration 2 should run densification");

        assert_eq!(densification.previous_count, 1,);

        assert_eq!(densification.new_count, 1,);

        assert!(step2.opacity_reset_count.is_none(),);

        /*
         * iteration 3
         *
         * opacity reset interval。
         */
        let step3 = trainer
            .step_with_densification(&gpu, &mut renderer, densification_config, &mut rng)
            .await?;

        assert_eq!(step3.training.step, 2,);

        assert!(step3.densification.is_none(),);

        assert_eq!(step3.opacity_reset_count, Some(1),);

        let state = renderer.read_training_state(&gpu).await?;

        let opacity = 1.0 / (1.0 + (-state.gaussians[0].opacity).exp());

        assert!(
            (opacity - 0.01).abs() < 1e-6,
            "unexpected opacity: {opacity}",
        );

        assert_eq!(trainer.completed_steps(), 3,);

        Ok(())
    })
}

#[test]
fn color_training_dataset_rejects_mixed_sizes() -> Result<()> {
    let small = UVec2::new(16, 16);

    let large = UVec2::new(32, 16);

    let views = vec![
        ColorTrainingView::new(identity_scene(small), black_target(small)?),
        ColorTrainingView::new(identity_scene(large), black_target(large)?),
    ];

    let result = ColorTrainingDataset::new(views);

    assert!(result.is_err());

    Ok(())
}

#[test]
fn color_training_dataset_rejects_empty_views() {
    let result = ColorTrainingDataset::new(Vec::new());

    assert!(result.is_err());
}

#[test]
fn color_training_dataset_validates_views() -> Result<()> {
    let size = UVec2::new(16, 16);

    let views = vec![
        ColorTrainingView::new(identity_scene(size), black_target(size)?),
        ColorTrainingView::new(identity_scene(size), black_target(size)?),
    ];

    let dataset = ColorTrainingDataset::new(views)?;

    assert!(!dataset.is_empty());

    assert_eq!(dataset.target_size(), size,);

    assert_eq!(dataset.views().len(), 2,);

    Ok(())
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_two_gaussian_positions() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(48, 48);

        let scene = identity_scene(size);

        let (initial_gaussians, target_gaussians) = two_position_training_gaussians();

        let target = multi_gaussian_target_from_gaussians(size, &scene, &target_gaussians)?;

        let capacity = TileRenderer::practical_capacity(2)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &initial_gaussians,
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let config = ColorTrainingConfig::new(0.0).with_position_learning_rate(0.003);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, target, config)?;

        let initial = renderer.renderer.readback_gaussians(&gpu).await?;

        assert_eq!(initial.len(), 2);

        let initial_distances = [
            distance3(initial[0].position, target_gaussians[0].position),
            distance3(initial[1].position, target_gaussians[1].position),
        ];

        let mut losses = Vec::new();

        for _ in 0..192 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_gaussians = renderer.renderer.readback_gaussians(&gpu).await?;

        assert_eq!(final_gaussians.len(), 2,);

        let final_distances = [
            distance3(final_gaussians[0].position, target_gaussians[0].position),
            distance3(final_gaussians[1].position, target_gaussians[1].position),
        ];

        println!(
            "two-Gaussian losses: \
             {losses:?}"
        );

        println!(
            "Gaussian 0 position: \
             {:?} -> {:?}, target={:?}",
            initial[0].position, final_gaussians[0].position, target_gaussians[0].position,
        );

        println!(
            "Gaussian 1 position: \
             {:?} -> {:?}, target={:?}",
            initial[1].position, final_gaussians[1].position, target_gaussians[1].position,
        );

        println!(
            "distances: {:?} -> {:?}",
            initial_distances, final_distances,
        );

        assert!(
            losses.iter().all(|loss| loss.is_finite()),
            "two-Gaussian training produced \
             non-finite loss: {losses:?}",
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "two-Gaussian training did not \
             reduce loss: first={}, last={}",
            losses.first().unwrap(),
            losses.last().unwrap(),
        );

        for gaussian_id in 0..2 {
            assert!(
                final_distances[gaussian_id] < initial_distances[gaussian_id],
                "Gaussian {gaussian_id} did not \
                 approach its target: \
                 initial_distance={}, \
                 final_distance={}, \
                 initial={:?}, final={:?}, \
                 target={:?}",
                initial_distances[gaussian_id],
                final_distances[gaussian_id],
                initial[gaussian_id].position,
                final_gaussians[gaussian_id].position,
                target_gaussians[gaussian_id].position,
            );
        }

        assert!(
            final_gaussians[0].position[0] < final_gaussians[1].position[0],
            "Gaussian order was crossed: \
             left={:?}, right={:?}",
            final_gaussians[0].position,
            final_gaussians[1].position,
        );

        assert!(
            final_gaussians[0].position[0] > initial[0].position[0],
            "left Gaussian did not move right",
        );

        assert!(
            final_gaussians[1].position[0] < initial[1].position[0],
            "right Gaussian did not move left",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn trained_gaussians_can_be_written_to_ply() -> Result<()> {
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

        let trained = renderer.renderer.readback_gaussians(&gpu).await?;

        let mut ply = Vec::new();

        splat::io::ply::write_gaussians_ply(&mut ply, &trained)?;

        assert!(ply.starts_with(b"ply\n"),);

        assert!(
            ply.windows(b"element vertex 1".len(),)
                .any(|window| window == b"element vertex 1"),
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_from_multiple_views() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let mut initial_gaussian = centered_gaussian();

        initial_gaussian.position = [-0.10, 0.06, -2.0];

        initial_gaussian.opacity = -0.4;

        initial_gaussian.scale = [-0.7, -1.4, -1.5];

        initial_gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        initial_gaussian.sh[0] = -0.2;

        initial_gaussian.sh[1] = 0.1;

        initial_gaussian.sh[2] = -0.1;

        let mut target_gaussian = initial_gaussian;

        target_gaussian.position = [0.10, -0.04, -2.0];

        target_gaussian.opacity = 0.5;

        target_gaussian.scale = [-0.5, -1.15, -1.5];

        target_gaussian.rotation = z_axis_rotation_wxyz(0.55);

        target_gaussian.sh[0] = 0.8;

        target_gaussian.sh[1] = -0.35;

        target_gaussian.sh[2] = 0.45;

        let camera_positions = [-0.15_f32, 0.15_f32];

        let views = camera_positions
            .into_iter()
            .map(|camera_x| {
                let scene = translated_camera_scene(size, camera_x);

                let target = single_gaussian_target_for_translated_camera(
                    size,
                    &scene,
                    &target_gaussian,
                    camera_x,
                )?;

                Ok(ColorTrainingView::new(scene, target))
            })
            .collect::<Result<Vec<_>>>()?;

        let initial_scene = translated_camera_scene(size, camera_positions[0]);

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[initial_gaussian],
                initial_scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let config = ColorTrainingConfig::new(0.0025)
            .with_opacity_learning_rate(0.02)
            .with_position_learning_rate(0.002)
            .with_scale_learning_rate(0.03)
            .with_rotation_learning_rate(0.03);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        assert_eq!(trainer.view_count(), 2,);

        assert_eq!(trainer.next_view_index(), 0,);

        let initial = read_first_gaussian(&gpu, &renderer).await?;

        let initial_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let initial_position_distance = distance_xy(initial.position, target_gaussian.position);

        let initial_sh_distance = distance3(
            [initial_sh_dc[0], initial_sh_dc[1], initial_sh_dc[2]],
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
            ],
        );

        const EPOCH_COUNT: usize = 128;

        let mut mean_losses = Vec::with_capacity(EPOCH_COUNT);

        let mut view0_losses = Vec::with_capacity(EPOCH_COUNT);

        let mut view1_losses = Vec::with_capacity(EPOCH_COUNT);

        for _ in 0..EPOCH_COUNT {
            let epoch = trainer.train_epoch(&gpu, &mut renderer).await?;

            assert_eq!(epoch.view_count(), 2,);

            assert_eq!(epoch.steps[0].view_index, 0,);

            assert_eq!(epoch.steps[1].view_index, 1,);

            let view0_loss = epoch.view_loss(0).context("epoch has no loss for view 0")?;

            let view1_loss = epoch.view_loss(1).context("epoch has no loss for view 1")?;

            mean_losses.push(epoch.mean_loss);

            view0_losses.push(view0_loss);

            view1_losses.push(view1_loss);
        }

        let final_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        let final_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let final_position_distance =
            distance_xy(final_gaussian.position, target_gaussian.position);

        let final_sh_distance = distance3(
            [final_sh_dc[0], final_sh_dc[1], final_sh_dc[2]],
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
            ],
        );

        let final_rotation_norm = (final_gaussian.rotation[0] * final_gaussian.rotation[0]
            + final_gaussian.rotation[1] * final_gaussian.rotation[1]
            + final_gaussian.rotation[2] * final_gaussian.rotation[2]
            + final_gaussian.rotation[3] * final_gaussian.rotation[3])
            .sqrt();

        println!(
            "multi-view mean losses: \
             {mean_losses:?}"
        );

        println!(
            "view 0 losses: \
             {view0_losses:?}"
        );

        println!(
            "view 1 losses: \
             {view1_losses:?}"
        );

        println!(
            "position: {:?} -> {:?}, \
             target={:?}",
            initial.position, final_gaussian.position, target_gaussian.position,
        );

        println!(
            "SH DC: {:?} -> {:?}, \
             target={:?}",
            initial_sh_dc,
            final_sh_dc,
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
                0.0,
            ],
        );

        assert_eq!(trainer.completed_steps(), (EPOCH_COUNT * 2) as u64,);

        assert_eq!(trainer.next_view_index(), 0,);

        assert!(
            mean_losses
                .iter()
                .chain(view0_losses.iter())
                .chain(view1_losses.iter())
                .all(|loss| loss.is_finite()),
            "multi-view training produced \
             non-finite loss",
        );

        assert!(
            mean_losses.last().unwrap() < mean_losses.first().unwrap(),
            "mean loss did not decrease: \
             first={}, last={}",
            mean_losses.first().unwrap(),
            mean_losses.last().unwrap(),
        );

        assert!(
            view0_losses.last().unwrap() < view0_losses.first().unwrap(),
            "view 0 loss did not decrease: \
             first={}, last={}",
            view0_losses.first().unwrap(),
            view0_losses.last().unwrap(),
        );

        assert!(
            view1_losses.last().unwrap() < view1_losses.first().unwrap(),
            "view 1 loss did not decrease: \
             first={}, last={}",
            view1_losses.first().unwrap(),
            view1_losses.last().unwrap(),
        );

        assert!(
            final_position_distance < initial_position_distance,
            "position did not approach \
             multi-view target: \
             initial_distance={}, \
             final_distance={}, \
             initial={:?}, final={:?}, \
             target={:?}",
            initial_position_distance,
            final_position_distance,
            initial.position,
            final_gaussian.position,
            target_gaussian.position,
        );

        assert!(
            final_sh_distance < initial_sh_distance,
            "SH DC did not approach target: \
             initial_distance={}, \
             final_distance={}",
            initial_sh_distance,
            final_sh_distance,
        );

        assert!(
            (final_rotation_norm - 1.0).abs() <= 1e-5,
            "trained quaternion is not \
             normalized: norm={}, \
             rotation={:?}",
            final_rotation_norm,
            final_gaussian.rotation,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_all_parameters_from_target() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);
        let scene = identity_scene(size);

        let mut initial_gaussian = centered_gaussian();

        initial_gaussian.position = [-0.10, 0.06, -2.0];

        initial_gaussian.opacity = -0.4;

        initial_gaussian.scale = [-0.7, -1.4, -1.5];

        initial_gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        initial_gaussian.sh[0] = -0.2;
        initial_gaussian.sh[1] = 0.1;
        initial_gaussian.sh[2] = -0.1;

        let mut target_gaussian = initial_gaussian;

        target_gaussian.position = [0.10, -0.04, -2.0];

        target_gaussian.opacity = 0.5;

        target_gaussian.scale = [-0.5, -1.15, -1.5];

        target_gaussian.rotation = z_axis_rotation_wxyz(0.55);

        // Channel-dependent target changes cannot be explained by opacity alone.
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

        let views = vec![ColorTrainingView::new(scene, target)];

        let config = ColorTrainingConfig::new(0.0025)
            .with_opacity_learning_rate(0.02)
            .with_position_learning_rate(0.002)
            .with_scale_learning_rate(0.03)
            .with_rotation_learning_rate(0.03);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let initial = read_first_gaussian(&gpu, &renderer).await?;

        let initial_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let initial_position_distance = distance_xy(initial.position, target_gaussian.position);

        let initial_sh_distance = distance3(
            [initial_sh_dc[0], initial_sh_dc[1], initial_sh_dc[2]],
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
            ],
        );

        let mut losses = Vec::new();

        for _ in 0..256 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        let final_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let final_position_distance =
            distance_xy(final_gaussian.position, target_gaussian.position);

        let final_sh_distance = distance3(
            [final_sh_dc[0], final_sh_dc[1], final_sh_dc[2]],
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
            ],
        );

        let final_rotation_norm = (final_gaussian.rotation[0] * final_gaussian.rotation[0]
            + final_gaussian.rotation[1] * final_gaussian.rotation[1]
            + final_gaussian.rotation[2] * final_gaussian.rotation[2]
            + final_gaussian.rotation[3] * final_gaussian.rotation[3])
            .sqrt();

        let sh_change = distance3(
            [initial_sh_dc[0], initial_sh_dc[1], initial_sh_dc[2]],
            [final_sh_dc[0], final_sh_dc[1], final_sh_dc[2]],
        );

        let position_change = distance3(initial.position, final_gaussian.position);

        let scale_change = distance3(initial.scale, final_gaussian.scale);

        let rotation_alignment = quaternion_alignment(initial.rotation, final_gaussian.rotation);

        let opacity_change = (final_gaussian.opacity - initial.opacity).abs();

        println!("all-parameter losses: {losses:?}");

        println!(
            "SH DC: {:?} -> {:?}, target={:?}",
            initial_sh_dc,
            final_sh_dc,
            [
                target_gaussian.sh[0],
                target_gaussian.sh[1],
                target_gaussian.sh[2],
                0.0,
            ],
        );

        println!(
            "opacity: {} -> {}, target={}",
            initial.opacity, final_gaussian.opacity, target_gaussian.opacity,
        );

        println!(
            "position: {:?} -> {:?}, target={:?}",
            initial.position, final_gaussian.position, target_gaussian.position,
        );

        println!(
            "scale: {:?} -> {:?}, target={:?}",
            initial.scale, final_gaussian.scale, target_gaussian.scale,
        );

        println!(
            "rotation: {:?} -> {:?}, target={:?}",
            initial.rotation, final_gaussian.rotation, target_gaussian.rotation,
        );

        assert!(
            losses.iter().all(|loss| loss.is_finite()),
            "training produced non-finite loss: \
             {losses:?}",
        );

        assert!(
            final_sh_dc.iter().all(|value| value.is_finite()),
            "training produced non-finite SH DC: \
             {final_sh_dc:?}",
        );

        assert!(
            final_gaussian
                .position
                .iter()
                .chain(final_gaussian.scale.iter())
                .chain(final_gaussian.rotation.iter())
                .all(|value| value.is_finite()),
            "training produced non-finite \
             Gaussian parameters: \
             position={:?}, scale={:?}, \
             rotation={:?}",
            final_gaussian.position,
            final_gaussian.scale,
            final_gaussian.rotation,
        );

        assert!(
            final_gaussian.opacity.is_finite(),
            "training produced non-finite opacity: {}",
            final_gaussian.opacity,
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "all-parameter training did not \
             reduce loss: first={}, last={}",
            losses.first().unwrap(),
            losses.last().unwrap(),
        );

        // Channel-dependent targets make SH DC learning identifiable separately from opacity.
        assert!(
            final_sh_distance < initial_sh_distance,
            "SH DC did not approach target: \
             initial_distance={}, \
             final_distance={}, \
             initial={:?}, final={:?}",
            initial_sh_distance,
            final_sh_distance,
            initial_sh_dc,
            final_sh_dc,
        );

        assert!(
            final_position_distance < initial_position_distance,
            "position did not approach target: \
             initial_distance={}, \
             final_distance={}",
            initial_position_distance,
            final_position_distance,
        );

        // Jointly trained parameters can compensate for each other.
        // Require each update path to run, but not monotonic convergence of every parameter to the target.
        assert!(sh_change > 1e-6, "SH DC did not change",);

        assert!(opacity_change > 1e-6, "opacity did not change",);

        assert!(position_change > 1e-6, "position did not change",);

        assert!(scale_change > 1e-6, "scale did not change",);

        assert!(
            rotation_alignment < 1.0 - 1e-7,
            "rotation did not change: \
             initial={:?}, final={:?}",
            initial.rotation,
            final_gaussian.rotation,
        );

        assert!(
            (final_rotation_norm - 1.0).abs() <= 1e-5,
            "trained quaternion is not normalized: \
             norm={}, rotation={:?}",
            final_rotation_norm,
            final_gaussian.rotation,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_geometry_from_target() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        // Anisotropic scales make the initial rotation observable.
        let mut initial_gaussian = centered_gaussian();

        initial_gaussian.position = [-0.12, 0.06, -2.0];

        initial_gaussian.scale = [-0.7, -1.4, -1.5];

        initial_gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        let mut target_gaussian = initial_gaussian;

        target_gaussian.position = [0.12, -0.04, -2.0];

        target_gaussian.scale = [-0.5, -1.15, -1.5];

        target_gaussian.rotation = z_axis_rotation_wxyz(0.55);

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

        let views = vec![ColorTrainingView::new(scene, target)];

        // Use smaller rates for simultaneous geometry updates than for isolated-parameter tests.
        let config = ColorTrainingConfig::new(0.0)
            .with_position_learning_rate(0.003)
            .with_scale_learning_rate(0.005)
            .with_rotation_learning_rate(0.05);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let initial = read_first_gaussian(&gpu, &renderer).await?;

        let initial_position_distance = distance_xy(initial.position, target_gaussian.position);

        let initial_cov2d = cov2d_from_identity_scene(&scene, &initial, initial.position);

        let target_cov2d =
            cov2d_from_identity_scene(&scene, &target_gaussian, target_gaussian.position);

        let initial_cov2d_distance = covariance2d_distance(initial_cov2d, target_cov2d);

        let initial_rotation_alignment =
            quaternion_alignment(initial.rotation, target_gaussian.rotation);

        let mut losses = Vec::new();

        for _ in 0..192 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        let final_position_distance =
            distance_xy(final_gaussian.position, target_gaussian.position);

        let final_cov2d =
            cov2d_from_identity_scene(&scene, &final_gaussian, final_gaussian.position);

        let final_cov2d_distance = covariance2d_distance(final_cov2d, target_cov2d);

        let final_rotation_alignment =
            quaternion_alignment(final_gaussian.rotation, target_gaussian.rotation);

        let final_rotation_norm = (final_gaussian.rotation[0] * final_gaussian.rotation[0]
            + final_gaussian.rotation[1] * final_gaussian.rotation[1]
            + final_gaussian.rotation[2] * final_gaussian.rotation[2]
            + final_gaussian.rotation[3] * final_gaussian.rotation[3])
            .sqrt();

        println!("geometry losses: {losses:?}");

        println!(
            "position: {:?} -> {:?}, target={:?}",
            initial.position, final_gaussian.position, target_gaussian.position,
        );

        println!(
            "scale: {:?} -> {:?}, target={:?}",
            initial.scale, final_gaussian.scale, target_gaussian.scale,
        );

        println!(
            "rotation: {:?} -> {:?}, target={:?}",
            initial.rotation, final_gaussian.rotation, target_gaussian.rotation,
        );

        println!(
            "position distance: {} -> {}",
            initial_position_distance, final_position_distance,
        );

        println!(
            "rotation alignment: {} -> {}",
            initial_rotation_alignment, final_rotation_alignment,
        );

        assert!(
            losses.iter().all(|loss| loss.is_finite()),
            "geometry training produced \
             non-finite loss: {losses:?}",
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "geometry training did not reduce \
             loss: first={}, last={}",
            losses.first().unwrap(),
            losses.last().unwrap(),
        );

        assert!(
            final_position_distance < initial_position_distance,
            "position did not approach target: \
             initial_distance={}, \
             final_distance={}, \
             initial={:?}, final={:?}, \
             target={:?}",
            initial_position_distance,
            final_position_distance,
            initial.position,
            final_gaussian.position,
            target_gaussian.position,
        );

        assert!(
            final_cov2d_distance < initial_cov2d_distance,
            "projected covariance did not approach target: \
     initial_distance={}, \
     final_distance={}, \
     initial_cov2d={:?}, \
     final_cov2d={:?}, \
     target_cov2d={:?}",
            initial_cov2d_distance,
            final_cov2d_distance,
            initial_cov2d,
            final_cov2d,
            target_cov2d,
        );

        let rotation_norm = (final_gaussian.rotation[0] * final_gaussian.rotation[0]
            + final_gaussian.rotation[1] * final_gaussian.rotation[1]
            + final_gaussian.rotation[2] * final_gaussian.rotation[2]
            + final_gaussian.rotation[3] * final_gaussian.rotation[3])
            .sqrt();

        assert!(
            (rotation_norm - 1.0).abs() <= 1e-5,
            "trained rotation is not normalized: \
     rotation={:?}, norm={rotation_norm}",
            final_gaussian.rotation,
        );

        assert!(
            (final_rotation_norm - 1.0).abs() <= 1e-5,
            "trained quaternion is not normalized: \
             norm={}, rotation={:?}",
            final_rotation_norm,
            final_gaussian.rotation,
        );

        assert!(
            final_gaussian
                .position
                .iter()
                .chain(final_gaussian.scale.iter())
                .chain(final_gaussian.rotation.iter())
                .all(|value| value.is_finite()),
            "geometry training produced \
             non-finite parameters: \
             position={:?}, scale={:?}, \
             rotation={:?}",
            final_gaussian.position,
            final_gaussian.scale,
            final_gaussian.rotation,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_rotation_from_target() -> Result<()> {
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

        // Different X/Y scales make the image sensitive to rotation.
        initial_gaussian.scale = [-0.5, -1.5, -1.5];

        initial_gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        let target_angle = 0.7_f32;

        let target_rotation = z_axis_rotation_wxyz(target_angle);

        let mut target_gaussian = initial_gaussian;

        target_gaussian.rotation = target_rotation;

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

        let views = vec![ColorTrainingView::new(scene, target)];

        let config = ColorTrainingConfig::new(0.0).with_rotation_learning_rate(0.1);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let initial = read_first_gaussian(&gpu, &renderer).await?;

        let initial_alignment = quaternion_alignment(initial.rotation, target_rotation);

        let mut losses = Vec::new();

        for _ in 0..128 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        let final_alignment = quaternion_alignment(final_gaussian.rotation, target_rotation);

        let final_norm = (final_gaussian.rotation[0] * final_gaussian.rotation[0]
            + final_gaussian.rotation[1] * final_gaussian.rotation[1]
            + final_gaussian.rotation[2] * final_gaussian.rotation[2]
            + final_gaussian.rotation[3] * final_gaussian.rotation[3])
            .sqrt();

        println!("rotation-only losses: {losses:?}");

        println!(
            "rotation: {:?} -> {:?}, \
             target={:?}",
            initial.rotation, final_gaussian.rotation, target_rotation,
        );

        println!("alignment: {} -> {}", initial_alignment, final_alignment,);

        assert!(
            losses.iter().all(|loss| loss.is_finite()),
            "rotation training produced \
             non-finite loss: {losses:?}",
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "rotation training did not reduce \
             loss: {losses:?}",
        );

        assert!(
            final_gaussian
                .rotation
                .iter()
                .all(|value| value.is_finite()),
            "rotation training produced \
             non-finite quaternion: {:?}",
            final_gaussian.rotation,
        );

        assert!(
            (final_norm - 1.0).abs() <= 1e-5,
            "trained quaternion is not \
             normalized: norm={}, \
             rotation={:?}",
            final_norm,
            final_gaussian.rotation,
        );

        assert!(
            final_alignment > initial_alignment,
            "rotation did not approach target: \
             initial_alignment={}, \
             final_alignment={}, \
             initial={:?}, final={:?}, \
             target={:?}",
            initial_alignment,
            final_alignment,
            initial.rotation,
            final_gaussian.rotation,
            target_rotation,
        );

        let rotation_change = (final_gaussian.rotation[0] - initial.rotation[0]).abs()
            + (final_gaussian.rotation[1] - initial.rotation[1]).abs()
            + (final_gaussian.rotation[2] - initial.rotation[2]).abs()
            + (final_gaussian.rotation[3] - initial.rotation[3]).abs();

        assert!(
            rotation_change > 1e-6,
            "rotation did not change: \
             initial={:?}, final={:?}",
            initial.rotation,
            final_gaussian.rotation,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_learns_scale_from_target() -> Result<()> {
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

        initial_gaussian.scale = [-1.3, -1.3, -1.3];

        initial_gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

        let mut target_gaussian = initial_gaussian;

        target_gaussian.scale = [-0.8, -1.3, -1.3];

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

        let views = vec![ColorTrainingView::new(scene, target)];

        let config = ColorTrainingConfig::new(0.0).with_scale_learning_rate(0.1);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let initial = read_first_gaussian(&gpu, &renderer).await?;

        let mut losses = Vec::new();

        for _ in 0..64 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_gaussian = read_first_gaussian(&gpu, &renderer).await?;

        println!("scale-only losses: {losses:?}");

        println!(
            "scale: {:?} -> {:?}, target={:?}",
            initial.scale, final_gaussian.scale, target_gaussian.scale,
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "scale training did not reduce \
             loss: {losses:?}",
        );

        assert!(
            final_gaussian.scale.iter().all(|value| value.is_finite()),
            "scale training produced \
             non-finite values: {:?}",
            final_gaussian.scale,
        );

        let initial_distance = (initial.scale[0] - target_gaussian.scale[0]).abs();

        let final_distance = (final_gaussian.scale[0] - target_gaussian.scale[0]).abs();

        assert!(
            final_distance < initial_distance,
            "scale did not approach target: \
             initial_distance={}, \
             final_distance={}, \
             initial={:?}, final={:?}",
            initial_distance,
            final_distance,
            initial.scale,
            final_gaussian.scale,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_moves_gaussian_toward_target() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        let initial_gaussian = centered_gaussian();

        let initial_position = initial_gaussian.position;

        let target_position = [0.25, 0.0, initial_position[2]];

        let target = single_gaussian_target(size, target_position)?;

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

        let views = vec![ColorTrainingView::new(scene, target)];

        let config = ColorTrainingConfig::new(0.0)
            .with_opacity_learning_rate(0.0)
            .with_position_learning_rate(0.01);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let initial_readback = read_first_position(&gpu, &renderer).await?;

        let mut losses = Vec::new();

        for _ in 0..16 {
            let step = trainer.step(&gpu, &mut renderer).await?;

            losses.push(step.loss);
        }

        let final_position = read_first_position(&gpu, &renderer).await?;

        println!("position-only losses: {losses:?}");

        println!(
            "position: {:?} -> {:?}, target={:?}",
            initial_readback, final_position, target_position,
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "position training did not \
             reduce loss: {losses:?}",
        );

        assert!(
            final_position[0] > initial_readback[0],
            "Gaussian did not move right: \
             initial={}, final={}",
            initial_readback[0],
            final_position[0],
        );

        let initial_distance = (initial_readback[0] - target_position[0]).abs();

        let final_distance = (final_position[0] - target_position[0]).abs();

        assert!(
            final_distance < initial_distance,
            "Gaussian did not approach target: \
             initial_distance={}, \
             final_distance={}",
            initial_distance,
            final_distance,
        );

        assert!(
            final_position[1].abs() < 1e-2,
            "unexpected Y movement: {}",
            final_position[1],
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn trainer_jointly_updates_sh_dc_and_opacity() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let centered_scene = identity_scene(size);

        let shifted_scene = translated_camera_scene(size, 0.65);

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[localized_gaussian()],
                centered_scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let initial_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let initial_opacity_logit = read_first_opacity_logit(&gpu, &renderer).await?;

        assert_eq!(initial_sh_dc, [0.0; 4],);

        assert_eq!(initial_opacity_logit, 0.0,);

        let views = vec![
            ColorTrainingView::new(centered_scene, black_target(size)?),
            ColorTrainingView::new(shifted_scene, black_target(size)?),
        ];

        let config = ColorTrainingConfig::new(0.25).with_opacity_learning_rate(0.25);

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, config)?;

        let mut epochs = Vec::new();

        for epoch_index in 0..4 {
            let epoch = trainer.train_epoch(&gpu, &mut renderer).await?;

            println!(
                "epoch={epoch_index}, \
                 mean_loss={}, \
                 view0_loss={}, \
                 view1_loss={}",
                epoch.mean_loss,
                epoch.view_loss(0).unwrap(),
                epoch.view_loss(1).unwrap(),
            );

            epochs.push(epoch);
        }

        let final_sh_dc = read_first_sh_dc(&gpu, &renderer).await?;

        let final_opacity_logit = read_first_opacity_logit(&gpu, &renderer).await?;

        println!("SH DC: {:?} -> {:?}", initial_sh_dc, final_sh_dc,);

        println!(
            "opacity logit: {} -> {}",
            initial_opacity_logit, final_opacity_logit,
        );

        let first_epoch = epochs.first().unwrap();

        let final_epoch = epochs.last().unwrap();

        assert!(
            final_epoch.mean_loss < first_epoch.mean_loss,
            "joint training did not reduce \
             mean loss: initial={}, final={}",
            first_epoch.mean_loss,
            final_epoch.mean_loss,
        );

        for view_index in 0..2 {
            let initial_view_loss = first_epoch.view_loss(view_index).unwrap();

            let final_view_loss = final_epoch.view_loss(view_index).unwrap();

            assert!(
                final_view_loss < initial_view_loss,
                "view {view_index} loss did not \
                 decrease: initial={}, final={}",
                initial_view_loss,
                final_view_loss,
            );
        }

        for channel in 0..3 {
            assert!(
                final_sh_dc[channel] < initial_sh_dc[channel],
                "SH DC channel {channel} did \
                 not decrease: initial={}, \
                 final={}",
                initial_sh_dc[channel],
                final_sh_dc[channel],
            );
        }

        assert_eq!(final_sh_dc[3], initial_sh_dc[3],);

        assert!(
            final_opacity_logit < initial_opacity_logit,
            "opacity logit did not decrease: \
             initial={}, final={}",
            initial_opacity_logit,
            final_opacity_logit,
        );

        let final_opacity = 1.0 / (1.0 + (-final_opacity_logit).exp());

        assert!(
            final_opacity < 0.5,
            "sigmoid opacity should be below \
             its initial value: \
             opacity={final_opacity}",
        );

        assert_eq!(trainer.completed_steps(), 8,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_uses_each_view_camera() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let centered_scene = identity_scene(size);

        let shifted_scene = translated_camera_scene(size, 0.65);

        let learning_rate = 1e-6_f32;

        let expected_centered_loss =
            first_step_loss(&gpu, size, centered_scene, learning_rate).await?;

        let expected_shifted_loss =
            first_step_loss(&gpu, size, shifted_scene, learning_rate).await?;

        println!(
            "expected centered loss: \
             {expected_centered_loss}"
        );

        println!(
            "expected shifted loss: \
             {expected_shifted_loss}"
        );

        assert!(
            (expected_centered_loss - expected_shifted_loss).abs() > 1e-4,
            "camera movement did not change loss: \
             centered={expected_centered_loss}, \
             shifted={expected_shifted_loss}",
        );

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[localized_gaussian()],
                centered_scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let views = vec![
            ColorTrainingView::new(centered_scene, black_target(size)?),
            ColorTrainingView::new(shifted_scene, black_target(size)?),
        ];

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer =
            ColorTrainer::from_dataset(&gpu, dataset, ColorTrainingConfig::new(learning_rate))?;

        let centered_result = trainer.step(&gpu, &mut renderer).await?;

        let shifted_result = trainer.step(&gpu, &mut renderer).await?;

        println!("multi-view centered loss: {}", centered_result.loss,);

        println!("multi-view shifted loss: {}", shifted_result.loss,);

        assert_eq!(centered_result.view_index, 0,);

        assert_eq!(shifted_result.view_index, 1,);

        let centered_error = (centered_result.loss - expected_centered_loss).abs();

        assert!(
            centered_error <= 1e-5,
            "view 0 did not use its camera: \
             actual={}, expected={}, error={}",
            centered_result.loss,
            expected_centered_loss,
            centered_error,
        );

        let shifted_error = (shifted_result.loss - expected_shifted_loss).abs();

        assert!(
            shifted_error <= 1e-5,
            "view 1 did not use its camera: \
             actual={}, expected={}, error={}",
            shifted_result.loss,
            expected_shifted_loss,
            shifted_error,
        );

        assert_eq!(trainer.completed_steps(), 2,);

        assert_eq!(trainer.next_view_index(), 0,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_cycles_views_and_reduces_l1_loss() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[centered_gaussian()],
                identity_scene(size),
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let first_target = TrainingImage::new(size, vec![0; (size.x * size.y * 4) as usize])?;

        let second_target = TrainingImage::new(size, vec![0; (size.x * size.y * 4) as usize])?;

        let views = vec![
            ColorTrainingView::new(identity_scene(size), first_target),
            ColorTrainingView::new(identity_scene(size), second_target),
        ];

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, ColorTrainingConfig::new(1.0))?;

        assert_eq!(trainer.view_count(), 2);
        assert_eq!(trainer.completed_steps(), 0);
        assert_eq!(trainer.next_view_index(), 0);

        let mut results = Vec::new();

        for expected_step in 0..8_u64 {
            let result = trainer.step(&gpu, &mut renderer).await?;

            assert_eq!(result.step, expected_step,);

            results.push(result);
        }

        let view_indices = results
            .iter()
            .map(|result| result.view_index)
            .collect::<Vec<_>>();

        assert_eq!(view_indices, vec![0, 1, 0, 1, 0, 1, 0, 1],);

        let losses = results.iter().map(|result| result.loss).collect::<Vec<_>>();

        println!("color training results:");

        for result in &results {
            println!(
                "step={}, view={}, loss={}",
                result.step, result.view_index, result.loss,
            );
        }

        // Revisiting a view must observe the shared SH DC updates from earlier steps.

        assert!(
            results[2].loss < results[0].loss,
            "view 0 loss did not decrease: \
             first={}, second={}",
            results[0].loss,
            results[2].loss,
        );

        assert!(
            results[3].loss < results[1].loss,
            "view 1 loss did not decrease: \
             first={}, second={}",
            results[1].loss,
            results[3].loss,
        );

        assert!(
            losses.last().unwrap() < losses.first().unwrap(),
            "overall loss did not decrease: \
             {losses:?}",
        );

        assert_eq!(trainer.completed_steps(), 8,);

        assert_eq!(trainer.next_view_index(), 0,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_epoch_reduces_mean_loss() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let centered_scene = identity_scene(size);

        let shifted_scene = translated_camera_scene(size, 0.65);

        let capacity = TileRenderer::practical_capacity(1)?;

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[localized_gaussian()],
                centered_scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                capacity,
            )?,
        )?;

        let views = vec![
            ColorTrainingView::new(centered_scene, black_target(size)?),
            ColorTrainingView::new(shifted_scene, black_target(size)?),
        ];

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, ColorTrainingConfig::new(1.0))?;

        let mut epochs = Vec::new();

        for expected_epoch in 0..4_u64 {
            let epoch = trainer.train_epoch(&gpu, &mut renderer).await?;

            assert_eq!(epoch.first_step, expected_epoch * 2,);

            assert_eq!(epoch.steps.len(), 2,);

            assert_eq!(epoch.steps[0].view_index, 0,);

            assert_eq!(epoch.steps[1].view_index, 1,);

            let expected_mean = (epoch.steps[0].loss + epoch.steps[1].loss) / 2.0;

            assert!(
                (epoch.mean_loss - expected_mean).abs() <= 1e-6,
                "mean loss mismatch: \
                 actual={}, expected={}",
                epoch.mean_loss,
                expected_mean,
            );

            println!(
                "epoch={}, mean_loss={}, \
                 view0_loss={}, view1_loss={}",
                expected_epoch,
                epoch.mean_loss,
                epoch.view_loss(0).unwrap(),
                epoch.view_loss(1).unwrap(),
            );

            epochs.push(epoch);
        }

        let initial_mean_loss = epochs.first().unwrap().mean_loss;

        let final_mean_loss = epochs.last().unwrap().mean_loss;

        assert!(
            final_mean_loss < initial_mean_loss,
            "epoch training did not reduce \
             mean loss: initial={}, final={}",
            initial_mean_loss,
            final_mean_loss,
        );

        assert_eq!(trainer.completed_steps(), 8,);

        assert_eq!(trainer.next_view_index(), 0,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn color_trainer_epoch_continues_round_robin() -> Result<()> {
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

        let views = vec![
            ColorTrainingView::new(scene, black_target(size)?),
            ColorTrainingView::new(scene, black_target(size)?),
            ColorTrainingView::new(scene, black_target(size)?),
        ];

        let dataset = ColorTrainingDataset::new(views)?;

        let mut trainer = ColorTrainer::from_dataset(&gpu, dataset, ColorTrainingConfig::new(1.0))?;

        let first = trainer.step(&gpu, &mut renderer).await?;

        assert_eq!(first.view_index, 0);
        assert_eq!(trainer.next_view_index(), 1);

        let epoch = trainer.train_epoch(&gpu, &mut renderer).await?;

        let view_indices = epoch
            .steps
            .iter()
            .map(|step| step.view_index)
            .collect::<Vec<_>>();

        assert_eq!(view_indices, vec![1, 2, 0],);

        assert_eq!(trainer.completed_steps(), 4,);

        assert_eq!(trainer.next_view_index(), 1,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn training_can_skip_loss_readback_without_skipping_optimizer_steps() -> Result<()> {
    pollster::block_on(async {
        use rand::{SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);
        let renderer = TileRenderer::new_3d(
            &gpu,
            &[centered_gaussian()],
            scene,
            size,
            wgpu::TextureFormat::Rgba8Unorm,
            TileRenderer::practical_capacity(1)?,
        )?;
        let mut backend = TrainingBackend::new(&gpu, renderer)?;
        let mut trainer = ColorTrainer::new_single_view(
            &gpu,
            scene,
            black_target(size)?,
            ColorTrainingConfig::new(0.0025),
        )?;
        let mut rng = StdRng::seed_from_u64(42);
        let schedule = TrainingDensificationConfig {
            schedule: DensificationSchedule::default(),
            gradient_threshold: 0.0002,
            percent_dense: 0.01,
            scene_extent: 1.0,
            min_opacity: 0.0,
            split_count: 2,
            opacity_reset_max: 0.01,
        };

        let skipped = trainer
            .step_with_densification_observing_loss(&gpu, &mut backend, schedule, &mut rng, false)
            .await?;
        assert_eq!(skipped.training.loss, None);
        assert_eq!(skipped.training.step, 0);
        assert_eq!(trainer.completed_steps(), 1);

        let observed = trainer
            .step_with_densification_observing_loss(&gpu, &mut backend, schedule, &mut rng, true)
            .await?;
        assert!(observed.training.loss.unwrap().is_finite());
        assert_eq!(observed.training.step, 1);
        assert_eq!(trainer.completed_steps(), 2);
        Ok(())
    })
}
