use super::*;

#[test]
#[ignore = "requires an available native GPU adapter"]
fn densify_and_prune_is_true_noop_when_there_are_no_candidates() -> Result<()> {
    pollster::block_on(async {
        use rand::{Rng, SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [-0.1, 0.0, -2.0];

        gaussian0.scale = [0.05_f32.ln(); 3];

        gaussian0.opacity = logit(0.8);

        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [0.1, 0.0, -2.0];

        gaussian1.scale = [0.2_f32.ln(); 3];

        gaussian1.opacity = logit(0.8);

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 64)?,
            )?,
        )?;

        let stats = [
            GpuDensificationStats {
                gradient_sum: 0.1,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 0.2,
                sample_count: 2,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        let opacity_m: [f32; 2] = [1.0, 2.0];

        let opacity_v: [f32; 2] = [3.0, 4.0];

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        let before = renderer.read_training_state(&gpu).await?;

        let old_max_visible = renderer.renderer.resources.capacity.max_visible;

        let old_max_pairs = renderer.renderer.resources.capacity.max_pairs;

        // A no-op must not sample split children or advance the RNG.
        let mut expected_rng = StdRng::seed_from_u64(42);

        let expected_next_random = expected_rng.random::<f32>();

        let mut rng = StdRng::seed_from_u64(42);

        let result = renderer
            .densify_and_prune(
                &gpu,
                TrainingDensificationConfig {
                    schedule: DensificationSchedule::default(),
                    gradient_threshold: 0.5,
                    percent_dense: 0.01,
                    scene_extent: 10.0,
                    min_opacity: 0.005,
                    split_count: 2,
                    opacity_reset_max: 0.01,
                },
                &mut rng,
            )
            .await?;

        assert!(result.plan.clone_ids.is_empty(),);

        assert!(result.plan.split_ids.is_empty(),);

        assert!(result.plan.prune_ids.is_empty(),);

        assert_eq!(result.previous_count, 2,);

        assert_eq!(result.clone_count, 0,);

        assert_eq!(result.split_parent_count, 0,);

        assert_eq!(result.split_child_count, 0,);

        assert_eq!(result.pruned_count, 0,);

        assert_eq!(result.new_count, 2,);

        assert_eq!(renderer.renderer.gaussian_count, 2,);

        assert_eq!(
            renderer.renderer.resources.capacity.max_visible,
            old_max_visible,
        );

        assert_eq!(
            renderer.renderer.resources.capacity.max_pairs,
            old_max_pairs,
        );

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians[0].position, before.gaussians[0].position,);

        assert_eq!(after.gaussians[1].position, before.gaussians[1].position,);

        assert_eq!(after.gaussians[0].scale, before.gaussians[0].scale,);

        assert_eq!(after.gaussians[1].scale, before.gaussians[1].scale,);

        assert_eq!(after.gaussians[0].opacity, before.gaussians[0].opacity,);

        assert_eq!(after.gaussians[1].opacity, before.gaussians[1].opacity,);

        assert_eq!(after.opacity_adam_first_moment, vec![1.0, 2.0],);

        assert_eq!(after.opacity_adam_second_moment, vec![3.0, 4.0],);

        // Without a population mutation, accumulated observations must survive.
        assert_eq!(
            after.densification_stats[0].gradient_sum,
            stats[0].gradient_sum,
        );

        assert_eq!(
            after.densification_stats[0].sample_count,
            stats[0].sample_count,
        );

        assert_eq!(
            after.densification_stats[1].gradient_sum,
            stats[1].gradient_sum,
        );

        assert_eq!(
            after.densification_stats[1].sample_count,
            stats[1].sample_count,
        );

        let actual_next_random = rng.random::<f32>();

        assert_eq!(actual_next_random, expected_next_random,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn densify_and_prune_applies_all_population_mutations_from_one_snapshot() -> Result<()> {
    pollster::block_on(async {
        use rand::{SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        /*
         * dense threshold:
         *
         * percent_dense * scene_extent
         * = 0.01 * 10
         * = 0.1
         */

        // Clone
        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [0.0, 0.0, -2.0];

        gaussian0.scale = [0.05_f32.ln(); 3];

        gaussian0.opacity = logit(0.8);

        // Split
        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [1.0, 0.0, -2.0];

        gaussian1.scale = [0.2_f32.ln(); 3];

        gaussian1.opacity = logit(0.8);

        // Prune
        let mut gaussian2 = centered_gaussian();

        gaussian2.position = [2.0, 0.0, -2.0];

        gaussian2.scale = [0.05_f32.ln(); 3];

        gaussian2.opacity = logit(0.001);

        // Keep
        let mut gaussian3 = centered_gaussian();

        gaussian3.position = [3.0, 0.0, -2.0];

        gaussian3.scale = [0.05_f32.ln(); 3];

        gaussian3.opacity = logit(0.8);

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1, gaussian2, gaussian3],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(4, 64)?,
            )?,
        )?;

        let stats = [
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 0.0,
                sample_count: 1,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        let opacity_m: [f32; 4] = [10.0, 11.0, 12.0, 13.0];

        let opacity_v: [f32; 4] = [20.0, 21.0, 22.0, 23.0];

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        // Generate expected split children from an independent RNG with the same seed.
        let before = renderer.read_training_state(&gpu).await?;

        let mut expected_rng = StdRng::seed_from_u64(42);

        let expected_children =
            split_gaussian_parameters(&before.gaussians[1], before.sh_dc[1], 2, &mut expected_rng)?;

        let old_max_pairs = renderer.renderer.resources.capacity.max_pairs;

        let mut rng = StdRng::seed_from_u64(42);

        let result = renderer
            .densify_and_prune(
                &gpu,
                TrainingDensificationConfig {
                    schedule: DensificationSchedule::default(),
                    gradient_threshold: 0.5,
                    percent_dense: 0.01,
                    scene_extent: 10.0,
                    min_opacity: 0.005,
                    split_count: 2,
                    opacity_reset_max: 0.01,
                },
                &mut rng,
            )
            .await?;

        assert_eq!(result.plan.clone_ids, vec![0],);

        assert_eq!(result.plan.split_ids, vec![1],);

        assert_eq!(result.plan.prune_ids, vec![2],);

        assert_eq!(result.previous_count, 4,);

        assert_eq!(result.clone_count, 1,);

        assert_eq!(result.split_parent_count, 1,);

        assert_eq!(result.split_child_count, 2,);

        assert_eq!(result.pruned_count, 1,);

        /*
         * 4
         * + 1 clone
         * - 1 split parent
         * + 2 split children
         * - 1 prune
         *
         * = 5
         */
        assert_eq!(result.new_count, 5,);

        assert_eq!(renderer.renderer.gaussian_count, 5,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 5,);

        /*
         * survivors:
         *
         * p0, p3
         */
        assert_eq!(after.gaussians[0].position, before.gaussians[0].position,);

        assert_eq!(after.gaussians[1].position, before.gaussians[3].position,);

        /*
         * clone(p0)
         */
        assert_eq!(after.gaussians[2].position, before.gaussians[0].position,);

        assert_eq!(after.sh_dc[2], before.sh_dc[0],);

        /*
         * split(p1)
         */
        assert_eq!(
            after.gaussians[3].position,
            expected_children.gaussians[0].position,
        );

        assert_eq!(
            after.gaussians[4].position,
            expected_children.gaussians[1].position,
        );

        assert_eq!(after.sh_dc[3], before.sh_dc[1],);

        assert_eq!(after.sh_dc[4], before.sh_dc[1],);

        assert_eq!(
            after.opacity_adam_first_moment,
            vec![10.0, 13.0, 0.0, 0.0, 0.0,],
        );

        assert_eq!(
            after.opacity_adam_second_moment,
            vec![20.0, 23.0, 0.0, 0.0, 0.0,],
        );

        assert!(
            after
                .densification_stats
                .iter()
                .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
        );

        assert_eq!(renderer.renderer.resources.capacity.max_visible, 5,);

        // Pair capacity is independent of population size and must survive replacement.
        assert_eq!(
            renderer.renderer.resources.capacity.max_pairs,
            old_max_pairs,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn opacity_reset_population_continues_training_with_fresh_adam_state() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        fn sigmoid(value: f32) -> f32 {
            if value >= 0.0 {
                1.0 / (1.0 + (-value).exp())
            } else {
                let exp = value.exp();

                exp / (1.0 + exp)
            }
        }

        let mut gaussian = centered_gaussian();

        gaussian.position = [0.0, 0.0, -2.0];

        gaussian.scale = [-1.0, -1.0, -1.0];

        gaussian.opacity = logit(0.8);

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

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&[0.25_f32])?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&[0.5_f32])?;

        let reset_count = renderer.reset_opacity(&gpu, 0.01).await?;

        assert_eq!(reset_count, 1,);

        let after_reset = renderer.read_training_state(&gpu).await?;

        let reset_opacity = sigmoid(after_reset.gaussians[0].opacity);

        assert!(
            (reset_opacity - 0.01).abs() < 1e-6,
            "unexpected reset opacity: \
             {reset_opacity}",
        );

        assert_eq!(after_reset.opacity_adam_first_moment, vec![0.0],);

        assert_eq!(after_reset.opacity_adam_second_moment, vec![0.0],);

        let opacity_before_training = after_reset.gaussians[0].opacity;

        // A black target creates a nonzero opacity gradient without changing color.
        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(0.05);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, black_target(size)?, config)?;

        let step = trainer.step(&gpu, &mut renderer).await?;

        assert!(
            step.loss.is_finite(),
            "training after opacity reset \
             produced non-finite loss: {}",
            step.loss,
        );

        let after_training = renderer.read_training_state(&gpu).await?;

        assert_ne!(
            after_training.gaussians[0].opacity, opacity_before_training,
            "opacity was not updated after reset",
        );

        assert_ne!(
            after_training.opacity_adam_first_moment[0], 0.0,
            "opacity Adam first moment \
             was not updated after reset",
        );

        assert!(
            after_training.opacity_adam_second_moment[0] > 0.0,
            "opacity Adam second moment \
             was not updated after reset",
        );

        assert_eq!(after_training.gaussians.len(), 1,);

        assert_eq!(renderer.renderer.gaussian_count, 1,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn reset_opacity_updates_gpu_state_and_resets_opacity_adam_moments() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        fn sigmoid(value: f32) -> f32 {
            if value >= 0.0 {
                1.0 / (1.0 + (-value).exp())
            } else {
                let exp = value.exp();

                exp / (1.0 + exp)
            }
        }

        let mut gaussian0 = centered_gaussian();

        gaussian0.opacity = logit(0.8);

        let mut gaussian1 = centered_gaussian();

        gaussian1.opacity = logit(0.005);

        let mut gaussian2 = centered_gaussian();

        gaussian2.opacity = logit(0.2);

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1, gaussian2],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(3, 32)?,
            )?,
        )?;

        let opacity_m: [f32; 3] = [1.0, 2.0, 3.0];

        let opacity_v: [f32; 3] = [4.0, 5.0, 6.0];

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        let position_m: [[f32; 4]; 3] = [[10.0; 4], [11.0; 4], [12.0; 4]];

        renderer
            .resources
            .position_adam_first_moment
            .write(&position_m)?;

        let stats = [
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 2,
            },
            GpuDensificationStats {
                gradient_sum: 3.0,
                sample_count: 4,
            },
            GpuDensificationStats {
                gradient_sum: 5.0,
                sample_count: 6,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        let previous_max_visible = renderer.renderer.resources.capacity.max_visible;

        let previous_max_pairs = renderer.renderer.resources.capacity.max_pairs;

        let reset_count = renderer.reset_opacity(&gpu, 0.01).await?;

        assert_eq!(reset_count, 2,);

        assert_eq!(renderer.renderer.gaussian_count, 3,);

        assert_eq!(
            renderer.renderer.resources.capacity.max_visible,
            previous_max_visible,
        );

        assert_eq!(
            renderer.renderer.resources.capacity.max_pairs,
            previous_max_pairs,
        );

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 3,);

        let opacity0 = sigmoid(after.gaussians[0].opacity);

        let opacity1 = sigmoid(after.gaussians[1].opacity);

        let opacity2 = sigmoid(after.gaussians[2].opacity);

        /*
         * 0.8 -> 0.01
         */
        assert!((opacity0 - 0.01).abs() < 1e-6, "{opacity0}",);

        assert!((opacity1 - 0.005).abs() < 1e-6, "{opacity1}",);

        /*
         * 0.2 -> 0.01
         */
        assert!((opacity2 - 0.01).abs() < 1e-6, "{opacity2}",);

        assert_eq!(after.opacity_adam_first_moment, vec![0.0, 0.0, 0.0],);

        assert_eq!(after.opacity_adam_second_moment, vec![0.0, 0.0, 0.0],);

        assert_eq!(after.position_adam_first_moment, position_m,);

        assert_eq!(after.densification_stats, stats,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn split_population_continues_training_with_new_child_adam_state() -> Result<()> {
    pollster::block_on(async {
        use rand::{SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(32, 32);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        /*
         * Gaussian 0:
         * survivor
         */
        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [-0.1, 0.0, -2.0];

        gaussian0.scale = [0.01_f32.ln(); 3];

        gaussian0.opacity = logit(0.8);

        /*
         * Gaussian 1:
         * Split candidate
         *
         * activated scale = 0.02
         *
         * threshold =
         * percent_dense * scene_extent
         * = 0.001 * 10
         * = 0.01
         *
         * 0.02 > 0.01
         */
        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [0.1, 0.0, -2.0];

        gaussian1.scale = [0.02_f32.ln(); 3];

        gaussian1.opacity = logit(0.8);

        gaussian1.rotation = [1.0, 0.0, 0.0, 0.0];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 32)?,
            )?,
        )?;

        let stats = [
            GpuDensificationStats {
                gradient_sum: 0.0,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        // Give the survivor nonzero history to distinguish preserved moments from zero-initialized children.
        let opacity_m: [f32; 2] = [0.25, 1.0];

        let opacity_v: [f32; 2] = [0.5, 2.0];

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        let mut rng = StdRng::seed_from_u64(42);

        let split_result = renderer
            .split_candidates(&gpu, 0.5, 0.001, 10.0, 2, &mut rng)
            .await?;

        assert_eq!(split_result.candidate_ids, vec![1],);

        assert_eq!(split_result.previous_count, 2,);

        assert_eq!(split_result.new_count, 3,);

        let before_training = renderer.read_training_state(&gpu).await?;

        assert_eq!(before_training.gaussians.len(), 3,);

        assert_eq!(before_training.opacity_adam_first_moment[0], 0.25,);

        assert_eq!(before_training.opacity_adam_second_moment[0], 0.5,);

        assert_eq!(before_training.opacity_adam_first_moment[1], 0.0,);

        assert_eq!(before_training.opacity_adam_first_moment[2], 0.0,);

        assert_eq!(before_training.opacity_adam_second_moment[1], 0.0,);

        assert_eq!(before_training.opacity_adam_second_moment[2], 0.0,);

        let child0_opacity_before = before_training.gaussians[1].opacity;

        let child1_opacity_before = before_training.gaussians[2].opacity;

        assert!(
            before_training
                .densification_stats
                .iter()
                .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
        );

        // A black target creates opacity gradients for the newly split visible Gaussians.
        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(0.05);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, black_target(size)?, config)?;

        let step = trainer.step(&gpu, &mut renderer).await?;

        assert!(
            step.loss.is_finite(),
            "training after Split produced \
             non-finite loss: {}",
            step.loss,
        );

        assert_eq!(renderer.renderer.gaussian_count, 3,);

        let after_training = renderer.read_training_state(&gpu).await?;

        assert_eq!(after_training.gaussians.len(), 3,);

        assert_ne!(
            after_training.gaussians[1].opacity, child0_opacity_before,
            "child 0 opacity was not updated",
        );

        assert_ne!(
            after_training.gaussians[2].opacity, child1_opacity_before,
            "child 1 opacity was not updated",
        );

        assert_ne!(
            after_training.opacity_adam_first_moment[1], 0.0,
            "child 0 Adam first moment was not updated",
        );

        assert_ne!(
            after_training.opacity_adam_first_moment[2], 0.0,
            "child 1 Adam first moment was not updated",
        );

        assert!(
            after_training.opacity_adam_second_moment[1] > 0.0,
            "child 0 Adam second moment was not updated",
        );

        assert!(
            after_training.opacity_adam_second_moment[2] > 0.0,
            "child 1 Adam second moment was not updated",
        );

        assert!(
            after_training.densification_stats[1].sample_count > 0,
            "child 0 densification stats were not accumulated",
        );

        assert!(
            after_training.densification_stats[2].sample_count > 0,
            "child 1 densification stats were not accumulated",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn split_candidates_replaces_parent_with_children_on_gpu() -> Result<()> {
    pollster::block_on(async {
        use rand::{SeedableRng, rngs::StdRng};

        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        /*
         * Gaussian 0:
         * survivor
         */
        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [-0.2, 0.0, -2.0];

        gaussian0.scale = [0.05_f32.ln(); 3];

        /*
         * Gaussian 1:
         * Split candidate
         *
         * activated scale = 0.2
         *
         * dense threshold =
         * 0.01 * 10 = 0.1
         *
         * 0.2 > 0.1
         */
        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [0.2, 0.0, -2.0];

        gaussian1.scale = [0.2_f32.ln(); 3];

        gaussian1.rotation = [1.0, 0.0, 0.0, 0.0];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 32)?,
            )?,
        )?;

        let stats = [
            GpuDensificationStats {
                gradient_sum: 0.1,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        let before = renderer.read_training_state(&gpu).await?;

        let mut expected_rng = StdRng::seed_from_u64(42);

        let expected_children =
            split_gaussian_parameters(&before.gaussians[1], before.sh_dc[1], 2, &mut expected_rng)?;

        let mut rng = StdRng::seed_from_u64(42);

        let result = renderer
            .split_candidates(&gpu, 0.5, 0.01, 10.0, 2, &mut rng)
            .await?;

        assert_eq!(result.candidate_ids, vec![1],);

        assert_eq!(result.previous_count, 2,);

        assert_eq!(result.split_parent_count, 1,);

        assert_eq!(result.child_count, 2,);

        /*
         * 2 - 1 + 2 = 3
         */
        assert_eq!(result.new_count, 3,);

        assert_eq!(renderer.renderer.gaussian_count, 3,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 3,);

        assert_eq!(after.gaussians[0].position, gaussian0.position,);

        assert_eq!(
            after.gaussians[1].position,
            expected_children.gaussians[0].position,
        );

        assert_eq!(
            after.gaussians[2].position,
            expected_children.gaussians[1].position,
        );

        assert_eq!(
            after.gaussians[1].scale,
            expected_children.gaussians[0].scale,
        );

        assert_eq!(
            after.gaussians[2].scale,
            expected_children.gaussians[1].scale,
        );

        assert_eq!(after.sh_dc[1], before.sh_dc[1],);

        assert_eq!(after.sh_dc[2], before.sh_dc[1],);

        assert_eq!(after.opacity_adam_first_moment[1], 0.0,);

        assert_eq!(after.opacity_adam_first_moment[2], 0.0,);

        assert_eq!(after.position_adam_first_moment[1], [0.0; 4],);

        assert_eq!(after.position_adam_first_moment[2], [0.0; 4],);

        assert!(
            after
                .densification_stats
                .iter()
                .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
        );

        assert_eq!(renderer.renderer.resources.capacity.max_visible, 3,);

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 32,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn pruned_population_continues_training_with_preserved_adam_state() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        /*
         * Gaussian 0:
         *   low opacity -> prune
         *
         * Gaussian 1:
         *   survivor
         */
        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [-0.15, 0.0, -2.0];

        gaussian0.opacity = logit(0.001);

        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [0.0, 0.0, -2.0];

        gaussian1.opacity = logit(0.8);

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 16)?,
            )?,
        )?;

        // Use explicit f32 moments to match the GPU buffer ABI.
        let opacity_m: [f32; 2] = [10.0, 0.25];

        let opacity_v: [f32; 2] = [20.0, 0.5];

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        let prune_result = renderer.prune_candidates(&gpu, 0.005).await?;

        assert_eq!(prune_result.candidate_ids, vec![0],);

        assert_eq!(prune_result.previous_count, 2,);

        assert_eq!(prune_result.new_count, 1,);

        let before_training = renderer.read_training_state(&gpu).await?;

        assert_eq!(before_training.gaussians.len(), 1,);

        assert_eq!(before_training.gaussians[0].position, gaussian1.position,);

        assert_eq!(before_training.opacity_adam_first_moment[0], 0.25,);

        assert_eq!(before_training.opacity_adam_second_moment[0], 0.5,);

        assert_eq!(before_training.densification_stats[0].gradient_sum, 0.0,);

        assert_eq!(before_training.densification_stats[0].sample_count, 0,);

        let opacity_before = before_training.gaussians[0].opacity;

        let adam_m_before = before_training.opacity_adam_first_moment[0];

        let adam_v_before = before_training.opacity_adam_second_moment[0];

        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(0.05);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, black_target(size)?, config)?;

        let step = trainer.step(&gpu, &mut renderer).await?;

        assert!(
            step.loss.is_finite(),
            "training after Prune produced \
             non-finite loss: {}",
            step.loss,
        );

        assert_eq!(renderer.renderer.gaussian_count, 1,);

        let after_training = renderer.read_training_state(&gpu).await?;

        assert_eq!(after_training.gaussians.len(), 1,);

        assert_ne!(
            after_training.gaussians[0].opacity, opacity_before,
            "survivor opacity was not updated",
        );

        assert_ne!(
            after_training.opacity_adam_first_moment[0], adam_m_before,
            "survivor Adam first moment \
             was not updated",
        );

        assert_ne!(
            after_training.opacity_adam_second_moment[0], adam_v_before,
            "survivor Adam second moment \
             was not updated",
        );

        assert!(
            after_training.densification_stats[0].sample_count > 0,
            "densification stats were not \
             accumulated after pruning",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn prune_candidates_rejects_removing_entire_population_without_mutating_renderer() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.opacity = -20.0;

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

        let result = renderer.prune_candidates(&gpu, 0.005).await;

        assert!(result.is_err());

        // Reject total pruning before replacing buffers, leaving the original population intact.
        assert_eq!(renderer.renderer.gaussian_count, 1,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 1,);

        assert_eq!(after.gaussians[0].opacity, gaussian.opacity,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn prune_candidates_removes_low_opacity_gaussians_and_preserves_survivor_state() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        fn logit(probability: f32) -> f32 {
            (probability / (1.0 - probability)).ln()
        }

        let mut gaussian0 = centered_gaussian();

        gaussian0.position = [-0.2, 0.0, -2.0];

        gaussian0.opacity = logit(0.001);

        let mut gaussian1 = centered_gaussian();

        gaussian1.position = [0.0, 0.0, -2.0];

        gaussian1.opacity = logit(0.8);

        let mut gaussian2 = centered_gaussian();

        gaussian2.position = [0.2, 0.0, -2.0];

        gaussian2.opacity = logit(0.004);

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1, gaussian2],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(3, 32)?,
            )?,
        )?;

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&[10.0_f32, 11.0, 12.0])?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&[20.0_f32, 21.0, 22.0])?;

        renderer.resources.position_adam_first_moment.write(&[
            [30.0_f32; 4],
            [31.0; 4],
            [32.0; 4],
        ])?;

        // Nonzero observations make it possible to detect whether pruning resets them.
        renderer.resources.densification_stats.write(&[
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 2,
            },
            GpuDensificationStats {
                gradient_sum: 3.0,
                sample_count: 4,
            },
            GpuDensificationStats {
                gradient_sum: 5.0,
                sample_count: 6,
            },
        ])?;

        let result = renderer.prune_candidates(&gpu, 0.005).await?;

        assert_eq!(result.candidate_ids, vec![0, 2],);

        assert_eq!(result.previous_count, 3,);

        assert_eq!(result.pruned_count, 2,);

        assert_eq!(result.new_count, 1,);

        assert_eq!(renderer.renderer.gaussian_count, 1,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 1,);

        assert_eq!(after.gaussians[0].position, gaussian1.position,);

        assert_eq!(after.gaussians[0].opacity, gaussian1.opacity,);

        assert_eq!(after.opacity_adam_first_moment, vec![11.0],);

        assert_eq!(after.opacity_adam_second_moment, vec![21.0],);

        assert_eq!(after.position_adam_first_moment, vec![[31.0; 4]],);

        assert_eq!(after.densification_stats.len(), 1,);

        assert_eq!(after.densification_stats[0].gradient_sum, 0.0,);

        assert_eq!(after.densification_stats[0].sample_count, 0,);

        assert_eq!(renderer.renderer.resources.capacity.max_visible, 1,);

        // Population changes must not resize the independent pair capacity.
        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 32,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn clone_densification_candidates_is_noop_without_candidates() -> Result<()> {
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
                TileRenderer::practical_capacity(1)?,
            )?,
        )?;

        let stats = [GpuDensificationStats {
            gradient_sum: 0.0,
            sample_count: 1,
        }];

        renderer.resources.densification_stats.write(&stats)?;

        let result = renderer
            .clone_densification_candidates(&gpu, 0.5, 0.01, 10.0)
            .await?;

        assert!(result.candidate_ids.is_empty());

        assert_eq!(result.previous_count, 1,);

        assert_eq!(result.new_count, 1,);

        assert_eq!(renderer.renderer.gaussian_count, 1,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn clone_densification_candidates_clones_selected_gaussians() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);

        let scene = identity_scene(size);

        // exp(-4) is approximately 0.018, below the clone size threshold 0.01 * 10 = 0.1.
        let mut gaussian0 = centered_gaussian();

        gaussian0.scale = [-4.0, -4.0, -4.0];

        gaussian0.position = [-0.1, 0.0, -2.0];

        let mut gaussian1 = gaussian0;

        gaussian1.position = [0.1, 0.0, -2.0];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &[gaussian0, gaussian1],
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 16)?,
            )?,
        )?;

        /*
         * Gaussian 0:
         *
         * average gradient
         * = 1.0 / 1
         * = 1.0
         *
         * Gaussian 1:
         *
         * average gradient
         * = 0.1 / 1
         * = 0.1
         */
        let stats = [
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 1,
            },
            GpuDensificationStats {
                gradient_sum: 0.1,
                sample_count: 1,
            },
        ];

        renderer.resources.densification_stats.write(&stats)?;

        let result = renderer
            .clone_densification_candidates(&gpu, 0.5, 0.01, 10.0)
            .await?;

        assert_eq!(result.candidate_ids, vec![0],);

        assert_eq!(result.previous_count, 2,);

        assert_eq!(result.cloned_count, 1,);

        assert_eq!(result.new_count, 3,);

        assert_eq!(renderer.renderer.gaussian_count, 3,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 3,);

        assert_eq!(after.gaussians[0].position, gaussian0.position,);

        assert_eq!(after.gaussians[1].position, gaussian1.position,);

        assert_eq!(after.gaussians[2].position, gaussian0.position,);

        assert!(
            after
                .densification_stats
                .iter()
                .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
        );

        assert_eq!(after.opacity_adam_first_moment[2], 0.0,);

        assert_eq!(after.position_adam_first_moment[2], [0.0; 4],);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn cloned_population_continues_training_with_adam() -> Result<()> {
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

        let state = renderer.read_training_state(&gpu).await?;

        let cloned = build_cloned_training_state(state.as_ref(), &[0])?;

        renderer.replace_population(&gpu, &cloned)?;

        assert_eq!(renderer.renderer.gaussian_count, 2,);

        let before = renderer.read_training_state(&gpu).await?;

        assert_eq!(before.opacity_adam_first_moment[1], 0.0,);

        assert_eq!(before.opacity_adam_second_moment[1], 0.0,);

        // The centered Gaussian is not black, so a black target produces opacity gradients.
        let config = ColorTrainingConfig::new(0.0).with_opacity_learning_rate(0.05);

        let mut trainer = ColorTrainer::new_single_view(&gpu, scene, black_target(size)?, config)?;

        let step = trainer.step(&gpu, &mut renderer).await?;

        assert!(
            step.loss.is_finite(),
            "training after Clone produced \
             non-finite loss: {}",
            step.loss,
        );

        assert_eq!(renderer.renderer.gaussian_count, 2,);

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians.len(), 2,);

        // Updating clone moments proves the rebuilt bind groups reference the new optimizer buffers.
        assert_ne!(
            after.opacity_adam_first_moment[1], 0.0,
            "cloned Gaussian first moment \
             was not updated",
        );

        assert!(
            after.opacity_adam_second_moment[1] > 0.0,
            "cloned Gaussian second moment \
             was not updated: {}",
            after.opacity_adam_second_moment[1],
        );

        assert_ne!(after.opacity_adam_first_moment[0], 0.0,);

        assert!(after.opacity_adam_second_moment[0] > 0.0,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn replaced_population_runs_forward_with_cloned_gaussian() -> Result<()> {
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

        let state = renderer.read_training_state(&gpu).await?;

        let cloned = build_cloned_training_state(state.as_ref(), &[0])?;

        assert_eq!(cloned.gaussians.len(), 2,);

        renderer.replace_population(&gpu, &cloned)?;

        assert_eq!(renderer.renderer.gaussian_count, 2,);

        assert_eq!(renderer.renderer.resources.capacity.max_visible, 2,);

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 8,);

        let uploaded = renderer.read_training_state(&gpu).await?;

        assert_eq!(uploaded.gaussians, cloned.gaussians,);

        assert_eq!(uploaded.sh_dc, cloned.sh_dc,);

        assert_eq!(uploaded.color_adam_first_moment[1], [0.0; 4],);

        assert_eq!(uploaded.opacity_adam_first_moment[1], 0.0,);

        assert_eq!(uploaded.position_adam_first_moment[1], [0.0; 4],);

        // This low-level test must update the scene count explicitly; render and training normally do so.
        let mut scene_after = scene;

        scene_after.gaussian_count = 2;

        scene_after.screen_size = [size.x, size.y];

        renderer.renderer.resources.update_scene(&scene_after)?;

        let total_pairs = run_forward_and_read_total_pairs(&gpu, &renderer).await?;

        assert_eq!(total_pairs.visible_count, 2,);

        // A 16x16 image is one tile, so each visible Gaussian produces one pair.
        assert_eq!(total_pairs.raw_total_pairs, 2,);

        assert_eq!(total_pairs.sort_pair_count, 2,);

        assert_eq!(total_pairs.overflow, 0,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn replacing_population_resizes_gaussian_resources_and_preserves_state() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let gaussians = [centered_gaussian(), centered_gaussian()];

        let mut renderer = TrainingBackend::new(
            &gpu,
            TileRenderer::new_3d(
                &gpu,
                &gaussians,
                scene,
                size,
                wgpu::TextureFormat::Rgba8Unorm,
                TileRendererCapacity::new(2, 64)?,
            )?,
        )?;

        let mut state = renderer.read_training_state(&gpu).await?;

        state.color_adam_first_moment[0] = [1.0, 2.0, 3.0, 4.0];

        state.opacity_adam_first_moment[1] = 5.0;

        let cloned = build_cloned_training_state(state.as_ref(), &[1])?;

        assert_eq!(cloned.gaussians.len(), 3,);

        renderer.replace_population(&gpu, &cloned)?;

        assert_eq!(renderer.renderer.resources.capacity.max_visible, 3,);

        assert_eq!(renderer.renderer.resources.capacity.max_pairs, 64,);

        assert_eq!(
            renderer.renderer.resources.gaussians.size(),
            (size_of::<Gaussian3d>() * 3) as u64,
        );

        assert_eq!(
            renderer.renderer.resources.preprocess_outputs.size(),
            (size_of::<PreprocessOutput>() * 3) as u64,
        );

        assert_eq!(
            renderer.renderer.resources.offsets0.size(),
            (size_of::<u32>() * 3) as u64,
        );

        renderer.renderer.gaussian_count = 3;

        let after = renderer.read_training_state(&gpu).await?;

        assert_eq!(after.gaussians, cloned.gaussians,);

        assert_eq!(after.sh_dc, cloned.sh_dc,);

        assert_eq!(
            after.color_adam_first_moment,
            cloned.color_adam_first_moment,
        );

        assert_eq!(
            after.opacity_adam_first_moment,
            cloned.opacity_adam_first_moment,
        );

        assert_eq!(
            after.position_adam_first_moment,
            cloned.position_adam_first_moment,
        );

        assert_eq!(
            after.scale_adam_first_moment,
            cloned.scale_adam_first_moment,
        );

        assert_eq!(
            after.rotation_adam_first_moment,
            cloned.rotation_adam_first_moment,
        );

        assert_eq!(after.densification_stats.len(), 3,);

        assert!(
            after
                .densification_stats
                .iter()
                .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn reads_current_training_state_from_gpu() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        gaussian.position = [1.0, 2.0, -3.0];

        let renderer = TrainingBackend::new(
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

        let sh_dc = [[1.0, 2.0, 3.0, 0.0]];

        let color_m = [[1.0, 2.0, 3.0, 4.0]];
        let color_v = [[5.0, 6.0, 7.0, 8.0]];

        let opacity_m = [9.0_f32];
        let opacity_v = [10.0_f32];

        let position_m = [[11.0, 12.0, 13.0, 14.0]];
        let position_v = [[15.0, 16.0, 17.0, 18.0]];

        let scale_m = [[19.0, 20.0, 21.0, 22.0]];
        let scale_v = [[23.0, 24.0, 25.0, 26.0]];

        let rotation_m = [[27.0, 28.0, 29.0, 30.0]];
        let rotation_v = [[31.0, 32.0, 33.0, 34.0]];

        let stats = [GpuDensificationStats {
            gradient_sum: 35.0,
            sample_count: 36,
        }];

        renderer.renderer.resources.sh_dc.write(&sh_dc)?;

        renderer.resources.color_adam_first_moment.write(&color_m)?;

        renderer
            .resources
            .color_adam_second_moment
            .write(&color_v)?;

        renderer
            .resources
            .opacity_adam_first_moment
            .write(&opacity_m)?;

        renderer
            .resources
            .opacity_adam_second_moment
            .write(&opacity_v)?;

        renderer
            .resources
            .position_adam_first_moment
            .write(&position_m)?;

        renderer
            .resources
            .position_adam_second_moment
            .write(&position_v)?;

        renderer.resources.scale_adam_first_moment.write(&scale_m)?;

        renderer
            .resources
            .scale_adam_second_moment
            .write(&scale_v)?;

        renderer
            .resources
            .rotation_adam_first_moment
            .write(&rotation_m)?;

        renderer
            .resources
            .rotation_adam_second_moment
            .write(&rotation_v)?;

        renderer.resources.densification_stats.write(&stats)?;

        let state = renderer.read_training_state(&gpu).await?;

        assert_eq!(state.gaussians.len(), 1);
        assert_eq!(state.gaussians[0].position, gaussian.position,);

        assert_eq!(state.sh_dc, sh_dc);

        assert_eq!(state.color_adam_first_moment, color_m,);
        assert_eq!(state.color_adam_second_moment, color_v,);

        assert_eq!(state.opacity_adam_first_moment, opacity_m,);
        assert_eq!(state.opacity_adam_second_moment, opacity_v,);

        assert_eq!(state.position_adam_first_moment, position_m,);
        assert_eq!(state.position_adam_second_moment, position_v,);

        assert_eq!(state.scale_adam_first_moment, scale_m,);
        assert_eq!(state.scale_adam_second_moment, scale_v,);

        assert_eq!(state.rotation_adam_first_moment, rotation_m,);
        assert_eq!(state.rotation_adam_second_moment, rotation_v,);

        assert_eq!(state.densification_stats[0].gradient_sum, 35.0,);
        assert_eq!(state.densification_stats[0].sample_count, 36,);

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn densification_stats_ignore_invisible_gaussian() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        let size = UVec2::new(16, 16);
        let scene = identity_scene(size);

        let mut gaussian = centered_gaussian();

        // With an identity view, forward is -Z; a Gaussian at z = +2 must be culled.
        gaussian.position = [0.0, 0.0, 2.0];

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

        let step = run_densification_stats_step(&gpu, &renderer, scene, &target).await?;

        println!(
            "invisible densification: \
             visible_count={}, \
             uv_gradient={:?}, \
             stats={:?}",
            step.visible_count, step.uv_gradient, step.stats,
        );

        assert_eq!(
            step.visible_count, 0,
            "Gaussian behind camera was unexpectedly visible",
        );

        assert_eq!(
            step.stats.sample_count, 0,
            "invisible Gaussian contributed \
             a densification sample",
        );

        assert_eq!(
            step.stats.gradient_sum, 0.0,
            "invisible Gaussian contributed \
             to densification gradient sum",
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn densification_stats_scales_uv_gradient_by_screen_size() -> Result<()> {
    pollster::block_on(async {
        let gpu = GpuContext::new_headless_with_descriptor(GpuContextDescriptor {
            required_features: wgpu::Features::empty() | wgpu::Features::SUBGROUP,
            ..Default::default()
        })
        .await?;

        // A nonsquare image distinguishes the width/2 and height/2 gradient factors.
        let size = UVec2::new(16, 32);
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

        // Offset the target in both axes to produce nonzero UV derivatives.
        let target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 12)?)?;

        let result = run_densification_stats_step(&gpu, &renderer, scene, &target).await?;

        let uv_gradient = result.uv_gradient;

        assert!(
            uv_gradient[0].abs() > 1e-8,
            "X UV gradient is zero: {uv_gradient:?}",
        );

        assert!(
            uv_gradient[1].abs() > 1e-8,
            "Y UV gradient is zero: {uv_gradient:?}",
        );

        // Convert to NDC derivatives: dL/dndc.x = dL/dpixel.x * W/2, and similarly with H/2 for y.
        let expected_gradient = [
            uv_gradient[0] * size.x as f32 * 0.5,
            uv_gradient[1] * size.y as f32 * 0.5,
        ];

        let expected_norm = (expected_gradient[0] * expected_gradient[0]
            + expected_gradient[1] * expected_gradient[1])
            .sqrt();

        println!(
            "uv_gradient={:?}, \
             screen_scale=[{}, {}], \
             densification_gradient={:?}, \
             expected_norm={}, \
             stats={:?}",
            uv_gradient,
            size.x as f32 * 0.5,
            size.y as f32 * 0.5,
            expected_gradient,
            expected_norm,
            result.stats,
        );

        assert_eq!(result.stats.sample_count, 1,);

        let error = (result.stats.gradient_sum - expected_norm).abs();

        assert!(
            error <= 1e-6,
            "densification gradient mismatch: \
             actual={}, expected={}, error={}",
            result.stats.gradient_sum,
            expected_norm,
            error,
        );

        Ok(())
    })
}

#[test]
#[ignore = "requires an available native GPU adapter"]
fn densification_stats_accumulate_visible_uv_gradient() -> Result<()> {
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

        let target = GpuColorTarget::new(&gpu, &single_white_pixel_target(size, 11, 4)?)?;

        let step1 = run_densification_stats_step(&gpu, &renderer, scene, &target).await?;

        // Accumulate the norm only after converting pixel-space derivatives to normalized screen space.
        let densification_gradient1 = [
            step1.uv_gradient[0] * size.x as f32 * 0.5,
            step1.uv_gradient[1] * size.y as f32 * 0.5,
        ];

        let gradient_norm1 = (densification_gradient1[0] * densification_gradient1[0]
            + densification_gradient1[1] * densification_gradient1[1])
            .sqrt();

        println!(
            "densification step 1: \
             uv_gradient={:?}, \
             densification_gradient={:?}, \
             norm={}, \
             stats={:?}",
            step1.uv_gradient, densification_gradient1, gradient_norm1, step1.stats,
        );

        assert!(
            gradient_norm1 > 1e-8,
            "UV gradient is zero: {:?}",
            step1.uv_gradient,
        );

        assert_eq!(
            step1.stats.sample_count, 1,
            "visible Gaussian should have \
             one densification sample",
        );

        let step1_error = (step1.stats.gradient_sum - gradient_norm1).abs();

        assert!(
            step1_error <= 1e-6,
            "step 1 gradient sum mismatch: \
             actual={}, expected={}, error={}",
            step1.stats.gradient_sum,
            gradient_norm1,
            step1_error,
        );

        // Reuse the backend so persistent TrainingResources statistics must retain the first step's observations.
        let step2 = run_densification_stats_step(&gpu, &renderer, scene, &target).await?;

        let densification_gradient2 = [
            step2.uv_gradient[0] * size.x as f32 * 0.5,
            step2.uv_gradient[1] * size.y as f32 * 0.5,
        ];

        let gradient_norm2 = (densification_gradient2[0] * densification_gradient2[0]
            + densification_gradient2[1] * densification_gradient2[1])
            .sqrt();

        println!(
            "densification step 2: \
             uv_gradient={:?}, \
             densification_gradient={:?}, \
             norm={}, \
             stats={:?}",
            step2.uv_gradient, densification_gradient2, gradient_norm2, step2.stats,
        );

        assert!(
            gradient_norm2 > 1e-8,
            "step 2 UV gradient is zero: {:?}",
            step2.uv_gradient,
        );

        assert_eq!(
            step2.stats.sample_count, 2,
            "densification sample count \
             did not accumulate",
        );

        let expected_gradient_sum = gradient_norm1 + gradient_norm2;

        let step2_error = (step2.stats.gradient_sum - expected_gradient_sum).abs();

        assert!(
            step2_error <= 1e-6,
            "step 2 gradient sum mismatch: \
             actual={}, expected={}, error={}",
            step2.stats.gradient_sum,
            expected_gradient_sum,
            step2_error,
        );

        Ok(())
    })
}
