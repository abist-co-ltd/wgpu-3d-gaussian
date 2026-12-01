use super::*;

#[test]
fn densification_gradient_is_average_of_samples() {
    let stats = GpuDensificationStats {
        gradient_sum: 0.9,
        sample_count: 3,
    };

    let actual = average_densification_gradient(stats);

    assert!((actual - 0.3).abs() <= 1e-6, "actual={actual}",);
}

#[test]
fn densification_gradient_is_zero_without_samples() {
    let stats = GpuDensificationStats {
        gradient_sum: 0.0,
        sample_count: 0,
    };

    assert_eq!(average_densification_gradient(stats), 0.0,);
}

#[test]
fn small_gaussian_with_large_gradient_is_clone_candidate() {
    let gaussian = Gaussian3d {
        scale: [0.005_f32.ln(), 0.004_f32.ln(), 0.003_f32.ln()],
        ..Default::default()
    };

    /*
     * actual scale = 0.005
     */

    let stats = GpuDensificationStats {
        gradient_sum: 0.0006,
        sample_count: 2,
    };

    /*
     * average gradient = 0.0003
     *
     * scale threshold:
     * 0.01 * 1.0 = 0.01
     *
     * max scale:
     * 0.005 <= 0.01
     */
    assert!(is_clone_candidate(&gaussian, stats, 0.0002, 0.01, 1.0,));
}

#[test]
fn small_gaussian_with_small_gradient_is_not_clone_candidate() {
    let gaussian = Gaussian3d {
        scale: [0.005_f32.ln(), 0.004_f32.ln(), 0.003_f32.ln()],
        ..Default::default()
    };

    let stats = GpuDensificationStats {
        gradient_sum: 0.0002,
        sample_count: 2,
    };

    /*
     * average = 0.0001
     * threshold = 0.0002
     */
    assert!(!is_clone_candidate(&gaussian, stats, 0.0002, 0.01, 1.0,));
}

#[test]
fn large_gaussian_with_large_gradient_is_not_clone_candidate() {
    let gaussian = Gaussian3d {
        scale: [0.020_f32.ln(), 0.005_f32.ln(), 0.005_f32.ln()],
        ..Default::default()
    };

    // The actual scale 0.02 exceeds the 0.01 * 1.0 threshold, so this is a split candidate.

    let stats = GpuDensificationStats {
        gradient_sum: 0.0006,
        sample_count: 2,
    };

    assert!(!is_clone_candidate(&gaussian, stats, 0.0002, 0.01, 1.0,));
}

#[test]
fn gaussian_without_samples_is_not_clone_candidate() {
    let gaussian = Gaussian3d {
        scale: [0.005_f32.ln(), 0.005_f32.ln(), 0.005_f32.ln()],
        ..Default::default()
    };

    let stats = GpuDensificationStats::default();

    assert!(!is_clone_candidate(&gaussian, stats, 0.0002, 0.01, 1.0,));
}

#[test]
fn selects_only_clone_candidates() {
    let small_high_gradient = Gaussian3d {
        scale: [0.005_f32.ln(), 0.004_f32.ln(), 0.003_f32.ln()],
        ..Default::default()
    };

    let small_low_gradient = Gaussian3d {
        scale: [0.005_f32.ln(), 0.004_f32.ln(), 0.003_f32.ln()],
        ..Default::default()
    };

    let large_high_gradient = Gaussian3d {
        scale: [0.02_f32.ln(), 0.005_f32.ln(), 0.005_f32.ln()],
        ..Default::default()
    };

    let gaussians = [small_high_gradient, small_low_gradient, large_high_gradient];

    let stats = [
        /*
         * average = 0.0003
         * small
         * → Clone
         */
        GpuDensificationStats {
            gradient_sum: 0.0006,
            sample_count: 2,
        },
        GpuDensificationStats {
            gradient_sum: 0.0002,
            sample_count: 2,
        },
        GpuDensificationStats {
            gradient_sum: 0.0006,
            sample_count: 2,
        },
    ];

    let candidates = select_clone_candidates(&gaussians, &stats, 0.0002, 0.01, 1.0).unwrap();

    assert_eq!(candidates, vec![0]);
}

#[test]
fn clone_candidates_keep_original_gaussian_indices() {
    let small = Gaussian3d {
        scale: [0.005_f32.ln(), 0.005_f32.ln(), 0.005_f32.ln()],
        ..Default::default()
    };

    let gaussians = [small, small, small, small];

    let stats = [
        GpuDensificationStats {
            gradient_sum: 0.0001,
            sample_count: 1,
        },
        GpuDensificationStats {
            gradient_sum: 0.0003,
            sample_count: 1,
        },
        GpuDensificationStats {
            gradient_sum: 0.0,
            sample_count: 0,
        },
        GpuDensificationStats {
            gradient_sum: 0.0005,
            sample_count: 2,
        },
    ];

    let candidates = select_clone_candidates(&gaussians, &stats, 0.0002, 0.01, 1.0).unwrap();

    /*
     * Gaussian 1:
     * average = 0.0003
     *
     * Gaussian 3:
     * average = 0.00025
     */
    assert_eq!(candidates, vec![1, 3],);
}

#[test]
fn clone_candidate_selection_rejects_mismatched_lengths() {
    let gaussians = [Gaussian3d::default(), Gaussian3d::default()];

    let stats = [GpuDensificationStats::default()];

    assert!(select_clone_candidates(&gaussians, &stats, 0.0002, 0.01, 1.0,).is_err());
}

#[test]
fn clone_gaussian_parameters_appends_selected_gaussian() {
    let gaussian0 = Gaussian3d {
        position: [1.0, 2.0, 3.0],
        ..Default::default()
    };

    let mut gaussian1 = Gaussian3d {
        position: [4.0, 5.0, 6.0],
        opacity: 0.7,
        scale: [-1.0, -2.0, -3.0],
        rotation: [0.9, 0.1, 0.2, 0.3],
        ..Default::default()
    };

    gaussian1.sh[0] = 0.25;

    let gaussians = [gaussian0, gaussian1];

    let sh_dc = [[0.1, 0.2, 0.3, 0.0], [0.4, 0.5, 0.6, 0.0]];

    let result = clone_gaussian_parameters(&gaussians, &sh_dc, &[1]).unwrap();

    assert_eq!(result.gaussians.len(), 3);
    assert_eq!(result.sh_dc.len(), 3);

    let parent = &gaussians[1];
    let cloned = &result.gaussians[2];

    assert_eq!(cloned.position, parent.position);
    assert_eq!(cloned.opacity, parent.opacity);
    assert_eq!(cloned.scale, parent.scale);
    assert_eq!(cloned.rotation, parent.rotation);
    assert_eq!(cloned.sh, parent.sh);

    assert_eq!(result.sh_dc[2], sh_dc[1],);
}

#[test]
fn clone_gaussian_parameters_appends_multiple_candidates() {
    let gaussian0 = Gaussian3d {
        position: [1.0, 0.0, 0.0],
        ..Default::default()
    };

    let gaussian1 = Gaussian3d {
        position: [2.0, 0.0, 0.0],
        ..Default::default()
    };

    let gaussian2 = Gaussian3d {
        position: [3.0, 0.0, 0.0],
        ..Default::default()
    };

    let gaussians = [gaussian0, gaussian1, gaussian2];

    let sh_dc = [
        [0.1, 0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0, 0.0],
        [0.3, 0.0, 0.0, 0.0],
    ];

    let result = clone_gaussian_parameters(&gaussians, &sh_dc, &[0, 2]).unwrap();

    assert_eq!(result.gaussians.len(), 5);

    // Expected order: original [0, 1, 2], then clones [0, 2].
    assert_eq!(result.gaussians[3].position, gaussians[0].position,);

    assert_eq!(result.gaussians[4].position, gaussians[2].position,);

    assert_eq!(result.sh_dc[3], sh_dc[0],);

    assert_eq!(result.sh_dc[4], sh_dc[2],);
}

#[test]
fn clone_gaussian_parameters_rejects_invalid_candidate_id() {
    let gaussians = [Gaussian3d::default()];

    let sh_dc = [[0.0; 4]];

    assert!(clone_gaussian_parameters(&gaussians, &sh_dc, &[1],).is_err());
}

#[test]
fn clone_gaussian_parameters_rejects_mismatched_sh_dc_count() {
    let gaussians = [Gaussian3d::default(), Gaussian3d::default()];

    let sh_dc = [[0.0; 4]];

    assert!(clone_gaussian_parameters(&gaussians, &sh_dc, &[],).is_err());
}

#[test]
fn extend_adam_state_preserves_existing_values_and_appends_zeros() {
    let state = [
        [1.0_f32, 2.0, 3.0, 4.0],
        [5.0_f32, 6.0, 7.0, 8.0],
        [9.0_f32, 10.0, 11.0, 12.0],
    ];

    let extended = extend_adam_state_with_zeros(&state, 2).unwrap();

    assert_eq!(
        extended,
        vec![
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [0.0; 4],
            [0.0; 4],
        ],
    );
}

#[test]
fn extend_scalar_adam_state_appends_zeros() {
    let state = [0.25_f32, -0.5_f32];

    let extended = extend_adam_state_with_zeros(&state, 3).unwrap();

    assert_eq!(extended, vec![0.25, -0.5, 0.0, 0.0, 0.0,],);
}

#[test]
fn extend_adam_state_without_clones_keeps_state() {
    let state = [[1.0_f32; 4], [2.0_f32; 4]];

    let extended = extend_adam_state_with_zeros(&state, 0).unwrap();

    assert_eq!(extended, state,);
}

#[test]
fn reset_densification_stats_clears_all_gaussians() {
    let stats = reset_densification_stats(5);

    assert_eq!(stats.len(), 5,);

    for stat in stats {
        assert_eq!(stat.gradient_sum, 0.0,);

        assert_eq!(stat.sample_count, 0,);
    }
}

#[test]
fn reset_densification_stats_supports_empty_population() {
    let stats = reset_densification_stats(0);

    assert!(stats.is_empty());
}

#[test]
fn build_cloned_training_state_clones_parameters_and_resets_new_state() {
    let gaussian0 = Gaussian3d {
        position: [1.0, 2.0, 3.0],
        ..Default::default()
    };

    let gaussian1 = Gaussian3d {
        position: [4.0, 5.0, 6.0],
        ..Default::default()
    };

    let gaussians = [gaussian0, gaussian1];

    let sh_dc = [[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 0.0]];

    let vec4_m1 = [[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]];

    let vec4_m2 = [[10.0, 20.0, 30.0, 40.0], [50.0, 60.0, 70.0, 80.0]];

    let scalar_m1 = [0.25_f32, 0.5];

    let scalar_m2 = [0.75_f32, 1.0];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4_m1,
        color_adam_second_moment: &vec4_m2,

        opacity_adam_first_moment: &scalar_m1,
        opacity_adam_second_moment: &scalar_m2,

        position_adam_first_moment: &vec4_m1,
        position_adam_second_moment: &vec4_m2,

        scale_adam_first_moment: &vec4_m1,
        scale_adam_second_moment: &vec4_m2,

        rotation_adam_first_moment: &vec4_m1,
        rotation_adam_second_moment: &vec4_m2,
    };

    let cloned = build_cloned_training_state(state, &[1]).unwrap();

    /*
     * N=2 → N=3
     */
    assert_eq!(cloned.gaussians.len(), 3,);

    assert_eq!(cloned.gaussians[2].position, gaussian1.position,);

    assert_eq!(cloned.sh_dc[2], sh_dc[1],);

    assert_eq!(cloned.color_adam_first_moment[0], vec4_m1[0],);

    assert_eq!(cloned.color_adam_first_moment[1], vec4_m1[1],);

    assert_eq!(cloned.opacity_adam_first_moment[..2], scalar_m1,);

    assert_eq!(cloned.color_adam_first_moment[2], [0.0; 4],);

    assert_eq!(cloned.color_adam_second_moment[2], [0.0; 4],);

    assert_eq!(cloned.opacity_adam_first_moment[2], 0.0,);

    assert_eq!(cloned.opacity_adam_second_moment[2], 0.0,);

    assert_eq!(cloned.position_adam_first_moment[2], [0.0; 4],);

    assert_eq!(cloned.scale_adam_first_moment[2], [0.0; 4],);

    assert_eq!(cloned.rotation_adam_first_moment[2], [0.0; 4],);

    assert_eq!(cloned.densification_stats.len(), 3,);

    assert!(
        cloned
            .densification_stats
            .iter()
            .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
    );
}

#[test]
fn build_cloned_training_state_rejects_mismatched_state_length() {
    let gaussians = [Gaussian3d::default(); 2];

    let sh_dc = [[0.0; 4]; 2];

    let vec4 = [[0.0; 4]; 2];

    let scalar = [0.0_f32; 2];

    let invalid_position_moment = [[0.0; 4]; 1];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4,
        color_adam_second_moment: &vec4,

        opacity_adam_first_moment: &scalar,
        opacity_adam_second_moment: &scalar,

        position_adam_first_moment: &invalid_position_moment,

        position_adam_second_moment: &vec4,

        scale_adam_first_moment: &vec4,
        scale_adam_second_moment: &vec4,

        rotation_adam_first_moment: &vec4,
        rotation_adam_second_moment: &vec4,
    };

    assert!(build_cloned_training_state(state, &[0],).is_err(),);
}

#[test]
fn prune_candidate_uses_activated_opacity() {
    let gaussian = Gaussian3d {
        opacity: 0.0,
        ..Default::default()
    };

    /*
     * sigmoid(0) = 0.5
     */

    assert!(is_prune_candidate(&gaussian, 0.6,));

    assert!(!is_prune_candidate(&gaussian, 0.4,));
}

#[test]
fn prune_candidate_keeps_opacity_equal_to_threshold() {
    let gaussian = Gaussian3d {
        opacity: 0.0,
        ..Default::default()
    };

    // Pruning uses a strict inequality: sigmoid(0) = 0.5 survives an equal threshold.

    assert!(!is_prune_candidate(&gaussian, 0.5,));
}

#[test]
fn select_prune_candidates_returns_stable_indices() {
    fn logit(probability: f32) -> f32 {
        (probability / (1.0 - probability)).ln()
    }

    let gaussian0 = Gaussian3d {
        opacity: logit(0.001),
        ..Default::default()
    };

    let gaussian1 = Gaussian3d {
        opacity: logit(0.8),
        ..Default::default()
    };

    let gaussian2 = Gaussian3d {
        opacity: logit(0.004),
        ..Default::default()
    };

    let candidate_ids = select_prune_candidates(&[gaussian0, gaussian1, gaussian2], 0.005).unwrap();

    assert_eq!(candidate_ids, vec![0, 2],);
}

#[test]
fn select_prune_candidates_rejects_invalid_threshold() {
    let gaussians = [Gaussian3d::default()];

    assert!(select_prune_candidates(&gaussians, -0.1,).is_err(),);

    assert!(select_prune_candidates(&gaussians, 1.1,).is_err(),);

    assert!(select_prune_candidates(&gaussians, f32::NAN,).is_err(),);
}

#[test]
fn build_pruned_training_state_keeps_survivors_and_their_adam_state() {
    let mut gaussians = [Gaussian3d::default(); 4];

    for (index, gaussian) in gaussians.iter_mut().enumerate() {
        gaussian.position[0] = index as f32;
    }

    let sh_dc = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [2.0, 2.0, 2.0, 0.0],
        [3.0, 3.0, 3.0, 0.0],
    ];

    let vec4_m = [[10.0; 4], [11.0; 4], [12.0; 4], [13.0; 4]];

    let vec4_v = [[20.0; 4], [21.0; 4], [22.0; 4], [23.0; 4]];

    let scalar_m = [30.0, 31.0, 32.0, 33.0];

    let scalar_v = [40.0, 41.0, 42.0, 43.0];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4_m,
        color_adam_second_moment: &vec4_v,

        opacity_adam_first_moment: &scalar_m,
        opacity_adam_second_moment: &scalar_v,

        position_adam_first_moment: &vec4_m,
        position_adam_second_moment: &vec4_v,

        scale_adam_first_moment: &vec4_m,
        scale_adam_second_moment: &vec4_v,

        rotation_adam_first_moment: &vec4_m,
        rotation_adam_second_moment: &vec4_v,
    };

    let pruned = build_pruned_training_state(state, &[1, 3]).unwrap();

    assert_eq!(pruned.gaussians.len(), 2,);

    assert_eq!(pruned.gaussians[0].position[0], 0.0,);

    assert_eq!(pruned.gaussians[1].position[0], 2.0,);

    assert_eq!(pruned.sh_dc, vec![sh_dc[0], sh_dc[2],],);

    assert_eq!(pruned.color_adam_first_moment, vec![vec4_m[0], vec4_m[2],],);

    assert_eq!(
        pruned.opacity_adam_first_moment,
        vec![scalar_m[0], scalar_m[2],],
    );

    assert_eq!(
        pruned.position_adam_second_moment,
        vec![vec4_v[0], vec4_v[2],],
    );

    assert_eq!(pruned.scale_adam_first_moment, vec![vec4_m[0], vec4_m[2],],);

    assert_eq!(
        pruned.rotation_adam_second_moment,
        vec![vec4_v[0], vec4_v[2],],
    );

    assert_eq!(pruned.densification_stats.len(), 2,);

    assert!(
        pruned
            .densification_stats
            .iter()
            .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
    );
}

#[test]
fn build_pruned_training_state_rejects_removing_all_gaussians() {
    let gaussians = [Gaussian3d::default(); 2];

    let sh_dc = [[0.0; 4]; 2];

    let vec4 = [[0.0; 4]; 2];

    let scalar = [0.0_f32; 2];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4,
        color_adam_second_moment: &vec4,

        opacity_adam_first_moment: &scalar,
        opacity_adam_second_moment: &scalar,

        position_adam_first_moment: &vec4,
        position_adam_second_moment: &vec4,

        scale_adam_first_moment: &vec4,
        scale_adam_second_moment: &vec4,

        rotation_adam_first_moment: &vec4,
        rotation_adam_second_moment: &vec4,
    };

    assert!(build_pruned_training_state(state, &[0, 1],).is_err(),);
}

#[test]
fn build_pruned_training_state_rejects_invalid_candidate_ids() {
    assert!(build_prune_mask(3, &[1, 1],).is_err(),);

    assert!(build_prune_mask(3, &[3],).is_err(),);
}

#[test]
fn split_candidate_requires_large_scale() {
    let gaussian = Gaussian3d {
        scale: [0.2_f32.ln(); 3],
        ..Default::default()
    };

    /*
     * activated scale = exp(ln(0.2)) = 0.2
     */

    let stats = GpuDensificationStats {
        gradient_sum: 1.0,
        sample_count: 1,
    };

    assert!(is_split_candidate(&gaussian, stats, 0.5, 0.01, 10.0,));

    /*
     * threshold =
     * 0.01 * 10 = 0.1
     *
     * scale 0.2 > 0.1
     */
}

#[test]
fn split_candidate_rejects_small_gaussian() {
    let gaussian = Gaussian3d {
        scale: [0.05_f32.ln(); 3],
        ..Default::default()
    };

    let stats = GpuDensificationStats {
        gradient_sum: 1.0,
        sample_count: 1,
    };

    assert!(!is_split_candidate(&gaussian, stats, 0.5, 0.01, 10.0,));
}

#[test]
fn split_candidate_requires_high_gradient() {
    let gaussian = Gaussian3d {
        scale: [0.2_f32.ln(); 3],
        ..Default::default()
    };

    let stats = GpuDensificationStats {
        gradient_sum: 0.1,
        sample_count: 1,
    };

    assert!(!is_split_candidate(&gaussian, stats, 0.5, 0.01, 10.0,));
}

#[test]
fn clone_and_split_do_not_overlap_at_scale_boundary() {
    let gaussian = Gaussian3d {
        scale: [0.1_f32.ln(); 3],
        ..Default::default()
    };

    /*
     * threshold =
     * percent_dense * scene_extent
     * = 0.01 * 10
     * = 0.1
     */

    let stats = GpuDensificationStats {
        gradient_sum: 1.0,
        sample_count: 1,
    };

    assert!(is_clone_candidate(&gaussian, stats, 0.5, 0.01, 10.0,));

    assert!(!is_split_candidate(&gaussian, stats, 0.5, 0.01, 10.0,));
}

#[test]
fn select_split_candidates_returns_large_high_gradient_gaussians() {
    let gaussian0 = Gaussian3d {
        scale: [0.2_f32.ln(); 3],
        ..Default::default()
    };

    let gaussian1 = Gaussian3d {
        scale: [0.05_f32.ln(); 3],
        ..Default::default()
    };

    let gaussian2 = Gaussian3d {
        scale: [0.3_f32.ln(); 3],
        ..Default::default()
    };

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
            gradient_sum: 0.1,
            sample_count: 1,
        },
    ];

    let candidate_ids =
        select_split_candidates(&[gaussian0, gaussian1, gaussian2], &stats, 0.5, 0.01, 10.0)
            .unwrap();

    assert_eq!(candidate_ids, vec![0],);
}

#[test]
fn split_gaussian_parameters_offsets_children_in_local_axes() {
    let parent = Gaussian3d {
        position: [1.0, 2.0, 3.0],
        scale: [2.0_f32.ln(), 3.0_f32.ln(), 4.0_f32.ln()],
        rotation: [1.0, 0.0, 0.0, 0.0],
        opacity: 0.7,
        ..Default::default()
    };

    let parent_sh_dc = [0.1, 0.2, 0.3, 0.0];

    // Fixed samples isolate scale and rotation: local offsets are [1*2, 0, 0] and [0, 1*3, 0].
    let result = split_gaussian_parameters_with_samples(
        &parent,
        parent_sh_dc,
        &[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    .unwrap();

    assert_eq!(result.gaussians.len(), 2,);

    assert_eq!(result.sh_dc, vec![parent_sh_dc, parent_sh_dc,],);

    assert_eq!(result.gaussians[0].position, [3.0, 2.0, 3.0],);

    assert_eq!(result.gaussians[1].position, [1.0, 5.0, 3.0],);
}

#[test]
fn split_gaussian_parameters_reduces_child_scale() {
    let parent = Gaussian3d {
        scale: [0.8_f32.ln(), 1.6_f32.ln(), 3.2_f32.ln()],
        ..Default::default()
    };

    let result =
        split_gaussian_parameters_with_samples(&parent, [0.0; 4], &[[0.0; 3], [0.0; 3]]).unwrap();

    let child = result.gaussians[0];

    let activated = [
        child.scale[0].exp(),
        child.scale[1].exp(),
        child.scale[2].exp(),
    ];

    assert!((activated[0] - 0.5).abs() < 1e-6,);

    assert!((activated[1] - 1.0).abs() < 1e-6,);

    assert!((activated[2] - 2.0).abs() < 1e-6,);
}

#[test]
fn split_gaussian_parameters_rotates_sample_into_world_space() {
    let mut parent = Gaussian3d {
        position: [0.0, 0.0, 0.0],
        scale: [0.0, 0.0, 0.0],
        ..Default::default()
    };

    let angle = std::f32::consts::FRAC_PI_2;

    parent.rotation = [(angle * 0.5).cos(), 0.0, 0.0, (angle * 0.5).sin()];

    let result = split_gaussian_parameters_with_samples(
        &parent,
        [0.0; 4],
        &[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    )
    .unwrap();

    let position = result.gaussians[0].position;

    assert!(position[0].abs() < 1e-6, "{position:?}",);

    assert!((position[1] - 1.0).abs() < 1e-6, "{position:?}",);

    assert!(position[2].abs() < 1e-6, "{position:?}",);

    // Children retain the raw parent quaternion; normalization is only for transforming offsets.
    assert_eq!(result.gaussians[0].rotation, parent.rotation,);
}

#[test]
fn split_gaussian_parameters_inherits_parent_parameters() {
    let mut parent = Gaussian3d {
        opacity: -1.5,
        rotation: [0.9, 0.1, 0.2, 0.3],
        ..Default::default()
    };

    parent.sh[10] = 4.0;

    let sh_dc = [1.0, 2.0, 3.0, 0.0];

    let result =
        split_gaussian_parameters_with_samples(&parent, sh_dc, &[[0.0; 3], [0.0; 3]]).unwrap();

    for child in &result.gaussians {
        assert_eq!(child.opacity, parent.opacity,);

        assert_eq!(child.rotation, parent.rotation,);

        assert_eq!(child.sh, parent.sh,);
    }

    assert_eq!(result.sh_dc, vec![sh_dc, sh_dc],);
}

#[test]
fn split_gaussian_parameters_requires_at_least_two_children() {
    let parent = Gaussian3d::default();

    assert!(split_gaussian_parameters_with_samples(&parent, [0.0; 4], &[[0.0; 3]],).is_err(),);
}

#[test]
fn split_gaussian_parameters_is_reproducible_with_fixed_seed() {
    use rand::{SeedableRng, rngs::StdRng};

    let parent = Gaussian3d {
        position: [1.0, 2.0, 3.0],
        scale: [0.5_f32.ln(), 1.0_f32.ln(), 2.0_f32.ln()],
        rotation: [1.0, 0.0, 0.0, 0.0],
        ..Default::default()
    };

    let sh_dc = [0.1, 0.2, 0.3, 0.0];

    let mut rng0 = StdRng::seed_from_u64(42);

    let mut rng1 = StdRng::seed_from_u64(42);

    let result0 = split_gaussian_parameters(&parent, sh_dc, 2, &mut rng0).unwrap();

    let result1 = split_gaussian_parameters(&parent, sh_dc, 2, &mut rng1).unwrap();

    assert_eq!(result0.gaussians.len(), 2,);

    assert_eq!(result0.gaussians, result1.gaussians,);

    assert_eq!(result0.sh_dc, result1.sh_dc,);
}

#[test]
fn split_gaussian_parameters_changes_children_with_different_seed() {
    use rand::{SeedableRng, rngs::StdRng};

    let parent = Gaussian3d {
        scale: [0.0, 0.0, 0.0],
        ..Default::default()
    };

    let mut rng0 = StdRng::seed_from_u64(1);

    let mut rng1 = StdRng::seed_from_u64(2);

    let result0 = split_gaussian_parameters(&parent, [0.0; 4], 2, &mut rng0).unwrap();

    let result1 = split_gaussian_parameters(&parent, [0.0; 4], 2, &mut rng1).unwrap();

    assert_ne!(result0.gaussians[0].position, result1.gaussians[0].position,);
}

#[test]
fn build_split_training_state_replaces_parent_with_children() {
    use rand::{SeedableRng, rngs::StdRng};

    let mut gaussians = [Gaussian3d::default(); 3];

    gaussians[0].position = [-2.0, 0.0, 0.0];

    gaussians[1].position = [1.0, 2.0, 3.0];

    gaussians[1].scale = [0.5_f32.ln(), 1.0_f32.ln(), 2.0_f32.ln()];

    gaussians[1].rotation = [1.0, 0.0, 0.0, 0.0];

    gaussians[2].position = [4.0, 0.0, 0.0];

    let sh_dc = [[0.0; 4], [1.0, 2.0, 3.0, 0.0], [2.0; 4]];

    let color_m: [[f32; 4]; 3] = [[10.0; 4], [11.0; 4], [12.0; 4]];

    let color_v: [[f32; 4]; 3] = [[20.0; 4], [21.0; 4], [22.0; 4]];

    let opacity_m: [f32; 3] = [30.0, 31.0, 32.0];

    let opacity_v: [f32; 3] = [40.0, 41.0, 42.0];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &color_m,

        color_adam_second_moment: &color_v,

        opacity_adam_first_moment: &opacity_m,

        opacity_adam_second_moment: &opacity_v,

        position_adam_first_moment: &color_m,

        position_adam_second_moment: &color_v,

        scale_adam_first_moment: &color_m,

        scale_adam_second_moment: &color_v,

        rotation_adam_first_moment: &color_m,

        rotation_adam_second_moment: &color_v,
    };

    // Generate expected children independently with the same seed.
    let mut expected_rng = StdRng::seed_from_u64(42);

    let expected_children =
        split_gaussian_parameters(&gaussians[1], sh_dc[1], 2, &mut expected_rng).unwrap();

    let mut rng = StdRng::seed_from_u64(42);

    let result = build_split_training_state(state, &[1], 2, &mut rng).unwrap();

    /*
     * 3 - 1 + 2 = 4
     */
    assert_eq!(result.gaussians.len(), 4,);

    assert_eq!(result.gaussians[0].position, gaussians[0].position,);

    assert_eq!(result.gaussians[1].position, gaussians[2].position,);

    assert_eq!(
        result.gaussians[2].position,
        expected_children.gaussians[0].position,
    );

    assert_eq!(
        result.gaussians[3].position,
        expected_children.gaussians[1].position,
    );

    assert_eq!(
        result.gaussians[2].scale,
        expected_children.gaussians[0].scale,
    );

    assert_eq!(
        result.gaussians[3].scale,
        expected_children.gaussians[1].scale,
    );

    assert_eq!(result.sh_dc, vec![sh_dc[0], sh_dc[2], sh_dc[1], sh_dc[1],],);

    assert_eq!(
        result.opacity_adam_first_moment,
        vec![30.0, 32.0, 0.0, 0.0,],
    );

    assert_eq!(
        result.color_adam_first_moment,
        vec![[10.0; 4], [12.0; 4], [0.0; 4], [0.0; 4],],
    );

    assert_eq!(
        result.position_adam_second_moment,
        vec![[20.0; 4], [22.0; 4], [0.0; 4], [0.0; 4],],
    );

    assert_eq!(result.densification_stats.len(), 4,);

    assert!(
        result
            .densification_stats
            .iter()
            .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
    );
}

#[test]
fn build_split_training_state_rejects_invalid_candidate_ids() {
    assert!(build_split_mask(3, &[1, 1],).is_err(),);

    assert!(build_split_mask(3, &[3],).is_err(),);
}

#[test]
fn build_split_training_state_handles_multiple_parents() {
    use rand::{SeedableRng, rngs::StdRng};

    let mut gaussians = [Gaussian3d::default(); 4];

    gaussians[0].position = [0.0, 0.0, 0.0];
    gaussians[0].scale = [0.5_f32.ln(); 3];

    gaussians[1].position = [1.0, 0.0, 0.0];

    gaussians[2].position = [2.0, 0.0, 0.0];
    gaussians[2].scale = [1.0_f32.ln(); 3];

    gaussians[3].position = [3.0, 0.0, 0.0];

    let sh_dc = [
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0, 0.0],
        [2.0, 2.0, 2.0, 0.0],
        [3.0, 3.0, 3.0, 0.0],
    ];

    let vec4_m: [[f32; 4]; 4] = [[10.0; 4], [11.0; 4], [12.0; 4], [13.0; 4]];

    let vec4_v: [[f32; 4]; 4] = [[20.0; 4], [21.0; 4], [22.0; 4], [23.0; 4]];

    let scalar_m: [f32; 4] = [30.0, 31.0, 32.0, 33.0];

    let scalar_v: [f32; 4] = [40.0, 41.0, 42.0, 43.0];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4_m,
        color_adam_second_moment: &vec4_v,

        opacity_adam_first_moment: &scalar_m,
        opacity_adam_second_moment: &scalar_v,

        position_adam_first_moment: &vec4_m,
        position_adam_second_moment: &vec4_v,

        scale_adam_first_moment: &vec4_m,
        scale_adam_second_moment: &vec4_v,

        rotation_adam_first_moment: &vec4_m,
        rotation_adam_second_moment: &vec4_v,
    };

    // Use the same random sequence with candidate order 0, then 2.
    let mut expected_rng = StdRng::seed_from_u64(42);

    let expected_children0 =
        split_gaussian_parameters(&gaussians[0], sh_dc[0], 2, &mut expected_rng).unwrap();

    let expected_children2 =
        split_gaussian_parameters(&gaussians[2], sh_dc[2], 2, &mut expected_rng).unwrap();

    let mut rng = StdRng::seed_from_u64(42);

    let result = build_split_training_state(state, &[0, 2], 2, &mut rng).unwrap();

    /*
     * old = 4
     * split parents = 2
     * survivors = 2
     * children = 2 * 2 = 4
     *
     * new = 6
     */
    assert_eq!(result.gaussians.len(), 6,);

    assert_eq!(result.sh_dc.len(), 6,);

    assert_eq!(result.gaussians[0].position, gaussians[1].position,);

    assert_eq!(result.gaussians[1].position, gaussians[3].position,);

    assert_eq!(
        result.gaussians[2].position,
        expected_children0.gaussians[0].position,
    );

    assert_eq!(
        result.gaussians[3].position,
        expected_children0.gaussians[1].position,
    );

    assert_eq!(
        result.gaussians[4].position,
        expected_children2.gaussians[0].position,
    );

    assert_eq!(
        result.gaussians[5].position,
        expected_children2.gaussians[1].position,
    );

    assert_eq!(
        result.sh_dc,
        vec![sh_dc[1], sh_dc[3], sh_dc[0], sh_dc[0], sh_dc[2], sh_dc[2],],
    );

    assert_eq!(
        result.opacity_adam_first_moment,
        vec![31.0, 33.0, 0.0, 0.0, 0.0, 0.0,],
    );

    assert_eq!(
        result.opacity_adam_second_moment,
        vec![41.0, 43.0, 0.0, 0.0, 0.0, 0.0,],
    );

    assert_eq!(
        result.color_adam_first_moment,
        vec![[11.0; 4], [13.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4],],
    );

    assert_eq!(
        result.position_adam_second_moment,
        vec![[21.0; 4], [23.0; 4], [0.0; 4], [0.0; 4], [0.0; 4], [0.0; 4],],
    );

    assert_eq!(result.densification_stats.len(), 6,);

    assert!(
        result
            .densification_stats
            .iter()
            .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
    );
}

#[test]
fn build_split_training_state_requires_candidate() {
    use rand::{SeedableRng, rngs::StdRng};

    let gaussians = [Gaussian3d::default()];

    let sh_dc = [[0.0_f32; 4]];

    let vec4 = [[0.0_f32; 4]];

    let scalar = [0.0_f32];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4,
        color_adam_second_moment: &vec4,

        opacity_adam_first_moment: &scalar,
        opacity_adam_second_moment: &scalar,

        position_adam_first_moment: &vec4,
        position_adam_second_moment: &vec4,

        scale_adam_first_moment: &vec4,
        scale_adam_second_moment: &vec4,

        rotation_adam_first_moment: &vec4,
        rotation_adam_second_moment: &vec4,
    };

    let mut rng = StdRng::seed_from_u64(42);

    let result = build_split_training_state(state, &[], 2, &mut rng);

    assert!(result.is_err());
}

#[test]
fn reset_opacity_caps_high_opacity_and_resets_adam_state() {
    let mut gaussians = [Gaussian3d::default(); 3];

    gaussians[0].opacity = logit(0.8);

    gaussians[1].opacity = logit(0.005);

    gaussians[2].opacity = logit(0.2);

    let sh_dc = vec![[0.0; 4]; 3];

    let vec4 = vec![[0.0; 4]; 3];

    let mut state = TrainingState {
        gaussians: gaussians.to_vec(),

        sh_dc,

        color_adam_first_moment: vec4.clone(),

        color_adam_second_moment: vec4.clone(),

        opacity_adam_first_moment: vec![1.0, 2.0, 3.0],

        opacity_adam_second_moment: vec![4.0, 5.0, 6.0],

        position_adam_first_moment: vec4.clone(),

        position_adam_second_moment: vec4.clone(),

        scale_adam_first_moment: vec4.clone(),

        scale_adam_second_moment: vec4.clone(),

        rotation_adam_first_moment: vec4.clone(),

        rotation_adam_second_moment: vec4,

        densification_stats: vec![
            GpuDensificationStats {
                gradient_sum: 1.0,
                sample_count: 2,
            };
            3
        ],
    };

    let reset_count = reset_opacity_training_state(&mut state, 0.01).unwrap();

    assert_eq!(reset_count, 2,);

    let opacity0 = sigmoid(state.gaussians[0].opacity);

    let opacity1 = sigmoid(state.gaussians[1].opacity);

    let opacity2 = sigmoid(state.gaussians[2].opacity);

    assert!((opacity0 - 0.01).abs() < 1e-6,);

    assert!((opacity1 - 0.005).abs() < 1e-6,);

    assert!((opacity2 - 0.01).abs() < 1e-6,);

    assert_eq!(state.opacity_adam_first_moment, vec![0.0, 0.0, 0.0],);

    assert_eq!(state.opacity_adam_second_moment, vec![0.0, 0.0, 0.0],);

    // Opacity reset must not discard accumulated densification observations.
    assert_eq!(
        state.densification_stats[0],
        GpuDensificationStats {
            gradient_sum: 1.0,
            sample_count: 2,
        },
    );
}

#[test]
fn reset_opacity_rejects_invalid_max_opacity() {
    let gaussians = vec![Gaussian3d::default()];

    let sh_dc = vec![[0.0_f32; 4]];

    let vec4 = vec![[0.0_f32; 4]];

    let scalar = vec![0.0_f32];

    let stats = vec![GpuDensificationStats::default()];

    let make_state = || TrainingState {
        gaussians: gaussians.clone(),

        sh_dc: sh_dc.clone(),

        color_adam_first_moment: vec4.clone(),

        color_adam_second_moment: vec4.clone(),

        opacity_adam_first_moment: scalar.clone(),

        opacity_adam_second_moment: scalar.clone(),

        position_adam_first_moment: vec4.clone(),

        position_adam_second_moment: vec4.clone(),

        scale_adam_first_moment: vec4.clone(),

        scale_adam_second_moment: vec4.clone(),

        rotation_adam_first_moment: vec4.clone(),

        rotation_adam_second_moment: vec4.clone(),

        densification_stats: stats.clone(),
    };

    let mut state = make_state();

    assert!(reset_opacity_training_state(&mut state, 0.0,).is_err(),);

    let mut state = make_state();

    assert!(reset_opacity_training_state(&mut state, 1.0,).is_err(),);

    let mut state = make_state();

    assert!(reset_opacity_training_state(&mut state, f32::NAN,).is_err(),);
}

#[test]
fn densification_plan_selects_clone_split_and_prune_from_same_snapshot() {
    fn logit(probability: f32) -> f32 {
        (probability / (1.0 - probability)).ln()
    }

    let mut gaussians = [Gaussian3d::default(); 4];

    /*
     * threshold:
     * percent_dense * scene_extent
     * = 0.01 * 10
     * = 0.1
     */

    // small + high gradient -> clone
    gaussians[0].scale = [0.05_f32.ln(); 3];

    gaussians[0].opacity = logit(0.8);

    // large + high gradient -> split
    gaussians[1].scale = [0.2_f32.ln(); 3];

    gaussians[1].opacity = logit(0.8);

    // Low opacity takes precedence even when the clone criteria also hold.
    gaussians[2].scale = [0.05_f32.ln(); 3];

    gaussians[2].opacity = logit(0.001);

    gaussians[3].scale = [0.05_f32.ln(); 3];

    gaussians[3].opacity = logit(0.8);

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
            gradient_sum: 0.1,
            sample_count: 1,
        },
    ];

    let plan = build_densification_plan(&gaussians, &stats, 0.5, 0.01, 10.0, 0.005).unwrap();

    assert_eq!(plan.clone_ids, vec![0],);

    assert_eq!(plan.split_ids, vec![1],);

    assert_eq!(plan.prune_ids, vec![2],);
}

#[test]
fn densification_plan_does_not_split_pruned_gaussian() {
    fn logit(probability: f32) -> f32 {
        (probability / (1.0 - probability)).ln()
    }

    let gaussian = Gaussian3d {
        scale: [0.2_f32.ln(); 3],
        opacity: logit(0.001),
        ..Default::default()
    };

    let stats = [GpuDensificationStats {
        gradient_sum: 1.0,
        sample_count: 1,
    }];

    let plan = build_densification_plan(&[gaussian], &stats, 0.5, 0.01, 10.0, 0.005).unwrap();

    assert!(plan.clone_ids.is_empty(),);

    assert!(plan.split_ids.is_empty(),);

    assert_eq!(plan.prune_ids, vec![0],);
}

#[test]
fn build_densified_training_state_applies_clone_split_and_prune_together() {
    use rand::{SeedableRng, rngs::StdRng};

    let mut gaussians = [Gaussian3d::default(); 4];

    gaussians[0].position = [0.0, 0.0, 0.0];

    gaussians[1].position = [1.0, 0.0, 0.0];

    gaussians[1].scale = [0.2_f32.ln(); 3];

    gaussians[2].position = [2.0, 0.0, 0.0];

    gaussians[3].position = [3.0, 0.0, 0.0];

    let sh_dc = [[0.0; 4], [1.0; 4], [2.0; 4], [3.0; 4]];

    let vec4_m = [[10.0; 4], [11.0; 4], [12.0; 4], [13.0; 4]];

    let vec4_v = [[20.0; 4], [21.0; 4], [22.0; 4], [23.0; 4]];

    let opacity_m = [30.0, 31.0, 32.0, 33.0];

    let opacity_v = [40.0, 41.0, 42.0, 43.0];

    let state = TrainingStateRef {
        gaussians: &gaussians,
        sh_dc: &sh_dc,

        color_adam_first_moment: &vec4_m,

        color_adam_second_moment: &vec4_v,

        opacity_adam_first_moment: &opacity_m,

        opacity_adam_second_moment: &opacity_v,

        position_adam_first_moment: &vec4_m,

        position_adam_second_moment: &vec4_v,

        scale_adam_first_moment: &vec4_m,

        scale_adam_second_moment: &vec4_v,

        rotation_adam_first_moment: &vec4_m,

        rotation_adam_second_moment: &vec4_v,
    };

    /*
     * p0 -> Clone
     * p1 -> Split
     * p2 -> Prune
     * p3 -> Keep
     */
    let plan = DensificationPlan {
        clone_ids: vec![0],
        split_ids: vec![1],
        prune_ids: vec![2],
    };

    let mut expected_rng = StdRng::seed_from_u64(42);

    let expected_children =
        split_gaussian_parameters(&gaussians[1], sh_dc[1], 2, &mut expected_rng).unwrap();

    let mut rng = StdRng::seed_from_u64(42);

    let result = build_densified_training_state(state, &plan, 2, &mut rng).unwrap();

    /*
     * before:
     *
     * p0 clone
     * p1 split
     * p2 prune
     * p3 keep
     *
     * after:
     *
     * p0
     * p3
     * clone(p0)
     * child0(p1)
     * child1(p1)
     */
    assert_eq!(result.gaussians.len(), 5,);

    assert_eq!(result.gaussians[0].position, gaussians[0].position,);

    assert_eq!(result.gaussians[1].position, gaussians[3].position,);

    assert_eq!(result.gaussians[2].position, gaussians[0].position,);

    assert_eq!(result.gaussians[2].scale, gaussians[0].scale,);

    /*
     * Split children。
     */
    assert_eq!(
        result.gaussians[3].position,
        expected_children.gaussians[0].position,
    );

    assert_eq!(
        result.gaussians[4].position,
        expected_children.gaussians[1].position,
    );

    assert_eq!(
        result.sh_dc,
        vec![sh_dc[0], sh_dc[3], sh_dc[0], sh_dc[1], sh_dc[1],],
    );

    // Survivors retain moments; cloned and split children start at zero.
    assert_eq!(
        result.opacity_adam_first_moment,
        vec![30.0, 33.0, 0.0, 0.0, 0.0,],
    );

    assert_eq!(
        result.opacity_adam_second_moment,
        vec![40.0, 43.0, 0.0, 0.0, 0.0,],
    );

    assert_eq!(
        result.color_adam_first_moment,
        vec![[10.0; 4], [13.0; 4], [0.0; 4], [0.0; 4], [0.0; 4],],
    );

    assert_eq!(result.densification_stats.len(), 5,);

    assert!(
        result
            .densification_stats
            .iter()
            .all(|stats| { stats.gradient_sum == 0.0 && stats.sample_count == 0 }),
    );
}

#[test]
fn densification_schedule_matches_reference_intervals() {
    let schedule = DensificationSchedule::default();

    assert_eq!(
        schedule.actions(500),
        DensificationActions {
            densify_and_prune: false,
            reset_opacity: false,
        },
    );

    assert_eq!(
        schedule.actions(600),
        DensificationActions {
            densify_and_prune: true,
            reset_opacity: false,
        },
    );

    assert_eq!(
        schedule.actions(3_000),
        DensificationActions {
            densify_and_prune: true,
            reset_opacity: true,
        },
    );

    assert_eq!(
        schedule.actions(14_900),
        DensificationActions {
            densify_and_prune: true,
            reset_opacity: false,
        },
    );

    // The schedule's upper bound is exclusive.
    assert_eq!(schedule.actions(15_000), DensificationActions::default(),);

    assert_eq!(schedule.actions(20_000), DensificationActions::default(),);
}

#[test]
fn densification_schedule_only_runs_on_intervals() {
    let schedule = DensificationSchedule::default();

    assert_eq!(schedule.actions(599), DensificationActions::default(),);

    assert_eq!(schedule.actions(601), DensificationActions::default(),);

    assert!(schedule.actions(2_900).densify_and_prune,);

    assert!(!schedule.actions(2_900).reset_opacity,);
}
