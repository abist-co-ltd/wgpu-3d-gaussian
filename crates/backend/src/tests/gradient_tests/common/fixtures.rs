//! Shared Gaussian, camera, and target-image fixtures for GPU regression tests.

use super::{
    Gaussian3d, Mat4, Result, SH_COUNT, SH0, SceneUniform, TrainingImage, UVec2, Vec3,
    cov2d_from_identity_scene, identity_projected_uv, sigmoid,
};

pub(super) fn translated_camera_scene(size: UVec2, camera_x: f32) -> SceneUniform {
    let mut scene = identity_scene(size);

    scene.view = Mat4::from_translation(Vec3::new(-camera_x, 0.0, 0.0)).to_cols_array_2d();

    scene.view_pos = [camera_x, 0.0, 0.0];

    scene
}

pub(super) fn localized_gaussian() -> Gaussian3d {
    Gaussian3d {
        position: [0.0, 0.0, -1.0],
        opacity: 0.0,

        scale: [-1.5; 3],

        _pad0: 0,
        rotation: [1.0, 0.0, 0.0, 0.0],
        sh: [0.0; SH_COUNT],
    }
}

pub(super) fn black_target(size: UVec2) -> Result<TrainingImage> {
    TrainingImage::new(size, vec![0; (size.x * size.y * 4) as usize])
}

pub(super) fn single_white_pixel_target(
    size: UVec2,
    white_x: u32,
    white_y: u32,
) -> Result<TrainingImage> {
    assert!(white_x < size.x);
    assert!(white_y < size.y);

    let mut rgba = vec![0_u8; (size.x * size.y * 4) as usize];

    let index = (white_y * size.x + white_x) as usize * 4;

    rgba[index] = 255;
    rgba[index + 1] = 255;
    rgba[index + 2] = 255;
    rgba[index + 3] = 255;

    TrainingImage::new(size, rgba)
}

pub(super) fn single_gaussian_target(size: UVec2, position: [f32; 3]) -> Result<TrainingImage> {
    let uv = identity_projected_uv(size, position);

    let fx = size.x as f32 * 0.5;

    let fy = size.y as f32 * 0.5;

    let covariance_x = fx * fx + 0.3;

    let covariance_y = fy * fy + 0.3;

    let conic_x = covariance_x.recip();

    let conic_y = covariance_y.recip();

    let opacity = 0.5_f32;
    let color = 0.5_f32;

    let mut rgba = vec![0_u8; (size.x * size.y * 4) as usize];

    for y in 0..size.y {
        for x in 0..size.x {
            let pixel_center = [x as f32 + 0.5, y as f32 + 0.5];

            let dx = uv[0] - pixel_center[0];

            let dy = uv[1] - pixel_center[1];

            let power = -0.5 * (conic_x * dx * dx + conic_y * dy * dy);

            let alpha = (opacity * power.exp()).min(0.99);

            let rendered = if alpha < 1.0 / 255.0 {
                0.0
            } else {
                color * alpha
            };

            let encoded = (rendered * 255.0).round().clamp(0.0, 255.0) as u8;

            let index = ((y * size.x + x) * 4) as usize;

            rgba[index] = encoded;
            rgba[index + 1] = encoded;
            rgba[index + 2] = encoded;
            rgba[index + 3] = 255;
        }
    }

    TrainingImage::new(size, rgba)
}

pub(super) fn single_gaussian_target_from_gaussian(
    size: UVec2,
    scene: &SceneUniform,
    gaussian: &Gaussian3d,
) -> Result<TrainingImage> {
    multi_gaussian_target_from_gaussians(size, scene, std::slice::from_ref(gaussian))
}

pub(super) fn single_gaussian_target_for_translated_camera(
    size: UVec2,
    scene: &SceneUniform,
    gaussian: &Gaussian3d,
    camera_x: f32,
) -> Result<TrainingImage> {
    let mut view_gaussian = *gaussian;

    // The view translates by -camera_x, so view_x = world_x - camera_x.
    view_gaussian.position[0] -= camera_x;

    single_gaussian_target_from_gaussian(size, scene, &view_gaussian)
}

pub(super) fn multi_gaussian_target_from_gaussians(
    size: UVec2,
    scene: &SceneUniform,
    gaussians: &[Gaussian3d],
) -> Result<TrainingImage> {
    struct ProjectedGaussian {
        uv: [f32; 2],
        conic: [f32; 3],
        color: [f32; 3],
        opacity: f32,
        depth: f32,
    }

    let mut projected = Vec::with_capacity(gaussians.len());

    for gaussian in gaussians {
        let uv = identity_projected_uv(size, gaussian.position);

        let covariance = cov2d_from_identity_scene(scene, gaussian, gaussian.position);

        let [cov_a, cov_b, cov_c] = covariance;

        let determinant = cov_a * cov_c - cov_b * cov_b;

        assert!(
            determinant > 0.0,
            "Cov2D must be positive definite: \
             covariance={covariance:?}",
        );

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

        projected.push(ProjectedGaussian {
            uv,
            conic,
            color,
            opacity: sigmoid(gaussian.opacity),
            depth: -gaussian.position[2],
        });
    }

    // Front-to-back compositing requires nearest-depth Gaussians first.
    projected.sort_by(|lhs, rhs| lhs.depth.total_cmp(&rhs.depth));

    let mut rgba = vec![0_u8; (size.x * size.y * 4) as usize];

    for y in 0..size.y {
        for x in 0..size.x {
            let pixel_center = [x as f32 + 0.5, y as f32 + 0.5];

            let mut color = [0.0_f32; 3];

            let mut transmittance = 1.0_f32;

            for gaussian in &projected {
                let dx = gaussian.uv[0] - pixel_center[0];

                let dy = gaussian.uv[1] - pixel_center[1];

                let [conic_a, conic_b, conic_c] = gaussian.conic;

                let power =
                    -0.5 * (conic_a * dx * dx + 2.0 * conic_b * dx * dy + conic_c * dy * dy);

                let alpha = (gaussian.opacity * power.exp()).min(0.99);

                if alpha < 1.0 / 255.0 {
                    continue;
                }

                let weight = transmittance * alpha;

                for (channel, component_value) in color.iter_mut().enumerate() {
                    *component_value += weight * gaussian.color[channel];
                }

                transmittance *= 1.0 - alpha;

                if transmittance < 1e-4 {
                    break;
                }
            }

            let index = ((y * size.x + x) * 4) as usize;

            for channel in 0..3 {
                rgba[index + channel] = (color[channel] * 255.0).round().clamp(0.0, 255.0) as u8;
            }

            rgba[index + 3] = 255;
        }
    }

    TrainingImage::new(size, rgba)
}

pub(super) fn two_position_training_gaussians() -> ([Gaussian3d; 2], [Gaussian3d; 2]) {
    let mut initial_left = centered_gaussian();

    initial_left.position = [-0.32, 0.08, -2.0];

    initial_left.opacity = 0.5;

    initial_left.scale = [-1.4, -1.4, -1.4];

    initial_left.sh[0] = 1.2;
    initial_left.sh[1] = -1.0;
    initial_left.sh[2] = -1.0;

    let mut initial_right = centered_gaussian();

    initial_right.position = [0.32, -0.08, -2.0];

    initial_right.opacity = 0.5;

    initial_right.scale = [-1.4, -1.4, -1.4];

    initial_right.sh[0] = -1.0;
    initial_right.sh[1] = -1.0;
    initial_right.sh[2] = 1.2;

    let mut target_left = initial_left;

    target_left.position = [-0.16, 0.03, -2.0];

    let mut target_right = initial_right;

    target_right.position = [0.16, -0.03, -2.0];

    ([initial_left, initial_right], [target_left, target_right])
}

pub(super) fn occlusion_test_gaussian(
    depth: f32,
    opacity_logit: f32,
    scale: [f32; 3],
) -> Gaussian3d {
    let mut gaussian = centered_gaussian();

    gaussian.position = [0.0, 0.0, depth];

    gaussian.opacity = opacity_logit;

    gaussian.scale = scale;

    gaussian.rotation = [1.0, 0.0, 0.0, 0.0];

    // Zero SH DC corresponds to RGB = 0.5 in every channel.
    gaussian.sh[0] = 0.0;
    gaussian.sh[1] = 0.0;
    gaussian.sh[2] = 0.0;

    gaussian
}

pub(super) fn centered_gaussian() -> Gaussian3d {
    Gaussian3d {
        position: [0.0, 0.0, -1.0],
        opacity: 0.0,
        scale: [0.0; 3],
        _pad0: 0,
        rotation: [1.0, 0.0, 0.0, 0.0],
        sh: [0.0; SH_COUNT],
    }
}

pub(super) fn identity_scene(size: UVec2) -> SceneUniform {
    SceneUniform {
        view: Mat4::IDENTITY.to_cols_array_2d(),
        proj: Mat4::IDENTITY.to_cols_array_2d(),
        view_pos: [0.0; 3],
        gaussian_count: 1,
        screen_size: [size.x, size.y],
        near_far: [0.1, 100.0],
        tan_fov: [1.0, 1.0],
        time: 0.0,
        _pad0: 0,
    }
}
