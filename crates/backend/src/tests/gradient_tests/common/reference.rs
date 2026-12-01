//! CPU reference calculations and numerical assertions for GPU tests.

use super::{
    ColorAdamStepReadback, Gaussian3d, GpuSsimBackwardCoefficients, OpacityAdamStepReadback,
    PositionAdamStepReadback, RotationAdamStepReadback, SH0, ScaleAdamStepReadback, SceneUniform,
    UVec2,
};

pub(super) fn normalize_rotation_after_update(rotation: [f32; 4]) -> [f32; 4] {
    let norm_squared = rotation[0] * rotation[0]
        + rotation[1] * rotation[1]
        + rotation[2] * rotation[2]
        + rotation[3] * rotation[3];

    if norm_squared < 1e-12 {
        [1.0, 0.0, 0.0, 0.0]
    } else {
        let inv_norm = norm_squared.sqrt().recip();

        [
            rotation[0] * inv_norm,
            rotation[1] * inv_norm,
            rotation[2] * inv_norm,
            rotation[3] * inv_norm,
        ]
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct RotationAdamReference {
    pub(super) rotation: [f32; 4],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

impl RotationAdamReference {
    pub(super) fn new(rotation: [f32; 4]) -> Self {
        Self {
            rotation,
            first_moment: [0.0; 4],
            second_moment: [0.0; 4],
        }
    }

    pub(super) fn step(
        &mut self,
        gradient: [f32; 4],
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
    ) {
        let beta1_correction = 1.0 - beta1.powi(step as i32);

        let beta2_correction = 1.0 - beta2.powi(step as i32);

        let mut updated_rotation = self.rotation;

        for component in 0..4 {
            let g = gradient[component];

            self.first_moment[component] = beta1 * self.first_moment[component] + (1.0 - beta1) * g;

            self.second_moment[component] =
                beta2 * self.second_moment[component] + (1.0 - beta2) * g * g;

            let m_hat = self.first_moment[component] / beta1_correction;

            let v_hat = self.second_moment[component] / beta2_correction;

            updated_rotation[component] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
        }

        self.rotation = normalize_rotation_after_update(updated_rotation);
    }
}

pub(super) fn assert_rotation_adam_matches_reference(
    actual: &RotationAdamStepReadback,
    expected: &RotationAdamReference,
) {
    const TOLERANCE: f32 = 1e-5;

    for component in 0..4 {
        let rotation_error = (actual.rotation[component] - expected.rotation[component]).abs();

        assert!(
            rotation_error <= TOLERANCE,
            "rotation component {component} mismatch: \
             actual={}, expected={}, error={}",
            actual.rotation[component],
            expected.rotation[component],
            rotation_error,
        );

        let first_moment_error =
            (actual.first_moment[component] - expected.first_moment[component]).abs();

        assert!(
            first_moment_error <= TOLERANCE,
            "rotation first moment component \
             {component} mismatch: \
             actual={}, expected={}, error={}",
            actual.first_moment[component],
            expected.first_moment[component],
            first_moment_error,
        );

        let second_moment_error =
            (actual.second_moment[component] - expected.second_moment[component]).abs();

        assert!(
            second_moment_error <= TOLERANCE,
            "rotation second moment component \
             {component} mismatch: \
             actual={}, expected={}, error={}",
            actual.second_moment[component],
            expected.second_moment[component],
            second_moment_error,
        );
    }

    let norm_squared = actual.rotation[0] * actual.rotation[0]
        + actual.rotation[1] * actual.rotation[1]
        + actual.rotation[2] * actual.rotation[2]
        + actual.rotation[3] * actual.rotation[3];

    let norm = norm_squared.sqrt();

    assert!(
        (norm - 1.0).abs() <= TOLERANCE,
        "rotation is not normalized: \
         rotation={:?}, norm={norm}",
        actual.rotation,
    );
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScaleAdamReference {
    pub(super) scale: [f32; 3],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

impl ScaleAdamReference {
    pub(super) fn new(scale: [f32; 3]) -> Self {
        Self {
            scale,
            first_moment: [0.0; 4],
            second_moment: [0.0; 4],
        }
    }

    pub(super) fn step(
        &mut self,
        gradient: [f32; 3],
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
    ) {
        let beta1_correction = 1.0 - beta1.powi(step as i32);

        let beta2_correction = 1.0 - beta2.powi(step as i32);

        for (axis, component_value) in gradient.iter().enumerate().take(3) {
            let g = *component_value;

            self.first_moment[axis] = beta1 * self.first_moment[axis] + (1.0 - beta1) * g;

            self.second_moment[axis] = beta2 * self.second_moment[axis] + (1.0 - beta2) * g * g;

            let m_hat = self.first_moment[axis] / beta1_correction;

            let v_hat = self.second_moment[axis] / beta2_correction;

            self.scale[axis] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
        }
    }
}

pub(super) fn assert_scale_adam_matches_reference(
    actual: &ScaleAdamStepReadback,
    expected: &ScaleAdamReference,
) {
    const TOLERANCE: f32 = 1e-5;

    for axis in 0..3 {
        let scale_error = (actual.scale[axis] - expected.scale[axis]).abs();

        assert!(
            scale_error <= TOLERANCE,
            "scale axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.scale[axis],
            expected.scale[axis],
            scale_error,
        );

        let first_moment_error = (actual.first_moment[axis] - expected.first_moment[axis]).abs();

        assert!(
            first_moment_error <= TOLERANCE,
            "scale first moment axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.first_moment[axis],
            expected.first_moment[axis],
            first_moment_error,
        );

        let second_moment_error = (actual.second_moment[axis] - expected.second_moment[axis]).abs();

        assert!(
            second_moment_error <= TOLERANCE,
            "scale second moment axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.second_moment[axis],
            expected.second_moment[axis],
            second_moment_error,
        );
    }

    // The fourth component is ABI padding.
    assert_eq!(actual.first_moment[3], 0.0);
    assert_eq!(actual.second_moment[3], 0.0);
}

#[derive(Clone, Copy, Debug)]
pub(super) struct PositionAdamReference {
    pub(super) position: [f32; 3],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

impl PositionAdamReference {
    pub(super) fn new(position: [f32; 3]) -> Self {
        Self {
            position,
            first_moment: [0.0; 4],
            second_moment: [0.0; 4],
        }
    }

    pub(super) fn step(
        &mut self,
        gradient: [f32; 3],
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
    ) {
        let beta1_correction = 1.0 - beta1.powi(step as i32);

        let beta2_correction = 1.0 - beta2.powi(step as i32);

        for (axis, component_value) in gradient.iter().enumerate().take(3) {
            let g = *component_value;

            self.first_moment[axis] = beta1 * self.first_moment[axis] + (1.0 - beta1) * g;

            self.second_moment[axis] = beta2 * self.second_moment[axis] + (1.0 - beta2) * g * g;

            let m_hat = self.first_moment[axis] / beta1_correction;

            let v_hat = self.second_moment[axis] / beta2_correction;

            self.position[axis] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
        }
    }
}

pub(super) fn assert_position_adam_matches_reference(
    actual: &PositionAdamStepReadback,
    expected: &PositionAdamReference,
) {
    const TOLERANCE: f32 = 1e-5;

    for axis in 0..3 {
        let position_error = (actual.position[axis] - expected.position[axis]).abs();

        assert!(
            position_error <= TOLERANCE,
            "position axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.position[axis],
            expected.position[axis],
            position_error,
        );

        let first_moment_error = (actual.first_moment[axis] - expected.first_moment[axis]).abs();

        assert!(
            first_moment_error <= TOLERANCE,
            "position first moment axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.first_moment[axis],
            expected.first_moment[axis],
            first_moment_error,
        );

        let second_moment_error = (actual.second_moment[axis] - expected.second_moment[axis]).abs();

        assert!(
            second_moment_error <= TOLERANCE,
            "position second moment axis {axis} mismatch: \
             actual={}, expected={}, error={}",
            actual.second_moment[axis],
            expected.second_moment[axis],
            second_moment_error,
        );
    }

    assert_eq!(actual.first_moment[3], 0.0);
    assert_eq!(actual.second_moment[3], 0.0);
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ScalarAdamReference {
    pub(super) value: f32,
    pub(super) first_moment: f32,
    pub(super) second_moment: f32,
}

impl ScalarAdamReference {
    pub(super) fn new(value: f32) -> Self {
        Self {
            value,
            first_moment: 0.0,
            second_moment: 0.0,
        }
    }

    pub(super) fn step(
        &mut self,
        gradient: f32,
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
    ) {
        self.first_moment = beta1 * self.first_moment + (1.0 - beta1) * gradient;

        self.second_moment = beta2 * self.second_moment + (1.0 - beta2) * gradient * gradient;

        let beta1_correction = 1.0 - beta1.powi(step as i32);

        let beta2_correction = 1.0 - beta2.powi(step as i32);

        let m_hat = self.first_moment / beta1_correction;

        let v_hat = self.second_moment / beta2_correction;

        self.value -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
    }
}

pub(super) fn assert_opacity_adam_matches_reference(
    actual: &OpacityAdamStepReadback,
    expected: &ScalarAdamReference,
) {
    const TOLERANCE: f32 = 1e-5;

    let opacity_error = (actual.opacity - expected.value).abs();

    assert!(
        opacity_error <= TOLERANCE,
        "opacity mismatch: \
         actual={}, expected={}, error={}",
        actual.opacity,
        expected.value,
        opacity_error,
    );

    let first_moment_error = (actual.first_moment - expected.first_moment).abs();

    assert!(
        first_moment_error <= TOLERANCE,
        "opacity first moment mismatch: \
         actual={}, expected={}, error={}",
        actual.first_moment,
        expected.first_moment,
        first_moment_error,
    );

    let second_moment_error = (actual.second_moment - expected.second_moment).abs();

    assert!(
        second_moment_error <= TOLERANCE,
        "opacity second moment mismatch: \
         actual={}, expected={}, error={}",
        actual.second_moment,
        expected.second_moment,
        second_moment_error,
    );
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ColorAdamReference {
    pub(super) sh_dc: [f32; 4],
    pub(super) first_moment: [f32; 4],
    pub(super) second_moment: [f32; 4],
}

impl ColorAdamReference {
    pub(super) fn new(sh_dc: [f32; 4]) -> Self {
        Self {
            sh_dc,
            first_moment: [0.0; 4],
            second_moment: [0.0; 4],
        }
    }

    pub(super) fn step(
        &mut self,
        gradient: [f32; 4],
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
    ) {
        let beta1_correction = 1.0 - beta1.powi(step as i32);

        let beta2_correction = 1.0 - beta2.powi(step as i32);

        for (channel, component_value) in gradient.iter().enumerate().take(4) {
            let g = *component_value;

            self.first_moment[channel] = beta1 * self.first_moment[channel] + (1.0 - beta1) * g;

            self.second_moment[channel] =
                beta2 * self.second_moment[channel] + (1.0 - beta2) * g * g;

            let m_hat = self.first_moment[channel] / beta1_correction;

            let v_hat = self.second_moment[channel] / beta2_correction;

            self.sh_dc[channel] -= learning_rate * m_hat / (v_hat.sqrt() + epsilon);
        }
    }
}

pub(super) fn assert_color_adam_matches_reference(
    actual: &ColorAdamStepReadback,
    expected: &ColorAdamReference,
) {
    const TOLERANCE: f32 = 1e-5;

    for channel in 0..4 {
        let sh_dc_error = (actual.sh_dc[channel] - expected.sh_dc[channel]).abs();

        assert!(
            sh_dc_error <= TOLERANCE,
            "SH DC channel {channel} mismatch: \
             actual={}, expected={}, error={}",
            actual.sh_dc[channel],
            expected.sh_dc[channel],
            sh_dc_error,
        );

        let first_moment_error =
            (actual.first_moment[channel] - expected.first_moment[channel]).abs();

        assert!(
            first_moment_error <= TOLERANCE,
            "first moment channel {channel} mismatch: \
             actual={}, expected={}, error={}",
            actual.first_moment[channel],
            expected.first_moment[channel],
            first_moment_error,
        );

        let second_moment_error =
            (actual.second_moment[channel] - expected.second_moment[channel]).abs();

        assert!(
            second_moment_error <= TOLERANCE,
            "second moment channel {channel} mismatch: \
             actual={}, expected={}, error={}",
            actual.second_moment[channel],
            expected.second_moment[channel],
            second_moment_error,
        );
    }
}

pub(super) fn expected_centered_opacity_gradient(size: UVec2) -> f32 {
    let fx = size.x as f32 * 0.5;
    let fy = size.y as f32 * 0.5;

    let covariance_x = fx * fx + 0.3;
    let covariance_y = fy * fy + 0.3;

    let conic_x = covariance_x.recip();
    let conic_y = covariance_y.recip();

    let uv_x = (size.x as f32 - 1.0) * 0.5;

    let uv_y = (size.y as f32 - 1.0) * 0.5;

    let normalization = 1.0 / (3.0 * size.x as f32 * size.y as f32);

    let color = 0.5_f32;
    let opacity = 0.5_f32;
    let sigmoid_gradient = opacity * (1.0 - opacity);

    let mut gradient_sum = 0.0;

    for y in 0..size.y {
        for x in 0..size.x {
            let dx = uv_x - (x as f32 + 0.5);

            let dy = uv_y - (y as f32 + 0.5);

            let power = -0.5 * (conic_x * dx * dx + conic_y * dy * dy);

            let gaussian_weight = power.exp();
            let alpha = opacity * gaussian_weight;

            if alpha < 1.0 / 255.0 {
                continue;
            }
            let d_loss_d_alpha = 3.0 * normalization * color;

            gradient_sum += d_loss_d_alpha * gaussian_weight * sigmoid_gradient;
        }
    }

    gradient_sum
}

pub(super) fn expected_centered_uv_gradient(size: UVec2, white_x: u32, white_y: u32) -> [f32; 2] {
    let fx = size.x as f32 * 0.5;
    let fy = size.y as f32 * 0.5;

    let covariance_x = fx * fx + 0.3;

    let covariance_y = fy * fy + 0.3;

    let conic_x = covariance_x.recip();

    let conic_y = covariance_y.recip();

    let uv_x = (size.x as f32 - 1.0) * 0.5;

    let uv_y = (size.y as f32 - 1.0) * 0.5;

    let opacity = 0.5_f32;
    let color = 0.5_f32;

    let normalization = 1.0 / (3.0 * size.x as f32 * size.y as f32);

    let mut result = [0.0_f32; 2];

    for y in 0..size.y {
        for x in 0..size.x {
            let dx = uv_x - (x as f32 + 0.5);

            let dy = uv_y - (y as f32 + 0.5);

            let power = -0.5 * (conic_x * dx * dx + conic_y * dy * dy);

            let gaussian_weight = power.exp();

            let raw_alpha = opacity * gaussian_weight;

            if raw_alpha < 1.0 / 255.0 {
                continue;
            }

            let rendered = color * raw_alpha;

            let target = if x == white_x && y == white_y {
                1.0
            } else {
                0.0
            };

            let difference = rendered - target;

            let sign = if difference > 0.0 {
                1.0
            } else if difference < 0.0 {
                -1.0
            } else {
                0.0
            };

            let loss_alpha_gradient = 3.0 * sign * normalization * color;

            let power_gradient_x = -(conic_x * dx);

            let power_gradient_y = -(conic_y * dy);

            result[0] += loss_alpha_gradient * raw_alpha * power_gradient_x;

            result[1] += loss_alpha_gradient * raw_alpha * power_gradient_y;
        }
    }

    result
}

pub(super) fn expected_identity_position_gradient(size: UVec2, uv_gradient: [f32; 2]) -> [f32; 3] {
    [
        uv_gradient[0] * size.x as f32 * 0.5,
        -uv_gradient[1] * size.y as f32 * 0.5,
        0.0,
    ]
}

pub(super) fn identity_projected_uv(size: UVec2, position: [f32; 3]) -> [f32; 2] {
    let width = size.x as f32;
    let height = size.y as f32;

    [
        ((position[0] + 1.0) * width - 1.0) * 0.5,
        ((1.0 - position[1]) * height - 1.0) * 0.5,
    ]
}

pub(super) fn expected_centered_conic_gradient(size: UVec2) -> [f32; 3] {
    let fx = size.x as f32 * 0.5;

    let fy = size.y as f32 * 0.5;

    let covariance_x = fx * fx + 0.3;

    let covariance_y = fy * fy + 0.3;

    let conic_a = covariance_x.recip();

    let conic_b = 0.0_f32;

    let conic_c = covariance_y.recip();

    let uv_x = (size.x as f32 - 1.0) * 0.5;

    let uv_y = (size.y as f32 - 1.0) * 0.5;

    let opacity = 0.5_f32;

    let color = 0.5_f32;

    let normalization = 1.0 / (3.0 * size.x as f32 * size.y as f32);

    let mut result = [0.0_f32; 3];

    for y in 0..size.y {
        for x in 0..size.x {
            let dx = uv_x - (x as f32 + 0.5);

            let dy = uv_y - (y as f32 + 0.5);

            let power = -0.5 * (conic_a * dx * dx + conic_c * dy * dy + 2.0 * conic_b * dx * dy);

            let gaussian_weight = power.exp();

            let raw_alpha = opacity * gaussian_weight;

            if raw_alpha < 1.0 / 255.0 {
                continue;
            }

            let loss_alpha_gradient = 3.0 * normalization * color;

            let loss_power_gradient = loss_alpha_gradient * raw_alpha;

            result[0] += loss_power_gradient * (-0.5 * dx * dx);

            result[1] += loss_power_gradient * (-dx * dy);

            result[2] += loss_power_gradient * (-0.5 * dy * dy);
        }
    }

    result
}

pub(super) fn conic_to_cov2d_gradient(conic: [f32; 3], conic_gradient: [f32; 3]) -> [f32; 3] {
    let [a, b, c] = conic;

    let [grad_a, grad_b, grad_c] = conic_gradient;

    [
        -(a * a * grad_a + a * b * grad_b + b * b * grad_c),
        -(2.0 * a * b * grad_a + (a * c + b * b) * grad_b + 2.0 * b * c * grad_c),
        -(b * b * grad_a + b * c * grad_b + c * c * grad_c),
    ]
}

pub(super) fn expected_centered_conic_gradient_for_white_pixel(
    size: UVec2,
    white_x: u32,
    white_y: u32,
) -> [f32; 3] {
    let fx = size.x as f32 * 0.5;

    let fy = size.y as f32 * 0.5;

    let covariance_a = fx * fx + 0.3;

    let covariance_b = 0.0_f32;

    let covariance_c = fy * fy + 0.3;

    let determinant = covariance_a * covariance_c - covariance_b * covariance_b;

    let conic_a = covariance_c / determinant;

    let conic_b = -covariance_b / determinant;

    let conic_c = covariance_a / determinant;

    let uv_x = (size.x as f32 - 1.0) * 0.5;

    let uv_y = (size.y as f32 - 1.0) * 0.5;

    let opacity = 0.5_f32;

    let color = 0.5_f32;

    let normalization = 1.0 / (3.0 * size.x as f32 * size.y as f32);

    let mut result = [0.0_f32; 3];

    for y in 0..size.y {
        for x in 0..size.x {
            let dx = uv_x - (x as f32 + 0.5);

            let dy = uv_y - (y as f32 + 0.5);

            let power = -0.5 * (conic_a * dx * dx + conic_c * dy * dy + 2.0 * conic_b * dx * dy);

            let gaussian_weight = power.exp();

            let raw_alpha = opacity * gaussian_weight;

            if raw_alpha < 1.0 / 255.0 {
                continue;
            }

            let rendered = color * raw_alpha;

            let target = if x == white_x && y == white_y {
                1.0
            } else {
                0.0
            };

            let difference = rendered - target;

            let sign = if difference > 0.0 {
                1.0
            } else if difference < 0.0 {
                -1.0
            } else {
                0.0
            };

            let loss_alpha_gradient = 3.0 * sign * normalization * color;

            let loss_power_gradient = loss_alpha_gradient * raw_alpha;

            result[0] += loss_power_gradient * (-0.5 * dx * dx);

            result[1] += loss_power_gradient * (-dx * dy);

            result[2] += loss_power_gradient * (-0.5 * dy * dy);
        }
    }

    result
}

pub(super) fn expected_centered_cov3d_gradient(
    scene: &SceneUniform,
    depth: f32,
    cov2d_gradient: [f32; 3],
) -> [f32; 6] {
    let fx = scene.screen_size[0] as f32 / (2.0 * scene.tan_fov[0]);

    let fy = -(scene.screen_size[1] as f32) / (2.0 * scene.tan_fov[1]);

    let jx = fx / depth;

    let jy = fy / depth;

    let matrix_b_gradient = 0.5 * cov2d_gradient[1];

    [
        jx * jx * cov2d_gradient[0],
        jx * jy * matrix_b_gradient,
        0.0,
        jy * jy * cov2d_gradient[2],
        0.0,
        0.0,
    ]
}

pub(super) fn quaternion_columns_wxyz(rotation: [f32; 4]) -> [[f32; 3]; 3] {
    let length = (rotation[0] * rotation[0]
        + rotation[1] * rotation[1]
        + rotation[2] * rotation[2]
        + rotation[3] * rotation[3])
        .sqrt();

    let w = rotation[0] / length;
    let x = rotation[1] / length;
    let y = rotation[2] / length;
    let z = rotation[3] / length;

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;

    let xx = x * x2;
    let yy = y * y2;
    let zz = z * z2;

    let xy = x * y2;
    let xz = x * z2;
    let yz = y * z2;

    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    [
        [1.0 - (yy + zz), xy + wz, xz - wy],
        [xy - wz, 1.0 - (xx + zz), yz + wx],
        [xz + wy, yz - wx, 1.0 - (xx + yy)],
    ]
}

pub(super) fn symmetric_cov3d_quadratic_form(direction: [f32; 3], gradient: [f32; 6]) -> f32 {
    let [x, y, z] = direction;

    let [g00, g01, g02, g11, g12, g22] = gradient;

    g00 * x * x
        + 2.0 * g01 * x * y
        + 2.0 * g02 * x * z
        + g11 * y * y
        + 2.0 * g12 * y * z
        + g22 * z * z
}

pub(super) fn expected_log_scale_gradient(
    scale_log: [f32; 3],
    rotation: [f32; 4],
    cov3d_gradient: [f32; 6],
) -> [f32; 3] {
    let columns = quaternion_columns_wxyz(rotation);

    let scale_squared = [
        (2.0 * scale_log[0]).exp(),
        (2.0 * scale_log[1]).exp(),
        (2.0 * scale_log[2]).exp(),
    ];

    [
        2.0 * scale_squared[0] * symmetric_cov3d_quadratic_form(columns[0], cov3d_gradient),
        2.0 * scale_squared[1] * symmetric_cov3d_quadratic_form(columns[1], cov3d_gradient),
        2.0 * scale_squared[2] * symmetric_cov3d_quadratic_form(columns[2], cov3d_gradient),
    ]
}

pub(super) fn cov3d_from_scale_rotation(scale_log: [f32; 3], rotation: [f32; 4]) -> [f32; 6] {
    let columns = quaternion_columns_wxyz(rotation);

    let scale_squared = [
        (2.0 * scale_log[0]).exp(),
        (2.0 * scale_log[1]).exp(),
        (2.0 * scale_log[2]).exp(),
    ];

    let mut matrix = [[0.0_f32; 3]; 3];

    for axis in 0..3 {
        for row in 0..3 {
            for column in 0..3 {
                matrix[row][column] +=
                    scale_squared[axis] * columns[axis][row] * columns[axis][column];
            }
        }
    }

    [
        matrix[0][0],
        matrix[0][1],
        matrix[0][2],
        matrix[1][1],
        matrix[1][2],
        matrix[2][2],
    ]
}

pub(super) fn cov3d_gradient_loss(covariance: [f32; 6], gradient: [f32; 6]) -> f32 {
    covariance[0] * gradient[0]
        + 2.0 * covariance[1] * gradient[1]
        + 2.0 * covariance[2] * gradient[2]
        + covariance[3] * gradient[3]
        + 2.0 * covariance[4] * gradient[4]
        + covariance[5] * gradient[5]
}

pub(super) fn finite_difference_rotation_gradient(
    scale_log: [f32; 3],
    rotation: [f32; 4],
    cov3d_gradient: [f32; 6],
) -> [f32; 4] {
    let epsilon = 1e-3_f32;

    let mut result = [0.0_f32; 4];

    for component in 0..4 {
        let mut plus = rotation;

        let mut minus = rotation;

        plus[component] += epsilon;
        minus[component] -= epsilon;

        let plus_loss =
            cov3d_gradient_loss(cov3d_from_scale_rotation(scale_log, plus), cov3d_gradient);

        let minus_loss =
            cov3d_gradient_loss(cov3d_from_scale_rotation(scale_log, minus), cov3d_gradient);

        result[component] = (plus_loss - minus_loss) / (2.0 * epsilon);
    }

    result
}

pub(super) fn cov2d_from_identity_scene(
    scene: &SceneUniform,
    gaussian: &Gaussian3d,
    position: [f32; 3],
) -> [f32; 3] {
    let cov_world = cov3d_from_scale_rotation(gaussian.scale, gaussian.rotation);

    // With an identity view, the camera transform is flip_z.
    let camera_covariance = [
        cov_world[0],
        cov_world[1],
        -cov_world[2],
        cov_world[3],
        -cov_world[4],
        cov_world[5],
    ];

    let x = position[0];
    let y = position[1];
    let z = -position[2];

    let width = scene.screen_size[0] as f32;

    let height = scene.screen_size[1] as f32;

    let fx = width / (2.0 * scene.tan_fov[0]);

    let fy = -height / (2.0 * scene.tan_fov[1]);

    let limx = 1.3 * scene.tan_fov[0];

    let limy = 1.3 * scene.tan_fov[1];

    let tx = (x / z).clamp(-limx, limx);

    let ty = (y / z).clamp(-limy, limy);

    let row_x = [fx / z, 0.0, -fx * tx / z];

    let row_y = [0.0, fy / z, -fy * ty / z];

    fn multiply_symmetric(matrix: [f32; 6], vector: [f32; 3]) -> [f32; 3] {
        [
            matrix[0] * vector[0] + matrix[1] * vector[1] + matrix[2] * vector[2],
            matrix[1] * vector[0] + matrix[3] * vector[1] + matrix[4] * vector[2],
            matrix[2] * vector[0] + matrix[4] * vector[1] + matrix[5] * vector[2],
        ]
    }

    fn dot(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
        lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2]
    }

    let m_row_x = multiply_symmetric(camera_covariance, row_x);

    let m_row_y = multiply_symmetric(camera_covariance, row_y);

    [
        dot(row_x, m_row_x) + 0.3,
        dot(row_x, m_row_y),
        dot(row_y, m_row_y) + 0.3,
    ]
}

pub(super) fn finite_difference_cov_position_gradient(
    scene: &SceneUniform,
    gaussian: &Gaussian3d,
    cov2d_gradient: [f32; 3],
) -> [f32; 3] {
    let epsilon = 1e-3_f32;

    let mut result = [0.0_f32; 3];

    for axis in 0..3 {
        let mut plus = gaussian.position;

        let mut minus = gaussian.position;

        plus[axis] += epsilon;
        minus[axis] -= epsilon;

        let plus_cov = cov2d_from_identity_scene(scene, gaussian, plus);

        let minus_cov = cov2d_from_identity_scene(scene, gaussian, minus);

        let plus_loss = cov2d_gradient[0] * plus_cov[0]
            + cov2d_gradient[1] * plus_cov[1]
            + cov2d_gradient[2] * plus_cov[2];

        let minus_loss = cov2d_gradient[0] * minus_cov[0]
            + cov2d_gradient[1] * minus_cov[1]
            + cov2d_gradient[2] * minus_cov[2];

        result[axis] = (plus_loss - minus_loss) / (2.0 * epsilon);
    }

    result
}

pub(super) fn normalize_quaternion_wxyz(value: [f32; 4]) -> [f32; 4] {
    let norm_squared = value
        .iter()
        .map(|component| component * component)
        .sum::<f32>();

    if norm_squared < 1e-12 {
        return [1.0, 0.0, 0.0, 0.0];
    }

    let inverse_norm = norm_squared.sqrt().recip();

    [
        value[0] * inverse_norm,
        value[1] * inverse_norm,
        value[2] * inverse_norm,
        value[3] * inverse_norm,
    ]
}

pub(super) fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + (-value).exp())
}

pub(super) fn quaternion_alignment(lhs: [f32; 4], rhs: [f32; 4]) -> f32 {
    let lhs = normalize_quaternion_wxyz(lhs);

    let rhs = normalize_quaternion_wxyz(rhs);

    (lhs[0] * rhs[0] + lhs[1] * rhs[1] + lhs[2] * rhs[2] + lhs[3] * rhs[3])
        .abs()
        .clamp(0.0, 1.0)
}

pub(super) fn z_axis_rotation_wxyz(angle_radians: f32) -> [f32; 4] {
    let half_angle = angle_radians * 0.5;

    [half_angle.cos(), 0.0, 0.0, half_angle.sin()]
}

pub(super) fn distance3(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    ((lhs[0] - rhs[0]).powi(2) + (lhs[1] - rhs[1]).powi(2) + (lhs[2] - rhs[2]).powi(2)).sqrt()
}

pub(super) fn distance_xy(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];

    (dx * dx + dy * dy).sqrt()
}

pub(super) fn covariance2d_distance(lhs: [f32; 3], rhs: [f32; 3]) -> f32 {
    let da = lhs[0] - rhs[0];
    let db = lhs[1] - rhs[1];
    let dc = lhs[2] - rhs[2];

    // Frobenius distance for symmetric 2x2 covariance matrices [[a, b], [b, c]].
    (da * da + 2.0 * db * db + dc * dc).sqrt()
}

pub(super) fn reference_ssim_backward_coefficients(
    rendered: &[[f32; 3]],
    target: &[[f32; 3]],
    size: UVec2,
) -> Vec<GpuSsimBackwardCoefficients> {
    const C1: f32 = 0.0001;
    const C2: f32 = 0.0009;

    const KERNEL: [f32; 11] = [
        0.0010283801,
        0.007_598_758,
        0.036_000_773,
        0.109_360_69,
        0.213_005_54,
        0.266_011_71,
        0.213_005_54,
        0.109_360_69,
        0.036_000_773,
        0.007_598_758,
        0.0010283801,
    ];

    let width = size.x as i32;
    let height = size.y as i32;

    let mut result = Vec::with_capacity((size.x * size.y) as usize);

    for y in 0..height {
        for x in 0..width {
            let mut mu_x = [0.0_f32; 3];
            let mut mu_y = [0.0_f32; 3];
            let mut ex2 = [0.0_f32; 3];
            let mut ey2 = [0.0_f32; 3];
            let mut exy = [0.0_f32; 3];

            for dy in -5..=5 {
                for dx in -5..=5 {
                    let sx = x + dx;
                    let sy = y + dy;

                    if sx < 0 || sy < 0 || sx >= width || sy >= height {
                        continue;
                    }

                    let weight = KERNEL[(dx + 5) as usize] * KERNEL[(dy + 5) as usize];

                    let index = (sy as u32 * size.x + sx as u32) as usize;

                    for channel in 0..3 {
                        let xv = rendered[index][channel];

                        let yv = target[index][channel];

                        mu_x[channel] += weight * xv;

                        mu_y[channel] += weight * yv;

                        ex2[channel] += weight * xv * xv;

                        ey2[channel] += weight * yv * yv;

                        exy[channel] += weight * xv * yv;
                    }
                }
            }

            let mut output = GpuSsimBackwardCoefficients::default();

            for channel in 0..3 {
                let mx = mu_x[channel];
                let my = mu_y[channel];

                let sigma_x_sq = ex2[channel] - mx * mx;

                let sigma_y_sq = ey2[channel] - my * my;

                let sigma_xy = exy[channel] - mx * my;

                let a = 2.0 * mx * my + C1;

                let b = 2.0 * sigma_xy + C2;

                let c = mx * mx + my * my + C1;

                let d = sigma_x_sq + sigma_y_sq + C2;

                let numerator = a * b;
                let denominator = c * d;
                let denominator_sq = denominator * denominator;

                let d_numerator_mu = (2.0 * my) * b + a * (-2.0 * my);

                let d_denominator_mu = (2.0 * mx) * d + c * (-2.0 * mx);

                output.mu_x[channel] =
                    (d_numerator_mu * denominator - numerator * d_denominator_mu) / denominator_sq;

                output.ex2[channel] = -(numerator * c) / denominator_sq;

                output.exy[channel] = (2.0 * a) / denominator;
            }

            result.push(output);
        }
    }

    result
}

pub(super) fn expected_centered_gaussian_gradient(size: UVec2) -> f32 {
    let fx = size.x as f32 * 0.5;
    let fy = size.y as f32 * 0.5;

    let covariance_x = fx * fx + 0.3;
    let covariance_y = fy * fy + 0.3;

    let conic_x = covariance_x.recip();
    let conic_y = covariance_y.recip();

    let uv_x = (size.x as f32 - 1.0) * 0.5;
    let uv_y = (size.y as f32 - 1.0) * 0.5;

    let mut weight_sum = 0.0;

    for y in 0..size.y {
        for x in 0..size.x {
            let dx = uv_x - (x as f32 + 0.5);

            let dy = uv_y - (y as f32 + 0.5);

            let power = -0.5 * (conic_x * dx * dx + conic_y * dy * dy);

            let alpha = (0.5 * power.exp()).min(0.99);

            if alpha >= 1.0 / 255.0 {
                weight_sum += alpha;
            }
        }
    }

    let pixel_count = (size.x * size.y) as f32;

    weight_sum * SH0 / (3.0 * pixel_count)
}
