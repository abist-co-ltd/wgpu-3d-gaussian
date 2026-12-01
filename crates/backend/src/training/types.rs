//! Host layouts for loss, optimizer uniforms, and persistent densification statistics.

/// Image dimensions used to convert pixel derivatives into NDC derivatives.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuDensificationStatsParams {
    pub screen_size: [u32; 2],
}

impl GpuDensificationStatsParams {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            screen_size: [width, height],
        }
    }
}

/// Scalar image loss accumulated on the GPU and read back after a training step.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuColorTrainingStats {
    pub loss: f32,
}

/// WGSL Adam uniform, including precomputed one-based bias-correction denominators.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuAdamParams {
    pub learning_rate: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub epsilon: f32,

    pub beta1_correction: f32,
    pub beta2_correction: f32,
    pub gaussian_count: u32,
    pub _pad: u32,
}

impl GpuAdamParams {
    pub fn new(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        step: u32,
        gaussian_count: u32,
    ) -> Self {
        let step = step as i32;

        Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            beta1_correction: 1.0 - beta1.powi(step),
            beta2_correction: 1.0 - beta2.powi(step),
            gaussian_count,
            _pad: 0,
        }
    }
}

/// Persistent sum of normalized screen-space gradient norms and visible sample count.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable, PartialEq)]
pub struct GpuDensificationStats {
    pub gradient_sum: f32,
    pub sample_count: u32,
}

/// Horizontal Gaussian-filtered RGB moments used by the separable SSIM passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSsimHorizontalMoments {
    pub mu_x: [f32; 4],
    pub mu_y: [f32; 4],
    pub ex2: [f32; 4],
    pub ey2: [f32; 4],
    pub exy: [f32; 4],
}

/// Image dimensions and DSSIM mixture weight shared by image-loss passes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuImageLossParams {
    pub screen_size: [u32; 2],
    pub lambda_dssim: f32,
    pub _pad: u32,
}

impl GpuImageLossParams {
    pub const fn new(screen_size: [u32; 2], lambda_dssim: f32) -> Self {
        Self {
            screen_size,
            lambda_dssim,
            _pad: 0,
        }
    }
}

/// SSIM-center partial derivatives consumed by the adjoint Gaussian convolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuSsimBackwardCoefficients {
    // Use vec4 alignment for the GPU ABI; xyz carry values and w is padding.
    pub mu_x: [f32; 4],
    pub ex2: [f32; 4],
    pub exy: [f32; 4],
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_color_training_stats_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuColorTrainingStats>(), 4);
    }

    #[test]
    fn gpu_color_adam_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuAdamParams>(), 32);

        assert_eq!(std::mem::offset_of!(GpuAdamParams, learning_rate), 0,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, beta1), 4,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, beta2), 8,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, epsilon), 12,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, beta1_correction), 16,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, beta2_correction), 20,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, gaussian_count), 24,);
        assert_eq!(std::mem::offset_of!(GpuAdamParams, _pad), 28,);
    }

    #[test]
    fn gpu_densification_stats_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuDensificationStats>(), 8,);

        assert_eq!(
            std::mem::offset_of!(GpuDensificationStats, gradient_sum,),
            0,
        );

        assert_eq!(
            std::mem::offset_of!(GpuDensificationStats, sample_count,),
            4,
        );
    }

    #[test]
    fn densification_stats_params_layout_is_8_bytes() {
        assert_eq!(std::mem::size_of::<GpuDensificationStatsParams>(), 8,);
    }

    #[test]
    fn gpu_image_loss_params_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuImageLossParams>(), 16,);
    }

    #[test]
    fn gpu_ssim_horizontal_moments_has_expected_size() {
        assert_eq!(std::mem::size_of::<GpuSsimHorizontalMoments>(), 80,);
    }

    #[test]
    fn gpu_ssim_backward_coefficients_has_expected_size() {
        assert_eq!(std::mem::size_of::<GpuSsimBackwardCoefficients>(), 48,);
    }
}
