//! GPU layouts for spatial and image derivatives.

/// World-position derivative with a fourth padding lane for GPU alignment.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPositionGradient {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub _pad: f32,
}

/// Per-Gaussian SH DC, opacity-logit, projected-center, and conic derivatives.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuGaussianGradient {
    // xyz: SH DC gradient
    // w: opacity logit gradient
    pub color_opacity: [f32; 4],

    // xy: UV gradient
    // z: conic a gradient
    // w: conic b gradient
    pub uv_conic_ab: [f32; 4],

    // x: conic c gradient
    // y: covariance A gradient
    // z: covariance B gradient
    // w: covariance C gradient
    pub conic_c_cov2d: [f32; 4],
}

/// Derivative of the symmetric world-space covariance before scale/rotation backpropagation.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuCov3dGradient {
    // xx, xy, xz, yy
    pub upper0: [f32; 4],

    // yz, zz, reserved, reserved
    pub upper1: [f32; 4],
}

/// Derivative with respect to the three stored log-scales, with a padding lane.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuScaleGradient {
    pub value: [f32; 3],
    pub _pad: f32,
}

/// Derivative with respect to the raw wxyz quaternion, including forward normalization.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuRotationGradient {
    // wxyz order.
    pub value: [f32; 4],
}

/// Image-loss derivative with respect to rendered RGB; the fourth lane is padding.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuPixelGradient {
    pub value: [f32; 3],
    pub _pad: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gpu_position_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuPositionGradient>(), 16,);

        assert_eq!(std::mem::offset_of!(GpuPositionGradient, x,), 0,);
        assert_eq!(std::mem::offset_of!(GpuPositionGradient, y,), 4,);
        assert_eq!(std::mem::offset_of!(GpuPositionGradient, z,), 8,);
        assert_eq!(std::mem::offset_of!(GpuPositionGradient, _pad,), 12,);
    }
    #[test]
    fn gpu_gaussian_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuGaussianGradient>(), 48,);

        assert_eq!(std::mem::offset_of!(GpuGaussianGradient, color_opacity,), 0,);

        assert_eq!(std::mem::offset_of!(GpuGaussianGradient, uv_conic_ab,), 16,);

        assert_eq!(
            std::mem::offset_of!(GpuGaussianGradient, conic_c_cov2d,),
            32,
        );
    }
    #[test]
    fn gpu_cov3d_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuCov3dGradient>(), 32,);

        assert_eq!(std::mem::offset_of!(GpuCov3dGradient, upper0,), 0,);

        assert_eq!(std::mem::offset_of!(GpuCov3dGradient, upper1,), 16,);
    }
    #[test]
    fn gpu_scale_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuScaleGradient>(), 16,);

        assert_eq!(std::mem::offset_of!(GpuScaleGradient, value,), 0,);

        assert_eq!(std::mem::offset_of!(GpuScaleGradient, _pad,), 12,);
    }
    #[test]
    fn gpu_rotation_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuRotationGradient>(), 16,);
    }
    #[test]
    fn gpu_pixel_gradient_matches_shader_layout() {
        assert_eq!(std::mem::size_of::<GpuPixelGradient>(), 16,);
    }
}
