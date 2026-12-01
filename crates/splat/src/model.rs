use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};

/// Number of stored RGB spherical-harmonic coefficients, including three DC coefficients.
pub const SH_COUNT: usize = 48;

/// Static Gaussian payload shared by CPU code and WGSL (240 bytes).
///
/// Opacity is a logit, scale is logarithmic, and rotation uses wxyz order.
/// Training keeps mutable SH DC separately; export merges it into `sh[..3]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Gaussian3d {
    /// World-space center.
    pub position: [f32; 3],
    /// Unbounded opacity logit; alpha is its sigmoid.
    pub opacity: f32,
    /// Natural logarithms of the three principal-axis scales.
    pub scale: [f32; 3],
    /// Explicit padding required by the WGSL storage layout.
    pub _pad0: u32,
    /// Raw quaternion in wxyz order; projection normalizes it before constructing covariance.
    pub rotation: [f32; 4],
    /// RGB spherical-harmonic coefficients, with DC in the first three slots.
    pub sh: [f32; SH_COUNT],
}

impl Default for Gaussian3d {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            opacity: 0.0,
            scale: [0.0; 3],
            _pad0: 0,
            rotation: [1.0, 0.0, 0.0, 0.0],
            sh: [0.0; SH_COUNT],
        }
    }
}

/// Reports the first non-finite spatial parameter, including its Gaussian and component.
pub fn validate_gaussians(gaussians: &[Gaussian3d]) -> Result<()> {
    for (index, gaussian) in gaussians.iter().enumerate() {
        let fields: [(&str, &[f32]); 5] = [
            ("position", &gaussian.position),
            ("opacity", std::slice::from_ref(&gaussian.opacity)),
            ("scale", &gaussian.scale),
            ("rotation", &gaussian.rotation),
            ("sh", &gaussian.sh),
        ];

        for (field, values) in fields {
            for (component, value) in values.iter().enumerate() {
                if !value.is_finite() {
                    bail!("Gaussian {index}: {field}[{component}] = {value:?} is non-finite");
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaussian_validation_reports_non_finite_parameter() {
        assert!(validate_gaussians(&[]).is_ok());
        assert!(validate_gaussians(&[Gaussian3d::default()]).is_ok());

        let mut gaussians = vec![Gaussian3d::default(); 2];
        gaussians[1].position[0] = f32::NAN;
        assert_eq!(
            validate_gaussians(&gaussians).unwrap_err().to_string(),
            "Gaussian 1: position[0] = NaN is non-finite",
        );

        gaussians[1].position[0] = 0.0;
        gaussians[1].sh[47] = f32::INFINITY;
        assert_eq!(
            validate_gaussians(&gaussians).unwrap_err().to_string(),
            "Gaussian 1: sh[47] = inf is non-finite",
        );
    }

    #[test]
    fn gaussian_3d_layout_is_stable() {
        assert_eq!(SH_COUNT, 48);
        assert_eq!(std::mem::size_of::<Gaussian3d>(), 240);
        assert_eq!(std::mem::offset_of!(Gaussian3d, position), 0);
        assert_eq!(std::mem::offset_of!(Gaussian3d, opacity), 12);
        assert_eq!(std::mem::offset_of!(Gaussian3d, scale), 16);
        assert_eq!(std::mem::offset_of!(Gaussian3d, _pad0), 28);
        assert_eq!(std::mem::offset_of!(Gaussian3d, rotation), 32);
        assert_eq!(std::mem::offset_of!(Gaussian3d, sh), 48);
    }
}
