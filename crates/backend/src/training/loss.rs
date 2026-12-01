pub const DEFAULT_LAMBDA_DSSIM: f32 = 0.2;

#[cfg(test)]
pub use reference::*;

#[cfg(test)]
mod reference {
    use super::DEFAULT_LAMBDA_DSSIM;
    use anyhow::{Result, ensure};
    use glam::UVec2;

    const SSIM_WINDOW_SIZE: i32 = 11;
    const SSIM_RADIUS: i32 = SSIM_WINDOW_SIZE / 2;
    const SSIM_SIGMA: f32 = 1.5;
    const SSIM_C1: f32 = 0.01 * 0.01;
    const SSIM_C2: f32 = 0.03 * 0.03;

    #[derive(Clone, Copy, Debug, Default)]
    struct SsimChannelStats {
        mu_x: f32,
        mu_y: f32,
        sigma_x_sq: f32,
        sigma_y_sq: f32,
        sigma_xy: f32,
    }

    pub fn l1_dssim_loss_and_gradient(
        rendered: &[[f32; 3]],
        target: &[[f32; 3]],
        size: UVec2,
        lambda_dssim: f32,
    ) -> Result<(f32, Vec<[f32; 3]>)> {
        validate_inputs(rendered, target, size, lambda_dssim)?;

        let pixel_count = usize::try_from(u64::from(size.x) * u64::from(size.y))?;
        let normalization = 1.0 / (3.0 * pixel_count as f32);
        let window = gaussian_window_2d();

        let mut stats = vec![[SsimChannelStats::default(); 3]; pixel_count];

        let mut l1_sum = 0.0_f32;
        let mut ssim_sum = 0.0_f32;

        for y in 0..size.y {
            for x in 0..size.x {
                let center_index = image_index(size, x, y);

                for channel in 0..3 {
                    let mut mu_x = 0.0_f32;
                    let mut mu_y = 0.0_f32;
                    let mut ex2 = 0.0_f32;
                    let mut ey2 = 0.0_f32;
                    let mut exy = 0.0_f32;

                    for wy in -SSIM_RADIUS..=SSIM_RADIUS {
                        for wx in -SSIM_RADIUS..=SSIM_RADIUS {
                            let weight = window[window_index(wx, wy)];

                            let sample_x = i64::from(x) + i64::from(wx);
                            let sample_y = i64::from(y) + i64::from(wy);

                            let (rx, ty) = if sample_x >= 0
                                && sample_y >= 0
                                && sample_x < i64::from(size.x)
                                && sample_y < i64::from(size.y)
                            {
                                let sample_index =
                                    image_index(size, sample_x as u32, sample_y as u32);

                                (
                                    rendered[sample_index][channel],
                                    target[sample_index][channel],
                                )
                            } else {
                                (0.0, 0.0)
                            };

                            mu_x += weight * rx;
                            mu_y += weight * ty;
                            ex2 += weight * rx * rx;
                            ey2 += weight * ty * ty;
                            exy += weight * rx * ty;
                        }
                    }

                    let sigma_x_sq = ex2 - mu_x * mu_x;
                    let sigma_y_sq = ey2 - mu_y * mu_y;
                    let sigma_xy = exy - mu_x * mu_y;

                    let a = 2.0 * mu_x * mu_y + SSIM_C1;
                    let b = 2.0 * sigma_xy + SSIM_C2;
                    let c = mu_x * mu_x + mu_y * mu_y + SSIM_C1;
                    let d = sigma_x_sq + sigma_y_sq + SSIM_C2;

                    let ssim = (a * b) / (c * d);

                    ensure!(
                        ssim.is_finite(),
                        "SSIM became non-finite at ({x}, {y}), channel {channel}",
                    );

                    stats[center_index][channel] = SsimChannelStats {
                        mu_x,
                        mu_y,
                        sigma_x_sq,
                        sigma_y_sq,
                        sigma_xy,
                    };

                    ssim_sum += ssim;
                }

                l1_sum += (rendered[center_index][0] - target[center_index][0]).abs()
                    + (rendered[center_index][1] - target[center_index][1]).abs()
                    + (rendered[center_index][2] - target[center_index][2]).abs();
            }
        }

        let l1 = l1_sum * normalization;
        let ssim = ssim_sum * normalization;

        let loss = (1.0 - lambda_dssim) * l1 + lambda_dssim * (1.0 - ssim);

        ensure!(loss.is_finite(), "combined L1 + DSSIM loss is non-finite");

        let mut gradient = vec![[0.0_f32; 3]; pixel_count];

        for y in 0..size.y {
            for x in 0..size.x {
                let sample_index = image_index(size, x, y);

                for channel in 0..3 {
                    let rendered_value = rendered[sample_index][channel];
                    let target_value = target[sample_index][channel];

                    let l1_gradient = (1.0 - lambda_dssim)
                        * sign_zero(rendered_value - target_value)
                        * normalization;

                    let mut ssim_derivative_sum = 0.0_f32;

                    for center_dy in -SSIM_RADIUS..=SSIM_RADIUS {
                        for center_dx in -SSIM_RADIUS..=SSIM_RADIUS {
                            let center_x = i64::from(x) + i64::from(center_dx);
                            let center_y = i64::from(y) + i64::from(center_dy);

                            if center_x < 0
                                || center_y < 0
                                || center_x >= i64::from(size.x)
                                || center_y >= i64::from(size.y)
                            {
                                continue;
                            }

                            let weight = window[window_index(-center_dx, -center_dy)];

                            let center_index = image_index(size, center_x as u32, center_y as u32);

                            let s = stats[center_index][channel];

                            let a = 2.0 * s.mu_x * s.mu_y + SSIM_C1;
                            let b = 2.0 * s.sigma_xy + SSIM_C2;
                            let c = s.mu_x * s.mu_x + s.mu_y * s.mu_y + SSIM_C1;
                            let d = s.sigma_x_sq + s.sigma_y_sq + SSIM_C2;

                            let numerator = a * b;
                            let denominator = c * d;

                            let da = 2.0 * s.mu_y * weight;
                            let db = 2.0 * weight * (target_value - s.mu_y);
                            let dc = 2.0 * s.mu_x * weight;
                            let dd = 2.0 * weight * (rendered_value - s.mu_x);

                            let d_numerator = da * b + a * db;
                            let d_denominator = dc * d + c * dd;

                            let derivative = (d_numerator * denominator
                                - numerator * d_denominator)
                                / (denominator * denominator);

                            ensure!(derivative.is_finite(), "SSIM derivative became non-finite",);

                            ssim_derivative_sum += derivative;
                        }
                    }

                    let dssim_gradient = -lambda_dssim * ssim_derivative_sum * normalization;

                    gradient[sample_index][channel] = l1_gradient + dssim_gradient;
                }
            }
        }

        Ok((loss, gradient))
    }

    pub fn l1_dssim_loss(
        rendered: &[[f32; 3]],
        target: &[[f32; 3]],
        size: UVec2,
        lambda_dssim: f32,
    ) -> Result<f32> {
        Ok(l1_dssim_loss_and_gradient(rendered, target, size, lambda_dssim)?.0)
    }

    fn validate_inputs(
        rendered: &[[f32; 3]],
        target: &[[f32; 3]],
        size: UVec2,
        lambda_dssim: f32,
    ) -> Result<()> {
        ensure!(size.x > 0 && size.y > 0, "loss image size must be non-zero");

        let expected_len = usize::try_from(u64::from(size.x) * u64::from(size.y))?;

        ensure!(
            rendered.len() == expected_len,
            "rendered image size mismatch"
        );
        ensure!(target.len() == expected_len, "target image size mismatch");

        ensure!(
            lambda_dssim.is_finite() && (0.0..=1.0).contains(&lambda_dssim),
            "lambda_dssim must be finite and in [0, 1]",
        );

        Ok(())
    }

    fn gaussian_window_2d() -> [f32; 121] {
        let mut one_d = [0.0_f32; 11];
        let mut sum = 0.0_f32;

        for (index, component_value) in one_d.iter_mut().enumerate().take(11) {
            let x = index as f32 - SSIM_RADIUS as f32;
            let value = (-(x * x) / (2.0 * SSIM_SIGMA * SSIM_SIGMA)).exp();

            *component_value = value;
            sum += value;
        }

        for value in &mut one_d {
            *value /= sum;
        }

        let mut window = [0.0_f32; 121];

        for y in 0..11 {
            for x in 0..11 {
                window[y * 11 + x] = one_d[y] * one_d[x];
            }
        }

        window
    }

    fn image_index(size: UVec2, x: u32, y: u32) -> usize {
        y as usize * size.x as usize + x as usize
    }

    fn window_index(offset_x: i32, offset_y: i32) -> usize {
        let x = offset_x + SSIM_RADIUS;
        let y = offset_y + SSIM_RADIUS;

        y as usize * 11 + x as usize
    }

    fn sign_zero(value: f32) -> f32 {
        if value > 0.0 {
            1.0
        } else if value < 0.0 {
            -1.0
        } else {
            0.0
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn identical_images_have_zero_l1_dssim_loss() -> Result<()> {
            let size = UVec2::new(4, 3);

            let image = vec![
                [0.1, 0.2, 0.3],
                [0.2, 0.3, 0.4],
                [0.3, 0.4, 0.5],
                [0.4, 0.5, 0.6],
                [0.5, 0.4, 0.3],
                [0.6, 0.5, 0.4],
                [0.7, 0.6, 0.5],
                [0.8, 0.7, 0.6],
                [0.2, 0.4, 0.6],
                [0.3, 0.5, 0.7],
                [0.4, 0.6, 0.8],
                [0.5, 0.7, 0.9],
            ];

            let (loss, gradient) =
                l1_dssim_loss_and_gradient(&image, &image, size, DEFAULT_LAMBDA_DSSIM)?;

            assert!(loss.abs() <= 1e-5, "loss={loss}");

            assert!(gradient.iter().flatten().all(|value| value.abs() <= 1e-4),);

            Ok(())
        }

        #[test]
        fn zero_lambda_matches_plain_l1() -> Result<()> {
            let size = UVec2::new(2, 1);

            let rendered = vec![[0.2, 0.4, 0.6], [0.8, 0.3, 0.1]];

            let target = vec![[0.1, 0.5, 0.6], [0.4, 0.2, 0.3]];

            let (loss, gradient) = l1_dssim_loss_and_gradient(&rendered, &target, size, 0.0)?;

            let expected_loss = (0.1 + 0.1 + 0.0 + 0.4 + 0.1 + 0.2) / 6.0;

            assert!((loss - expected_loss).abs() <= 1e-6);

            let scale = 1.0 / 6.0;

            assert_eq!(
                gradient,
                vec![[scale, -scale, 0.0], [scale, scale, -scale],],
            );

            Ok(())
        }

        #[test]
        fn l1_dssim_gradient_matches_finite_difference() -> Result<()> {
            let size = UVec2::new(4, 3);

            let mut rendered = vec![
                [0.15, 0.25, 0.35],
                [0.22, 0.31, 0.48],
                [0.37, 0.46, 0.51],
                [0.43, 0.58, 0.64],
                [0.52, 0.41, 0.32],
                [0.64, 0.53, 0.47],
                [0.71, 0.62, 0.56],
                [0.82, 0.74, 0.68],
                [0.24, 0.45, 0.63],
                [0.34, 0.56, 0.72],
                [0.45, 0.67, 0.81],
                [0.57, 0.78, 0.88],
            ];

            let target = vec![
                [0.10, 0.20, 0.30],
                [0.20, 0.30, 0.40],
                [0.30, 0.40, 0.50],
                [0.40, 0.50, 0.60],
                [0.50, 0.40, 0.30],
                [0.60, 0.50, 0.40],
                [0.70, 0.60, 0.50],
                [0.80, 0.70, 0.60],
                [0.20, 0.40, 0.60],
                [0.30, 0.50, 0.70],
                [0.40, 0.60, 0.80],
                [0.50, 0.70, 0.90],
            ];

            let (_, analytic_gradient) =
                l1_dssim_loss_and_gradient(&rendered, &target, size, DEFAULT_LAMBDA_DSSIM)?;

            let pixel = 5;
            let channel = 1;
            let epsilon = 1e-3;

            rendered[pixel][channel] += epsilon;
            let loss_plus = l1_dssim_loss(&rendered, &target, size, DEFAULT_LAMBDA_DSSIM)?;

            rendered[pixel][channel] -= 2.0 * epsilon;
            let loss_minus = l1_dssim_loss(&rendered, &target, size, DEFAULT_LAMBDA_DSSIM)?;

            let finite_difference = (loss_plus - loss_minus) / (2.0 * epsilon);

            let analytic = analytic_gradient[pixel][channel];

            assert!(
                (analytic - finite_difference).abs() <= 2e-3,
                "analytic={analytic}, finite_difference={finite_difference}",
            );

            Ok(())
        }
    }
}
