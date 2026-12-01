const WORKGROUP_SIZE: u32 = 256u;

const SSIM_C1: f32 = 0.0001;
const SSIM_C2: f32 = 0.0009;

const SSIM_KERNEL: array<f32, 11> = array<f32, 11>(
    0.0010283801,
    0.0075987582,
    0.0360007733,
    0.1093606874,
    0.2130055428,
    0.2660117149,
    0.2130055428,
    0.1093606874,
    0.0360007733,
    0.0075987582,
    0.0010283801,
);

struct ImageLossParams {
    screen_size: vec2<u32>,
    lambda_dssim: f32,
    _pad: u32,
};

struct SsimHorizontalMoments {
    mu_x: vec4<f32>,
    mu_y: vec4<f32>,
    ex2: vec4<f32>,
    ey2: vec4<f32>,
    exy: vec4<f32>,
};

struct SsimBackwardCoefficients {
    mu_x: vec4<f32>,
    ex2: vec4<f32>,
    exy: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: ImageLossParams;

@group(0) @binding(1)
var<storage, read> horizontal_moments: array<SsimHorizontalMoments>;

@group(0) @binding(2)
var<storage, read_write> coefficients: array<SsimBackwardCoefficients>;

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
) {
    let width = params.screen_size.x;
    let height = params.screen_size.y;
    let pixel_count = width * height;
    let pixel_index = global_id.x;

    if pixel_index >= pixel_count {
        return;
    }

    let x = pixel_index % width;
    let y = i32(pixel_index / width);

    // Convolve horizontal moments vertically to obtain the full 11x11 local moments.
    var mu_x = vec3<f32>(0.0);
    var mu_y = vec3<f32>(0.0);
    var ex2 = vec3<f32>(0.0);
    var ey2 = vec3<f32>(0.0);
    var exy = vec3<f32>(0.0);

    for (var dy: i32 = -5; dy <= 5; dy += 1) {
        let sample_y = y + dy;

        if sample_y < 0 || sample_y >= i32(height) {
            continue;
        }

        let weight = SSIM_KERNEL[u32(dy + 5)];

        let sample_index = u32(sample_y) * width + x;

        let h = horizontal_moments[sample_index];

        mu_x += weight * h.mu_x.xyz;
        mu_y += weight * h.mu_y.xyz;
        ex2 += weight * h.ex2.xyz;
        ey2 += weight * h.ey2.xyz;
        exy += weight * h.exy.xyz;
    }

    // SSIM = (A*B)/(C*D), where
    // A = 2*mu_x*mu_y + C1, B = 2*sigma_xy + C2,
    // C = mu_x^2 + mu_y^2 + C1, D = sigma_x^2 + sigma_y^2 + C2.
    // Store derivatives with respect to mu_x, E[x^2], and E[xy] at each SSIM center.
    // The adjoint convolution in the next passes maps them back to input pixels.
    let sigma_x_sq = ex2 - mu_x * mu_x;

    let sigma_y_sq = ey2 - mu_y * mu_y;

    let sigma_xy = exy - mu_x * mu_y;

    let a = 2.0 * mu_x * mu_y
        + vec3<f32>(SSIM_C1);

    let b = 2.0 * sigma_xy
        + vec3<f32>(SSIM_C2);

    let c = mu_x * mu_x
        + mu_y * mu_y
        + vec3<f32>(SSIM_C1);

    let d = sigma_x_sq
        + sigma_y_sq
        + vec3<f32>(SSIM_C2);

    let numerator = a * b;
    let denominator = c * d;
    let denominator_sq = denominator * denominator;

    // Treating mu_x as independent while holding raw moments fixed:
    // dA/dmu_x = 2*mu_y, dB/dmu_x = -2*mu_y,
    // dC/dmu_x = 2*mu_x, dD/dmu_x = -2*mu_x.
    let d_numerator_mu = (2.0 * mu_y) * b
        + a * (-2.0 * mu_y);

    let d_denominator_mu = (2.0 * mu_x) * d
        + c * (-2.0 * mu_x);

    let d_ssim_d_mu_x = (d_numerator_mu * denominator
            - numerator * d_denominator_mu)
        / denominator_sq;

    // E[x^2] enters D with coefficient one.
    let d_ssim_d_ex2 = -(numerator * c)
        / denominator_sq;

    // E[xy] enters B with coefficient two.
    let d_ssim_d_exy = (2.0 * a) / denominator;

    var output: SsimBackwardCoefficients;

    output.mu_x = vec4<f32>(d_ssim_d_mu_x, 0.0);

    output.ex2 = vec4<f32>(d_ssim_d_ex2, 0.0);

    output.exy = vec4<f32>(d_ssim_d_exy, 0.0);

    coefficients[pixel_index] = output;
}
