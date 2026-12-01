const WORKGROUP_SIZE: u32 = 256u;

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

struct SsimBackwardCoefficients {
    mu_x: vec4<f32>,
    ex2: vec4<f32>,
    exy: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: ImageLossParams;

@group(0) @binding(1)
var<storage, read> coefficients: array<SsimBackwardCoefficients>;

@group(0) @binding(2)
var<storage, read_write> horizontal: array<SsimBackwardCoefficients>;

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

    let x = i32(pixel_index % width);
    let y = pixel_index / width;

    var mu_x = vec3<f32>(0.0);
    var ex2 = vec3<f32>(0.0);
    var exy = vec3<f32>(0.0);

    // The Gaussian kernel is symmetric, so its adjoint uses the same horizontal convolution.
    for (var dx: i32 = -5; dx <= 5; dx += 1) {
        let sample_x = x + dx;

        if sample_x < 0 || sample_x >= i32(width) {
            continue;
        }

        let weight = SSIM_KERNEL[u32(dx + 5)];
        let sample_index = y * width + u32(sample_x);
        let value = coefficients[sample_index];

        mu_x += weight * value.mu_x.xyz;
        ex2 += weight * value.ex2.xyz;
        exy += weight * value.exy.xyz;
    }

    var output: SsimBackwardCoefficients;
    output.mu_x = vec4<f32>(mu_x, 0.0);
    output.ex2 = vec4<f32>(ex2, 0.0);
    output.exy = vec4<f32>(exy, 0.0);

    horizontal[pixel_index] = output;
}
