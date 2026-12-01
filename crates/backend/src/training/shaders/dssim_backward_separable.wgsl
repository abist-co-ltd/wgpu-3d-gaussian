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
var<storage, read> rendered_pixels: array<vec4<f32>>;

@group(0) @binding(2)
var target_tex: texture_2d<f32>;

@group(0) @binding(3)
var<storage, read> horizontal: array<SsimBackwardCoefficients>;

@group(0) @binding(4)
var<storage, read_write> pixel_gradients: array<vec4<f32>>;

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

    var blurred_mu_x = vec3<f32>(0.0);
    var blurred_ex2 = vec3<f32>(0.0);
    var blurred_exy = vec3<f32>(0.0);

    for (var dy: i32 = -5; dy <= 5; dy += 1) {
        let sample_y = y + dy;

        if sample_y < 0 || sample_y >= i32(height) {
            continue;
        }

        let weight = SSIM_KERNEL[u32(dy + 5)];
        let sample_index = u32(sample_y) * width + x;

        let value = horizontal[sample_index];

        blurred_mu_x += weight * value.mu_x.xyz;
        blurred_ex2 += weight * value.ex2.xyz;
        blurred_exy += weight * value.exy.xyz;
    }

    let rendered = rendered_pixels[pixel_index].xyz;

    let target_color = textureLoad(
        target_tex,
        vec2<i32>(i32(x), y),
        0,
    ).xyz;

    // mu_x = G*x, E[x^2] = G*x^2, E[xy] = G*(x*y).
    // Thus dSSIM/dx = G^T*dSSIM/dmu_x
    //     + 2*x*(G^T*dSSIM/dE[x^2]) + y*(G^T*dSSIM/dE[xy]).
    // The Gaussian kernel is symmetric, so G^T = G.
    let d_ssim_d_rendered = blurred_mu_x
        + 2.0 * rendered * blurred_ex2
        + target_color * blurred_exy;

    let normalization = 1.0 / (3.0 * f32(pixel_count));

    /*
     * loss = lambda * (1 - mean(SSIM))
     */
    let dssim_gradient = -params.lambda_dssim
        * d_ssim_d_rendered
        * normalization;

    let current = pixel_gradients[pixel_index];

    pixel_gradients[pixel_index] = vec4<f32>(
        current.xyz + dssim_gradient,
        0.0,
    );
}
