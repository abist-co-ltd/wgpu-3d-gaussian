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

@group(0) @binding(0)
var<uniform> params: ImageLossParams;

@group(0) @binding(1)
var<storage, read> horizontal_moments: array<SsimHorizontalMoments>;

@group(0) @binding(2)
var<storage, read_write> loss_partials: array<f32>;

var<workgroup> loss_scratch: array<f32, 256>;

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let width = params.screen_size.x;
    let height = params.screen_size.y;
    let pixel_count = width * height;
    let pixel_index = global_id.x;

    var pixel_loss = 0.0;

    if pixel_index < pixel_count {
        let x = pixel_index % width;
        let y = i32(pixel_index / width);

        var mu_x = vec3<f32>(0.0);
        var mu_y = vec3<f32>(0.0);
        var ex2 = vec3<f32>(0.0);
        var ey2 = vec3<f32>(0.0);
        var exy = vec3<f32>(0.0);

        // The vertical 11-tap convolution uses zero padding beyond the image boundary.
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

        let ssim = (a * b) / (c * d);

        let normalization = 1.0 / (3.0 * f32(pixel_count));

        pixel_loss = params.lambda_dssim
            * (3.0
                - ssim.x
                - ssim.y
                - ssim.z)
            * normalization;
    }

    // One writer per workgroup; no global atomic contention or subgroup-size assumptions.
    loss_scratch[local_index] = pixel_loss;
    workgroupBarrier();
    for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride /= 2u) {
        if local_index < stride {
            loss_scratch[local_index] += loss_scratch[local_index + stride];
        }
        workgroupBarrier();
    }
    if local_index == 0u {
        loss_partials[workgroup_id.x] = loss_scratch[0];
    }
}
