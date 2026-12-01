const WORKGROUP_SIZE: u32 = 256u;

struct ImageLossParams {
    screen_size: vec2<u32>,
    lambda_dssim: f32,
    _pad: u32,
};

@group(0) @binding(0)
var<uniform> params: ImageLossParams;

@group(0) @binding(1)
var<storage, read> rendered_pixels: array<vec4<f32>>;

@group(0) @binding(2)
var target_tex: texture_2d<f32>;

@group(0) @binding(3)
var<storage, read_write> pixel_gradients: array<vec4<f32>>;

@group(0) @binding(4)
var<storage, read_write> loss_partials: array<f32>;

var<workgroup> loss_scratch: array<f32, 256>;

fn sign_zero(value: f32) -> f32 {
    if value > 0.0 {
        return 1.0;
    }

    if value < 0.0 {
        return -1.0;
    }

    return 0.0;
}

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
    @builtin(local_invocation_index)
    local_index: u32,
) {
    let width = params.screen_size.x;

    let height = params.screen_size.y;

    let pixel_count = width * height;

    let pixel_index = global_id.x;

    let valid_pixel = pixel_index < pixel_count;

    // Out-of-range lanes contribute zero and still participate in every barrier.
    var pixel_loss = 0.0;

    if valid_pixel {
        let x = pixel_index % width;

        let y = pixel_index / width;

        let rendered = rendered_pixels[pixel_index].xyz;

        let target_color = textureLoad(
            target_tex,
            vec2<i32>(
                i32(x),
                i32(y),
            ),
            0,
        ).xyz;

        let normalization = 1.0
                / (3.0
                    * f32(pixel_count));

        let difference = rendered - target_color;

        // This pass contributes (1 - lambda_dssim) * L1; lambda_dssim = 0 recovers pure L1 training.
        let l1_weight = 1.0
                - params.lambda_dssim;

        pixel_loss = (abs(difference.x)
                + abs(difference.y)
                + abs(difference.z))
            * normalization
            * l1_weight;

        /*
         * dL / dRenderedRGB
         */
        let gradient = vec3<f32>(
            sign_zero(
                difference.x,
            ),
            sign_zero(
                difference.y,
            ),
            sign_zero(
                difference.z,
            ),
        )
            * normalization
            * l1_weight;

        pixel_gradients[pixel_index] = vec4<f32>(
            gradient,
            0.0,
        );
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
