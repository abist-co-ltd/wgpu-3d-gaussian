const WORKGROUP_SIZE: u32 = 256u;

struct GaussianGradient {
    color_opacity: vec4<f32>,

    // xy: pixel-space UV gradient
    // zw: conic gradient
    uv_conic_ab: vec4<f32>,
    conic_c_cov2d: vec4<f32>,
};

struct DensificationStats {
    gradient_sum: f32,
    sample_count: u32,
};

struct DensificationStatsParams {
    screen_size: vec2<u32>,
};

struct PreprocessOutput {
    conic_opacity: vec4<f32>,
    color_radius: vec4<f32>,
    tile_rect: vec4<u32>,
    uv_depth: vec3<f32>,
    gaussian_id: u32,
};

@group(0)
@binding(0)
var<storage, read> visible_count: array<u32>;

@group(0)
@binding(1)
var<storage, read> preprocess_outputs: array<PreprocessOutput>;

@group(0)
@binding(2)
var<storage, read> gaussian_gradients: array<GaussianGradient>;

@group(0)
@binding(3)
var<storage, read_write> stats: array<DensificationStats>;

@group(0)
@binding(4)
var<uniform> params: DensificationStatsParams;

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
) {
    let visible_index = global_id.x;

    if visible_index >= visible_count[0] {
        return;
    }

    // Preprocessing compacts visible Gaussians; recover the original ID before indexing persistent statistics.
    let gaussian_id = preprocess_outputs[visible_index].gaussian_id;

    // Convert pixel-space derivatives to NDC before accumulating the norm:
    // dL/dndc.x = dL/dpixel.x * width/2
    // dL/dndc.y = dL/dpixel.y * height/2.
    let pixel_gradient = gaussian_gradients[gaussian_id].uv_conic_ab.xy;

    let screen_scale = vec2<f32>(
        0.5 * f32(params.screen_size.x),
        0.5 * f32(params.screen_size.y),
    );

    let densification_gradient = pixel_gradient * screen_scale;

    stats[gaussian_id].gradient_sum += length(densification_gradient);

    stats[gaussian_id].sample_count += 1u;
}