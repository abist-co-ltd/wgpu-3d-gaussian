const WORKGROUP_SIZE: u32 = 256u;

struct PreprocessOutput {
    conic_opacity: vec4<f32>,
    color_radius: vec4<f32>,
    tile_rect: vec4<u32>,
    uv_depth: vec3<f32>,
    gaussian_id: u32,
};

struct TotalPairs {
    raw_total_pairs: u32,
    sort_pair_count: u32,
    visible_count: u32,
    overflow: u32,
};

struct GaussianGradient {
    color_opacity: vec4<f32>,
    uv_conic_ab: vec4<f32>,
    conic_c_cov2d: vec4<f32>,
};

@group(0) @binding(0)
var<storage, read> preprocess_outputs: array<PreprocessOutput>;

@group(0) @binding(1)
var<storage, read> total_pairs: TotalPairs;

@group(0) @binding(2)
var<storage, read_write> gaussian_gradients: array<GaussianGradient>;

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
) {
    let visible_id = global_id.x;

    if visible_id >= total_pairs.visible_count {
        return;
    }

    let preprocess = preprocess_outputs[visible_id];

    let gaussian_id = preprocess.gaussian_id;

    let conic = preprocess.conic_opacity.xyz;

    // Q = [[a, b], [b, c]]
    let a = conic.x;
    let b = conic.y;
    let c = conic.z;

    let gradient = gaussian_gradients[gaussian_id];

    let conic_gradient = vec3<f32>(
        gradient.uv_conic_ab.z,
        gradient.uv_conic_ab.w,
        gradient.conic_c_cov2d.x,
    );

    let grad_a = conic_gradient.x;
    let grad_b = conic_gradient.y;
    let grad_c = conic_gradient.z;

    // Q = Cov2d^-1
    //
    // dL/dCov2d =
    //     -Q^T * dL/dQ * Q^T
    let covariance_a_gradient = -(a * a * grad_a
        + a * b * grad_b
        + b * b * grad_c);

    let covariance_b_gradient = -(2.0 * a * b * grad_a
        + (a * c + b * b) * grad_b
        + 2.0 * b * c * grad_c);

    let covariance_c_gradient = -(b * b * grad_a
        + b * c * grad_b
        + c * c * grad_c);

    gaussian_gradients[gaussian_id].conic_c_cov2d = vec4<f32>(
        gaussian_gradients[gaussian_id].conic_c_cov2d.x,
        covariance_a_gradient,
        covariance_b_gradient,
        covariance_c_gradient,
    );
}