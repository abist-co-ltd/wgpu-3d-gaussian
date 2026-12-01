const WORKGROUP_SIZE: u32 = 256u;

struct AdamParams {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    beta1_correction: f32,
    beta2_correction: f32,
    gaussian_count: u32,
    _pad: u32,
};

struct GaussianGradient {
    color_opacity: vec4<f32>,
    uv_conic_ab: vec4<f32>,
    conic_c_cov2d: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> params: AdamParams;

@group(0) @binding(1)
var<storage, read_write> sh_dc: array<vec4<f32>>;

@group(0) @binding(2)
var<storage, read> gaussian_gradients: array<GaussianGradient>;

@group(0) @binding(3)
var<storage, read_write> first_moment: array<vec4<f32>>;

@group(0) @binding(4)
var<storage, read_write> second_moment: array<vec4<f32>>;

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(global_invocation_id) gid: vec3<u32>,
) {
    let index = gid.x;

    if index >= params.gaussian_count {
        return;
    }

    let gradient = vec4<f32>(
        gaussian_gradients[index].color_opacity.xyz,
        0.0,
    );

    let old_m = first_moment[index];
    let old_v = second_moment[index];

    let m = params.beta1 * old_m
        + (1.0 - params.beta1) * gradient;

    let v = params.beta2 * old_v
        + (1.0 - params.beta2) * gradient * gradient;

    first_moment[index] = m;
    second_moment[index] = v;

    let m_hat = m / params.beta1_correction;
    let v_hat = v / params.beta2_correction;

    let update = params.learning_rate
        * m_hat
        / (sqrt(v_hat) + vec4<f32>(params.epsilon));

    sh_dc[index] -= update;
}