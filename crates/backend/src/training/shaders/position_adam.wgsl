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

struct Gaussian3d {
    position: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    _pad0: u32,
    rotation: vec4<f32>,
    sh: array<f32, 48>,
};

struct PositionGradient {
    x: f32,
    y: f32,
    z: f32,
    _pad: f32,
};

@group(0)
@binding(0)
var<uniform> params: AdamParams;

@group(0)
@binding(1)
var<storage, read_write> gaussians: array<Gaussian3d>;

@group(0)
@binding(2)
var<storage, read> position_gradients: array<PositionGradient>;

@group(0)
@binding(3)
var<storage, read_write> first_moment: array<vec4<f32>>;

@group(0)
@binding(4)
var<storage, read_write> second_moment: array<vec4<f32>>;

@compute
@workgroup_size(WORKGROUP_SIZE)
fn main(
    @builtin(global_invocation_id) global_id: vec3<u32>,
) {
    let gaussian_id = global_id.x;

    if gaussian_id >= params.gaussian_count {
        return;
    }

    let gradient = vec4<f32>(
        position_gradients[gaussian_id].x,
        position_gradients[gaussian_id].y,
        position_gradients[gaussian_id].z,
        0.0,
    );

    let m = params.beta1 * first_moment[gaussian_id]
        + (1.0 - params.beta1) * gradient;

    let v = params.beta2 * second_moment[gaussian_id]
        + (1.0 - params.beta2) * gradient * gradient;

    first_moment[gaussian_id] = m;
    second_moment[gaussian_id] = v;

    let m_hat = m / params.beta1_correction;

    let v_hat = v / params.beta2_correction;

    let update = params.learning_rate
        * m_hat
        / (sqrt(v_hat) + vec4<f32>(params.epsilon));

    gaussians[gaussian_id].position -= update.xyz;
}