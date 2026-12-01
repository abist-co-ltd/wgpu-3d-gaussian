const WORKGROUP_SIZE: u32 = 256u;

struct SceneUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_pos: vec3<f32>,
    gaussian_count: u32,
    screen_size: vec2<u32>,
    near_far: vec2<f32>,
    tan_fov: vec2<f32>,
    time: f32,
    _pad0: u32,
};

struct Gaussian3d {
    position: vec3<f32>,
    opacity: f32,
    scale: vec3<f32>,
    _pad0: u32,
    rotation: vec4<f32>,
    sh: array<f32, 48>,
};

struct Cov3dGradient {
    // xx, xy, xz, yy
    upper0: vec4<f32>,

    // yz, zz, reserved, reserved
    upper1: vec4<f32>,
};

struct ScaleGradient {
    value: vec3<f32>,
    _pad: f32,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> gaussians: array<Gaussian3d>;

@group(0) @binding(2)
var<storage, read> cov3d_gradients: array<Cov3dGradient>;

@group(0) @binding(3)
var<storage, read_write> scale_gradients: array<ScaleGradient>;

fn quat_to_mat3_wxyz(
    q_raw: vec4<f32>,
) -> mat3x3<f32> {
    let q = normalize(q_raw);

    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;

    let x2 = x + x;
    let y2 = y + y;
    let z2 = z + z;

    let xx = x * x2;
    let yy = y * y2;
    let zz = z * z2;

    let xy = x * y2;
    let xz = x * z2;
    let yz = y * z2;

    let wx = w * x2;
    let wy = w * y2;
    let wz = w * z2;

    return mat3x3<f32>(
        vec3<f32>(
            1.0 - (yy + zz),
            xy + wz,
            xz - wy,
        ),
        vec3<f32>(
            xy - wz,
            1.0 - (xx + zz),
            yz + wx,
        ),
        vec3<f32>(
            xz + wy,
            yz - wx,
            1.0 - (xx + yy),
        ),
    );
}

fn symmetric_quadratic_form(
    direction: vec3<f32>,
    g00: f32,
    g01: f32,
    g02: f32,
    g11: f32,
    g12: f32,
    g22: f32,
) -> f32 {
    return g00 * direction.x * direction.x
        + 2.0
            * g01
            * direction.x
            * direction.y
        + 2.0
            * g02
            * direction.x
            * direction.z
        + g11
            * direction.y
            * direction.y
        + 2.0
            * g12
            * direction.y
            * direction.z
        + g22
            * direction.z
            * direction.z;
}

@compute @workgroup_size(
    WORKGROUP_SIZE,
    1,
    1,
)
fn main(
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
) {
    let gaussian_id = global_id.x;

    if gaussian_id
        >= scene.gaussian_count {
        return;
    }

    let gaussian = gaussians[gaussian_id];

    let cov_gradient = cov3d_gradients[gaussian_id];

    let g00 = cov_gradient.upper0.x;

    let g01 = cov_gradient.upper0.y;

    let g02 = cov_gradient.upper0.z;

    let g11 = cov_gradient.upper0.w;

    let g12 = cov_gradient.upper1.x;

    let g22 = cov_gradient.upper1.y;

    let rotation = quat_to_mat3_wxyz(
        gaussian.rotation,
    );

    let r0 = rotation[0];
    let r1 = rotation[1];
    let r2 = rotation[2];

    let scale = exp(gaussian.scale);

    let scale_squared = scale * scale;

    let x_projection = symmetric_quadratic_form(
        r0,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    let y_projection = symmetric_quadratic_form(
        r1,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    let z_projection = symmetric_quadratic_form(
        r2,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    // d(exp(l)^2)/dl
    // = 2 * exp(l)^2
    let log_scale_gradient = 2.0
        * scale_squared
        * vec3<f32>(
        x_projection,
        y_projection,
        z_projection,
    );

    scale_gradients[gaussian_id].value = log_scale_gradient;

    scale_gradients[gaussian_id]._pad = 0.0;
}