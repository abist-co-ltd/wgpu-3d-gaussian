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

    // wxyz
    rotation: vec4<f32>,
    sh: array<f32, 48>,
};

struct Cov3dGradient {
    // xx, xy, xz, yy
    upper0: vec4<f32>,

    // yz, zz, reserved, reserved
    upper1: vec4<f32>,
};

struct RotationGradient {
    // wxyz
    value: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> gaussians: array<Gaussian3d>;

@group(0) @binding(2)
var<storage, read> cov3d_gradients: array<Cov3dGradient>;

@group(0) @binding(3)
var<storage, read_write> rotation_gradients: array<RotationGradient>;

fn multiply_symmetric(
    direction: vec3<f32>,
    g00: f32,
    g01: f32,
    g02: f32,
    g11: f32,
    g12: f32,
    g22: f32,
) -> vec3<f32> {
    return vec3<f32>(
        g00 * direction.x
            + g01 * direction.y
            + g02 * direction.z,
        g01 * direction.x
            + g11 * direction.y
            + g12 * direction.z,
        g02 * direction.x
            + g12 * direction.y
            + g22 * direction.z,
    );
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

    if gaussian_id >= scene.gaussian_count {
        return;
    }

    let gaussian = gaussians[gaussian_id];

    let q_raw = gaussian.rotation;

    let q_norm_squared = dot(q_raw, q_raw);

    if q_norm_squared < 1e-12 {
        rotation_gradients[gaussian_id].value = vec4<f32>(0.0);

        return;
    }

    let q_norm = sqrt(q_norm_squared);

    let q = q_raw / q_norm;

    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;

    // Match the columns of the forward rotation matrix.
    let r0 = vec3<f32>(
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y + w * z),
        2.0 * (x * z - w * y),
    );

    let r1 = vec3<f32>(
        2.0 * (x * y - w * z),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z + w * x),
    );

    let r2 = vec3<f32>(
        2.0 * (x * z + w * y),
        2.0 * (y * z - w * x),
        1.0 - 2.0 * (x * x + y * y),
    );

    let cov_gradient = cov3d_gradients[gaussian_id];

    let g00 = cov_gradient.upper0.x;
    let g01 = cov_gradient.upper0.y;
    let g02 = cov_gradient.upper0.z;
    let g11 = cov_gradient.upper0.w;
    let g12 = cov_gradient.upper1.x;
    let g22 = cov_gradient.upper1.y;

    let scale_squared = exp(2.0 * gaussian.scale);

    // dL/dR = 2 G R D
    let grad_r0 = 2.0
        * scale_squared.x
        * multiply_symmetric(
        r0,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    let grad_r1 = 2.0
        * scale_squared.y
        * multiply_symmetric(
        r1,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    let grad_r2 = 2.0
        * scale_squared.z
        * multiply_symmetric(
        r2,
        g00,
        g01,
        g02,
        g11,
        g12,
        g22,
    );

    let dr0_dw = vec3<f32>(0.0, 2.0 * z, -2.0 * y);

    let dr1_dw = vec3<f32>(-2.0 * z, 0.0, 2.0 * x);

    let dr2_dw = vec3<f32>(2.0 * y, -2.0 * x, 0.0);

    let dr0_dx = vec3<f32>(0.0, 2.0 * y, 2.0 * z);

    let dr1_dx = vec3<f32>(2.0 * y, -4.0 * x, 2.0 * w);

    let dr2_dx = vec3<f32>(2.0 * z, -2.0 * w, -4.0 * x);

    let dr0_dy = vec3<f32>(-4.0 * y, 2.0 * x, -2.0 * w);

    let dr1_dy = vec3<f32>(2.0 * x, 0.0, 2.0 * z);

    let dr2_dy = vec3<f32>(2.0 * w, 2.0 * z, -4.0 * y);

    let dr0_dz = vec3<f32>(-4.0 * z, 2.0 * w, 2.0 * x);

    let dr1_dz = vec3<f32>(-2.0 * w, -4.0 * z, 2.0 * y);

    let dr2_dz = vec3<f32>(2.0 * x, 2.0 * y, 0.0);

    let normalized_gradient = vec4<f32>(
        dot(grad_r0, dr0_dw)
                + dot(grad_r1, dr1_dw)
                + dot(grad_r2, dr2_dw),
        dot(grad_r0, dr0_dx)
                + dot(grad_r1, dr1_dx)
                + dot(grad_r2, dr2_dx),
        dot(grad_r0, dr0_dy)
                + dot(grad_r1, dr1_dy)
                + dot(grad_r2, dr2_dy),
        dot(grad_r0, dr0_dz)
                + dot(grad_r1, dr1_dz)
                + dot(grad_r2, dr2_dz),
    );

    let raw_gradient = (normalized_gradient
        - q * dot(q, normalized_gradient)) / q_norm;

    rotation_gradients[gaussian_id].value = raw_gradient;
}