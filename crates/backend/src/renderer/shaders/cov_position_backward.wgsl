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

struct GaussianGradient {
    color_opacity: vec4<f32>,
    uv_conic_ab: vec4<f32>,

    // x: conic c
    // y: cov2d A
    // z: cov2d B
    // w: cov2d C
    conic_c_cov2d: vec4<f32>,
};

struct PositionGradient {
    value: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> gaussians: array<Gaussian3d>;

@group(0) @binding(2)
var<storage, read> gaussian_gradients: array<GaussianGradient>;

@group(0) @binding(3)
var<storage, read_write> position_gradients: array<PositionGradient>;

fn quat_to_mat3_wxyz(
    q_raw: vec4<f32>,
) -> mat3x3<f32> {
    let q_norm_squared = dot(q_raw, q_raw);

    if q_norm_squared < 1e-12 {
        return mat3x3<f32>(
            vec3<f32>(1.0, 0.0, 0.0),
            vec3<f32>(0.0, 1.0, 0.0),
            vec3<f32>(0.0, 0.0, 1.0),
        );
    }

    let q = q_raw / sqrt(q_norm_squared);

    let w = q.x;
    let x = q.y;
    let y = q.z;
    let z = q.w;

    return mat3x3<f32>(
        vec3<f32>(
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y + w * z),
            2.0 * (x * z - w * y),
        ),
        vec3<f32>(
            2.0 * (x * y - w * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z + w * x),
        ),
        vec3<f32>(
            2.0 * (x * z + w * y),
            2.0 * (y * z - w * x),
            1.0 - 2.0 * (x * x + y * y),
        ),
    );
}

fn compute_cov3d(
    scale_log: vec3<f32>,
    rotation_raw: vec4<f32>,
) -> mat3x3<f32> {
    let rotation = quat_to_mat3_wxyz(rotation_raw);

    let scale = exp(scale_log);

    let scale_squared = scale * scale;

    let diagonal = mat3x3<f32>(
        vec3<f32>(
            scale_squared.x,
            0.0,
            0.0,
        ),
        vec3<f32>(
            0.0,
            scale_squared.y,
            0.0,
        ),
        vec3<f32>(
            0.0,
            0.0,
            scale_squared.z,
        ),
    );

    return rotation
        * diagonal
        * transpose(rotation);
}

fn multiply_symmetric(
    matrix: mat3x3<f32>,
    vector: vec3<f32>,
) -> vec3<f32> {
    return matrix * vector;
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

    let world_position = vec4<f32>(
        gaussian.position,
        1.0,
    );

    let view_position4 = scene.view * world_position;

    // Covariance projection treats the camera forward direction as +Z.
    //
    
    let view_position = vec3<f32>(
        view_position4.x,
        view_position4.y,
        -view_position4.z,
    );

    let x = view_position.x;

    let y = view_position.y;

    let z = view_position.z;

    if z <= scene.near_far.x {
        return;
    }

    let width = f32(scene.screen_size.x);

    let height = f32(scene.screen_size.y);

    let tan_fovx = scene.tan_fov.x;

    let tan_fovy = scene.tan_fov.y;

    let fx = width / (2.0 * tan_fovx);

    // This Jacobian must match the forward projection in preprocess_3d.wgsl.
    let fy = -height / (2.0 * tan_fovy);

    let limx = 1.3 * tan_fovx;

    let limy = 1.3 * tan_fovy;

    let tx = x / z;

    let ty = y / z;

    let clamped_tx = clamp(tx, -limx, limx);

    let clamped_ty = clamp(ty, -limy, limy);

    let inverse_z = 1.0 / z;

    let inverse_z_squared = inverse_z * inverse_z;

    let inverse_z_cubed = inverse_z_squared * inverse_z;

    let j00 = fx * inverse_z;

    let j11 = fy * inverse_z;

    let j02 = -fx
        * clamped_tx
        * inverse_z;

    let j12 = -fy
        * clamped_ty
        * inverse_z;

    let jacobian_row_x = vec3<f32>(
        j00,
        0.0,
        j02,
    );

    let jacobian_row_y = vec3<f32>(
        0.0,
        j11,
        j12,
    );

    let cov3d = compute_cov3d(
        gaussian.scale,
        gaussian.rotation,
    );

    let view_rot = mat3x3<f32>(
        scene.view[0].xyz,
        scene.view[1].xyz,
        scene.view[2].xyz,
    );

    let flip_z = mat3x3<f32>(
        vec3<f32>(
            1.0,
            0.0,
            0.0,
        ),
        vec3<f32>(
            0.0,
            1.0,
            0.0,
        ),
        vec3<f32>(
            0.0,
            0.0,
            -1.0,
        ),
    );

    let W = flip_z * view_rot;

    let camera_covariance = W * cov3d * transpose(W);

    let m_row_x = multiply_symmetric(
        camera_covariance,
        jacobian_row_x,
    );

    let m_row_y = multiply_symmetric(
        camera_covariance,
        jacobian_row_y,
    );

    let gradient = gaussian_gradients[gaussian_id];

    let cov2d_gradient = gradient.conic_c_cov2d.yzw;

    let grad_a = cov2d_gradient.x;

    let grad_b = cov2d_gradient.y;

    let grad_c = cov2d_gradient.z;

    // Cov2D:
    //
    // A = row_x M row_x^T
    // B = row_x M row_y^T
    // C = row_y M row_y^T
    let row_x_gradient = 2.0 * grad_a * m_row_x
        + grad_b * m_row_y;

    let row_y_gradient = grad_b * m_row_x
        + 2.0 * grad_c * m_row_y;

    let grad_j00 = row_x_gradient.x;

    let grad_j02 = row_x_gradient.z;

    let grad_j11 = row_y_gradient.y;

    let grad_j12 = row_y_gradient.z;

    let x_is_unclamped = tx > -limx
        && tx < limx;

    let y_is_unclamped = ty > -limy
        && ty < limy;

    // j02 = -fx * (x/z) / z
    //     = -fx*x/z²
    //
    // Outside the clamp interval,
    // j02 = -fx*clamped_tx/z
    let dj02_dx = select(
        0.0,
        -fx * inverse_z_squared,
        x_is_unclamped,
    );

    let dj12_dy = select(
        0.0,
        -fy * inverse_z_squared,
        y_is_unclamped,
    );

    let dj00_dz = -fx * inverse_z_squared;

    let dj11_dz = -fy * inverse_z_squared;

    let dj02_dz_unclamped = 2.0
        * fx
        * x
        * inverse_z_cubed;

    let dj12_dz_unclamped = 2.0
        * fy
        * y
        * inverse_z_cubed;

    let dj02_dz_clamped = fx
        * clamped_tx
        * inverse_z_squared;

    let dj12_dz_clamped = fy
        * clamped_ty
        * inverse_z_squared;

    let dj02_dz = select(
        dj02_dz_clamped,
        dj02_dz_unclamped,
        x_is_unclamped,
    );

    let dj12_dz = select(
        dj12_dz_clamped,
        dj12_dz_unclamped,
        y_is_unclamped,
    );

    let view_position_gradient = vec3<f32>(
        grad_j02 * dj02_dx,
        grad_j12 * dj12_dy,
        grad_j00 * dj00_dz
                + grad_j11 * dj11_dz
                + grad_j02 * dj02_dz
                + grad_j12 * dj12_dz,
    );

    // view_position_for_cov = W * world_position
    //
    // dL/dWorld = W^T * dL/dViewForCov
    let world_position_gradient = transpose(W)
        * view_position_gradient;

    let existing = position_gradients[gaussian_id].value.xyz;

    position_gradients[gaussian_id].value = vec4<f32>(
        existing
                + world_position_gradient,
        0.0,
    );
}