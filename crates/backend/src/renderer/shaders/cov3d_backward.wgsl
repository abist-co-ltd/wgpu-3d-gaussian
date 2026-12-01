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

struct Cov3dGradient {
    // xx, xy, xz, yy
    upper0: vec4<f32>,

    // yz, zz, reserved, reserved
    upper1: vec4<f32>,
};

@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> gaussians: array<Gaussian3d>;

@group(0) @binding(2)
var<storage, read> gaussian_gradients: array<GaussianGradient>;

@group(0) @binding(3)
var<storage, read_write> cov3d_gradients: array<Cov3dGradient>;

fn proj_jacobian(
    view_pos: vec3<f32>,
) -> mat3x3<f32> {
    let width = f32(scene.screen_size.x);

    let height = f32(scene.screen_size.y);

    let tan_fovx = scene.tan_fov.x;

    let tan_fovy = scene.tan_fov.y;

    let fx = width / (2.0 * tan_fovx);

    let fy = -height / (2.0 * tan_fovy);

    let limx = 1.3 * tan_fovx;

    let limy = 1.3 * tan_fovy;

    let txtz = clamp(
        view_pos.x / view_pos.z,
        -limx,
        limx,
    );

    let tytz = clamp(
        view_pos.y / view_pos.z,
        -limy,
        limy,
    );

    let x = txtz * view_pos.z;

    let y = tytz * view_pos.z;

    let invz = 1.0 / view_pos.z;

    let invz2 = invz * invz;

    return mat3x3<f32>(
        vec3<f32>(
            fx * invz,
            0.0,
            0.0,
        ),
        vec3<f32>(
            0.0,
            fy * invz,
            0.0,
        ),
        vec3<f32>(
            -fx * x * invz2,
            -fy * y * invz2,
            0.0,
        ),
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

    // Use the same coordinate transform as preprocess_3d.wgsl.
    let view_position = vec3<f32>(
        view_position4.x,
        view_position4.y,
        -view_position4.z,
    );

    if view_position.z
        <= scene.near_far.x {
        cov3d_gradients[gaussian_id].upper0 = vec4<f32>(0.0);

        cov3d_gradients[gaussian_id].upper1 = vec4<f32>(0.0);

        return;
    }

    let gradient = gaussian_gradients[gaussian_id];

    let cov2d_gradient = gradient.conic_c_cov2d.yzw;

    // dL = gB * dB
    //    = G01*dB + G10*dB
    let half_b_gradient = 0.5 * cov2d_gradient.y;

    let cov2d_matrix_gradient = mat3x3<f32>(
        vec3<f32>(
            cov2d_gradient.x,
            half_b_gradient,
            0.0,
        ),
        vec3<f32>(
            half_b_gradient,
            cov2d_gradient.z,
            0.0,
        ),
        vec3<f32>(0.0),
    );

    let J = proj_jacobian(view_position);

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

    // Forward:
    //
    // CovCamera = W Cov3D W^T
    // Cov2D     = J CovCamera J^T
    //
    // Backward:
    //
    // GCamera = J^T G2D J
    // G3D     = W^T GCamera W
    let camera_gradient = transpose(J)
        * cov2d_matrix_gradient
        * J;

    let world_gradient = transpose(W)
        * camera_gradient
        * W;

    let gradient_xy = 0.5 * (world_gradient[0][1]
            + world_gradient[1][0]);

    let gradient_xz = 0.5 * (world_gradient[0][2]
            + world_gradient[2][0]);

    let gradient_yz = 0.5 * (world_gradient[1][2]
            + world_gradient[2][1]);

    cov3d_gradients[gaussian_id].upper0 = vec4<f32>(
        world_gradient[0][0],
        gradient_xy,
        gradient_xz,
        world_gradient[1][1],
    );

    cov3d_gradients[gaussian_id].upper1 = vec4<f32>(
        gradient_yz,
        world_gradient[2][2],
        0.0,
        0.0,
    );
}