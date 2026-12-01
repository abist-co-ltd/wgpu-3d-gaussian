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

@compute @workgroup_size(WORKGROUP_SIZE, 1, 1)
fn main(
    @builtin(global_invocation_id)
    global_id: vec3<u32>,
) {
    let gaussian_id = global_id.x;

    if gaussian_id >= scene.gaussian_count {
        return;
    }

    let gaussian = gaussians[gaussian_id];

    let world_position = vec4<f32>(
        gaussian.position,
        1.0,
    );

    let view_position = scene.view * world_position;

    // Match the forward pass visibility guards before differentiating projection.
    if -view_position.z <= scene.near_far.x {
        position_gradients[gaussian_id].value = vec4<f32>(0.0);
        return;
    }

    let clip_position = scene.proj * view_position;
    if clip_position.w <= 1e-6 {
        position_gradients[gaussian_id].value = vec4<f32>(0.0);
        return;
    }

    let uv_gradient = gaussian_gradients[gaussian_id].uv_conic_ab.xy;

    let projection_row_x = vec3<f32>(
        scene.proj[0].x,
        scene.proj[1].x,
        scene.proj[2].x,
    );

    let projection_row_y = vec3<f32>(
        scene.proj[0].y,
        scene.proj[1].y,
        scene.proj[2].y,
    );

    let projection_row_w = vec3<f32>(
        scene.proj[0].w,
        scene.proj[1].w,
        scene.proj[2].w,
    );

    let inverse_w = 1.0 / clip_position.w;

    let inverse_w_squared = inverse_w * inverse_w;

    // ndc.x = clip.x / clip.w
    //
    // d(ndc.x) / d(view_position)
    // = (
    //     dClipX * clip.w
    //     - clip.x * dClipW
    //   ) / clip.w^2
    let ndc_x_view_gradient = (projection_row_x
            * clip_position.w
        - projection_row_w
            * clip_position.x) * inverse_w_squared;

    let ndc_y_view_gradient = (projection_row_y
            * clip_position.w
        - projection_row_w
            * clip_position.y) * inverse_w_squared;

    // For the forward ndc_to_pix mapping
    //
    // ((ndc + 1) * size - 1) * 0.5
    //
    // the derivative is size * 0.5.
    let pixel_scale = vec2<f32>(
        0.5 * f32(scene.screen_size.x),
        -0.5 * f32(scene.screen_size.y),
    );

    let uv_x_view_gradient = ndc_x_view_gradient * pixel_scale.x;

    let uv_y_view_gradient = ndc_y_view_gradient * pixel_scale.y;

    // chain rule:
    //
    // dL / dViewPosition
    // = dL/dUv.x * dUv.x/dViewPosition
    // + dL/dUv.y * dUv.y/dViewPosition
    let view_position_gradient = uv_gradient.x
            * uv_x_view_gradient
        + uv_gradient.y
            * uv_y_view_gradient;

    // view_position
    // = ViewMatrix * world_position
    //
    // dL/dWorldPosition
    // = ViewRotation^T
    //   * dL/dViewPosition
    //
    // scene.view[n].xyz is the column corresponding to world axis n.
    
    let world_position_gradient = vec3<f32>(
        dot(
            scene.view[0].xyz,
            view_position_gradient,
        ),
        dot(
            scene.view[1].xyz,
            view_position_gradient,
        ),
        dot(
            scene.view[2].xyz,
            view_position_gradient,
        ),
    );

    position_gradients[gaussian_id].value = vec4<f32>(
        world_position_gradient,
        0.0,
    );
}