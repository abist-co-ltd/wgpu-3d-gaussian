const TILE_W: u32 = 16u;
const TILE_H: u32 = 16u;
const WORKGROUP_SIZE: u32 = TILE_W * TILE_H;
const SH0: f32 = 0.28209479177387814;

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

struct PreprocessOutput {
    conic_opacity: vec4<f32>,
    color_radius: vec4<f32>,
    tile_rect: vec4<u32>,
    uv_depth: vec3<f32>,
    gaussian_id: u32,
};

struct TileRange {
    start: u32,
    end: u32,
};

struct TotalPairs {
    raw_total_pairs: u32,
    sort_pair_count: u32,
    visible_count: u32,
    overflow: u32,
};

struct AtomicColorTrainingStats {
    loss: atomic<u32>,
};

struct AtomicGaussianGradient {
    color_r: atomic<u32>,
    color_g: atomic<u32>,
    color_b: atomic<u32>,
    opacity: atomic<u32>,
    uv_x: atomic<u32>,
    uv_y: atomic<u32>,
    conic_a: atomic<u32>,
    conic_b: atomic<u32>,
    conic_c: atomic<u32>,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};
@group(0) @binding(0)
var<uniform> scene: SceneUniform;

@group(0) @binding(1)
var<storage, read> preprocess_outputs: array<PreprocessOutput>;

@group(0) @binding(2)
var<storage, read> tile_ranges: array<TileRange>;

@group(0) @binding(3)
var<storage, read> sorted_ids: array<u32>;

@group(0) @binding(4)
var target_tex: texture_2d<f32>;

@group(0) @binding(5)
var<storage, read> total_pairs: TotalPairs;

@group(0) @binding(6)
var<storage, read_write> gaussian_gradients: array<AtomicGaussianGradient>;

@group(0) @binding(7)
var<storage, read_write> color_training_stats: AtomicColorTrainingStats;

var<workgroup> sh_uv: array<vec2<f32>, 256>;
var<workgroup> sh_a: array<f32, 256>;
var<workgroup> sh_b: array<f32, 256>;
var<workgroup> sh_c: array<f32, 256>;
var<workgroup> sh_opacity: array<f32, 256>;
var<workgroup> sh_color: array<vec3<f32>, 256>;
var<workgroup> sh_gaussian_id: array<u32, 256>;

fn sign_zero(value: f32) -> f32 {
    if value > 0.0 {
        return 1.0;
    }
    if value < 0.0 {
        return -1.0;
    }
    return 0.0;
}

fn atomic_add_gradient_r(gaussian_id: u32, value: f32) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(&gaussian_gradients[gaussian_id].color_r);

    loop {
        let old_value = bitcast<f32>(old_bits);
        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].color_r,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_gradient_g(gaussian_id: u32, value: f32) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(&gaussian_gradients[gaussian_id].color_g);

    loop {
        let old_value = bitcast<f32>(old_bits);
        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].color_g,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_gradient_b(gaussian_id: u32, value: f32) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(&gaussian_gradients[gaussian_id].color_b);

    loop {
        let old_value = bitcast<f32>(old_bits);
        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].color_b,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_opacity_gradient(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].opacity,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);
        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].opacity,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_loss(value: f32) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(&color_training_stats.loss);

    loop {
        let old_value = bitcast<f32>(old_bits);
        let new_value = old_value + value;
        let new_bits = bitcast<u32>(new_value);

        let result = atomicCompareExchangeWeak(
            &color_training_stats.loss,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_uv_gradient_x(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].uv_x,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);

        let new_bits = bitcast<u32>(
            old_value + value,
        );

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].uv_x,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_uv_gradient_y(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].uv_y,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);

        let new_bits = bitcast<u32>(
            old_value + value,
        );

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].uv_y,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_conic_gradient_a(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].conic_a,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);

        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].conic_a,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_conic_gradient_b(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].conic_b,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);

        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].conic_b,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

fn atomic_add_conic_gradient_c(
    gaussian_id: u32,
    value: f32,
) {
    if value == 0.0 {
        return;
    }

    var old_bits = atomicLoad(
        &gaussian_gradients[gaussian_id].conic_c,
    );

    loop {
        let old_value = bitcast<f32>(old_bits);

        let new_bits = bitcast<u32>(old_value + value);

        let result = atomicCompareExchangeWeak(
            &gaussian_gradients[gaussian_id].conic_c,
            old_bits,
            new_bits,
        );

        if result.exchanged {
            break;
        }

        old_bits = result.old_value;
    }
}

@compute @workgroup_size(TILE_W, TILE_H, 1)
fn main(
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_index: u32,
) {
    let width = scene.screen_size.x;
    let height = scene.screen_size.y;

    let tiles_width = (width + TILE_W - 1u) / TILE_W;
    let tile_x = workgroup_id.x;
    let tile_y = workgroup_id.y;
    let tile_id = tile_x + tile_y * tiles_width;

    let px = tile_x * TILE_W + local_id.x;
    let py = tile_y * TILE_H + local_id.y;
    let skip_pixel = (px >= width) || (py >= height);

    // Broadcast the first invocation's local index to select a leader without subgroupElect.
    
    let subgroup_leader_index = subgroupBroadcastFirst(local_index);
    let is_subgroup_leader = local_index == subgroup_leader_index;

    let range = tile_ranges[tile_id];
    let start = range.start;
    let end = range.end;

    if start == 0xffffffffu || end == 0xffffffffu || start >= end {
        return;
    }

    let curr = vec2<f32>(f32(px) + 0.5, f32(py) + 0.5);

    // Forward

    var forward_done = skip_pixel;
    var forward_t = 1.0;
    var rendered = vec3<f32>(0.0);

    var last_contributor_end = start;

    for (var batch_start = start; batch_start < end; batch_start += WORKGROUP_SIZE) {
        let global_idx = batch_start + local_index;

        if global_idx < end && global_idx < total_pairs.sort_pair_count {
            let visible_idx = sorted_ids[global_idx];

            if visible_idx < total_pairs.visible_count {
                let attr = preprocess_outputs[visible_idx];

                sh_uv[local_index] = attr.uv_depth.xy;
                sh_a[local_index] = attr.conic_opacity.x;
                sh_b[local_index] = attr.conic_opacity.y;
                sh_c[local_index] = attr.conic_opacity.z;
                sh_opacity[local_index] = attr.conic_opacity.w;
                sh_color[local_index] = attr.color_radius.xyz;
                sh_gaussian_id[local_index] = attr.gaussian_id;
            } else {
                sh_opacity[local_index] = 0.0;
            }
        } else {
            sh_opacity[local_index] = 0.0;
        }

        workgroupBarrier();

        if !forward_done {
            let batch_size = min(WORKGROUP_SIZE, end - batch_start);

            for (var j = 0u; j < batch_size; j += 1u) {
                let opacity = sh_opacity[j];
                if opacity == 0.0 {
                    continue;
                }

                let d = sh_uv[j] - curr;
                let power = -0.5 * (sh_a[j] * d.x * d.x
                    + sh_c[j] * d.y * d.y
                    + 2.0 * sh_b[j] * d.x * d.y);

                if power > 0.0 {
                    continue;
                }

                let alpha = min(opacity * exp(power), 0.99);
                if alpha < (1.0 / 255.0) {
                    continue;
                }

                rendered += sh_color[j] * (alpha * forward_t);
                forward_t *= 1.0 - alpha;

                last_contributor_end = batch_start + j + 1u;

                if forward_t < 1e-2 {
                    forward_done = true;
                    break;
                }
            }
        }

        workgroupBarrier();
    }

    // Pixel Loss

    //
    // Reduce loss within each subgroup before issuing one global atomic from its leader.
    
    //

    var pixel_gradient = vec3<f32>(0.0);
    var pixel_loss = 0.0;

    if !skip_pixel {
        let target_color = textureLoad(
            target_tex,
            vec2<i32>(i32(px), i32(py)),
            0,
        ).xyz;

        let normalization = 1.0 / (3.0 * f32(width) * f32(height));

        let difference = rendered - target_color;

        pixel_loss = (abs(difference.x)
            + abs(difference.y)
            + abs(difference.z)) * normalization;

        pixel_gradient = vec3<f32>(
            sign_zero(difference.x),
            sign_zero(difference.y),
            sign_zero(difference.z),
        ) * normalization;
    }

    let subgroup_loss = subgroupAdd(pixel_loss);

    if is_subgroup_leader {
        atomic_add_loss(subgroup_loss);
    }

    // SH DC Color Gradient

    //
    // Reduce each Gaussian's RGB contributions within the subgroup to limit global atomics.
    
    //
    // Finished lanes contribute zero instead of exiting, keeping subgroup operations in uniform control flow.

    var backward_done = skip_pixel;
    var backward_t = 1.0;

    for (var batch_start = start; batch_start < end; batch_start += WORKGROUP_SIZE) {
        let global_idx = batch_start + local_index;

        if global_idx < end && global_idx < total_pairs.sort_pair_count {
            let visible_idx = sorted_ids[global_idx];

            if visible_idx < total_pairs.visible_count {
                let attr = preprocess_outputs[visible_idx];

                sh_uv[local_index] = attr.uv_depth.xy;
                sh_a[local_index] = attr.conic_opacity.x;
                sh_b[local_index] = attr.conic_opacity.y;
                sh_c[local_index] = attr.conic_opacity.z;
                sh_opacity[local_index] = attr.conic_opacity.w;
                sh_color[local_index] = attr.color_radius.xyz;
                sh_gaussian_id[local_index] = attr.gaussian_id;
            } else {
                sh_opacity[local_index] = 0.0;
            }
        } else {
            sh_opacity[local_index] = 0.0;
        }

        workgroupBarrier();

        let batch_size = min(WORKGROUP_SIZE, end - batch_start);

        for (var j = 0u; j < batch_size; j += 1u) {
            var gradient = vec3<f32>(0.0);

            if !backward_done {
                let opacity = sh_opacity[j];

                if opacity != 0.0 {
                    let d = sh_uv[j] - curr;

                    let power = -0.5 * (sh_a[j] * d.x * d.x
                        + sh_c[j] * d.y * d.y
                        + 2.0 * sh_b[j] * d.x * d.y);

                    if power <= 0.0 {
                        let alpha = min(opacity * exp(power), 0.99);

                        if alpha >= (1.0 / 255.0) {
                            let weight = alpha * backward_t;
                            let color = sh_color[j];

                            let clamp_gradient = vec3<f32>(
                                select(0.0, 1.0, color.x > 0.0),
                                select(0.0, 1.0, color.y > 0.0),
                                select(0.0, 1.0, color.z > 0.0),
                            );

                            gradient = pixel_gradient
                                * weight
                                * SH0
                                * clamp_gradient;

                            backward_t *= 1.0 - alpha;

                            if backward_t < 1e-2 {
                                backward_done = true;
                            }
                        }
                    }
                }
            }

            let subgroup_gradient = subgroupAdd(gradient);

            if is_subgroup_leader {
                let gaussian_id = sh_gaussian_id[j];

                if gaussian_id < scene.gaussian_count {
                    atomic_add_gradient_r(
                        gaussian_id,
                        subgroup_gradient.x,
                    );

                    atomic_add_gradient_g(
                        gaussian_id,
                        subgroup_gradient.y,
                    );

                    atomic_add_gradient_b(
                        gaussian_id,
                        subgroup_gradient.z,
                    );
                }
            }
        }

        workgroupBarrier();
    }

    // Opacity / UV / Conic Gradient

    //
    // Pack the six scalar gradients into two vectors for subgroup reduction:
    //
    //   vec4(opacity, uv.x, uv.y, conic.x)
    //   vec2(conic.y, conic.z)
    //
    
    //
    // Issue at most six global atomics per Gaussian and subgroup, rather than per pixel.

    var reverse_t = forward_t;
    var behind_color = vec3<f32>(0.0);
    var reverse_batch_end = end;

    loop {
        if reverse_batch_end <= start {
            break;
        }

        let reverse_batch_size = min(
            WORKGROUP_SIZE,
            reverse_batch_end - start,
        );

        let reverse_batch_start = reverse_batch_end - reverse_batch_size;

        let global_idx = reverse_batch_start + local_index;

        if global_idx < reverse_batch_end
            && global_idx < total_pairs.sort_pair_count {
            let visible_idx = sorted_ids[global_idx];

            if visible_idx < total_pairs.visible_count {
                let attr = preprocess_outputs[visible_idx];

                sh_uv[local_index] = attr.uv_depth.xy;
                sh_a[local_index] = attr.conic_opacity.x;
                sh_b[local_index] = attr.conic_opacity.y;
                sh_c[local_index] = attr.conic_opacity.z;
                sh_opacity[local_index] = attr.conic_opacity.w;
                sh_color[local_index] = attr.color_radius.xyz;
                sh_gaussian_id[local_index] = attr.gaussian_id;
            } else {
                sh_opacity[local_index] = 0.0;
            }
        } else {
            sh_opacity[local_index] = 0.0;
        }

        workgroupBarrier();

        var reverse_j = reverse_batch_size;

        loop {
            if reverse_j == 0u {
                break;
            }

            reverse_j -= 1u;

            var gradient_0 = vec4<f32>(0.0);
            var gradient_1 = vec2<f32>(0.0);

            let contributor_idx = reverse_batch_start + reverse_j;

            if !skip_pixel
                && contributor_idx < last_contributor_end {
                let opacity = sh_opacity[reverse_j];

                if opacity != 0.0 {
                    let d = sh_uv[reverse_j] - curr;

                    let power = -0.5 * (sh_a[reverse_j] * d.x * d.x
                        + sh_c[reverse_j] * d.y * d.y
                        + 2.0
                            * sh_b[reverse_j]
                            * d.x
                            * d.y);

                    if power <= 0.0 {
                        let gaussian_weight = exp(power);
                        let raw_alpha = opacity * gaussian_weight;
                        let alpha = min(raw_alpha, 0.99);

                        if alpha >= (1.0 / 255.0) {
                            let one_minus_alpha = 1.0 - alpha;

                            let transmittance_before = reverse_t
                                / one_minus_alpha;

                            let color = sh_color[reverse_j];

                            // dC / dAlpha
                            //
                            // = T_before
                            //   * (current_color - behind_color)
                            let color_alpha_gradient = transmittance_before
                                * (color - behind_color);

                            let loss_alpha_gradient = dot(
                                pixel_gradient,
                                color_alpha_gradient,
                            );

                            let sigmoid_gradient = opacity
                                * (1.0 - opacity);

                            let alpha_clamp_gradient = select(
                                0.0,
                                1.0,
                                raw_alpha < 0.99,
                            );

                            let opacity_gradient = loss_alpha_gradient
                                * gaussian_weight
                                * sigmoid_gradient
                                * alpha_clamp_gradient;

                            // alpha = opacity * exp(power)
                            //
                            // dAlpha / dPower = raw_alpha
                            let loss_power_gradient = loss_alpha_gradient
                                * raw_alpha
                                * alpha_clamp_gradient;

                            let power_uv_gradient = vec2<f32>(
                                -(sh_a[reverse_j] * d.x
                                        + sh_b[reverse_j] * d.y),
                                -(sh_b[reverse_j] * d.x
                                        + sh_c[reverse_j] * d.y),
                            );

                            let uv_gradient = loss_power_gradient
                                * power_uv_gradient;

                            let power_conic_gradient = vec3<f32>(
                                -0.5 * d.x * d.x,
                                -d.x * d.y,
                                -0.5 * d.y * d.y,
                            );

                            let conic_gradient = loss_power_gradient
                                * power_conic_gradient;

                            gradient_0 = vec4<f32>(
                                opacity_gradient,
                                uv_gradient.x,
                                uv_gradient.y,
                                conic_gradient.x,
                            );

                            gradient_1 = vec2<f32>(
                                conic_gradient.y,
                                conic_gradient.z,
                            );

                            behind_color = alpha * color
                                + one_minus_alpha
                                    * behind_color;

                            reverse_t = transmittance_before;
                        }
                    }
                }
            }

            let subgroup_gradient_0 = subgroupAdd(gradient_0);

            let subgroup_gradient_1 = subgroupAdd(gradient_1);

            if is_subgroup_leader {
                let gaussian_id = sh_gaussian_id[reverse_j];

                if gaussian_id < scene.gaussian_count {
                    atomic_add_opacity_gradient(
                        gaussian_id,
                        subgroup_gradient_0.x,
                    );

                    atomic_add_uv_gradient_x(
                        gaussian_id,
                        subgroup_gradient_0.y,
                    );

                    atomic_add_uv_gradient_y(
                        gaussian_id,
                        subgroup_gradient_0.z,
                    );

                    atomic_add_conic_gradient_a(
                        gaussian_id,
                        subgroup_gradient_0.w,
                    );

                    atomic_add_conic_gradient_b(
                        gaussian_id,
                        subgroup_gradient_1.x,
                    );

                    atomic_add_conic_gradient_c(
                        gaussian_id,
                        subgroup_gradient_1.y,
                    );
                }
            }
        }

        workgroupBarrier();

        reverse_batch_end = reverse_batch_start;
    }
}
