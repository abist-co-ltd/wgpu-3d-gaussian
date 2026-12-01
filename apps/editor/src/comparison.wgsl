struct Settings {
    width: u32,
    height: u32,
    gain: f32,
    mode: u32,
}

@group(0) @binding(0)
var rendered: texture_2d<f32>;
@group(0) @binding(1)
var gt_image: texture_2d<f32>;
@group(0) @binding(2)
var output: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3)
var<uniform> settings: Settings;

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= settings.width || id.y >= settings.height {
        return;
    }
    let pixel = vec2<i32>(id.xy);
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(f32(settings.width), f32(settings.height));
    let gt_size = textureDimensions(gt_image);
    let gt_pixel = min(vec2<u32>(uv * vec2<f32>(gt_size)), gt_size - vec2<u32>(1u));
    let gt = textureLoad(gt_image, vec2<i32>(gt_pixel), 0);
    var color = gt;
    if settings.mode == 2u {
        // Recover RGB8 integers before subtracting; match the previous CPU truncation.
        let rgb8 = round(textureLoad(rendered, pixel, 0).rgb * 255.0);
        let gt8 = round(gt.rgb * 255.0);
        let difference =
            floor(clamp(abs(rgb8 - gt8) * settings.gain, vec3<f32>(0.0), vec3<f32>(255.0))) / 255.0;
        color = vec4<f32>(difference, 1.0);
    }
    textureStore(output, pixel, color);
}
