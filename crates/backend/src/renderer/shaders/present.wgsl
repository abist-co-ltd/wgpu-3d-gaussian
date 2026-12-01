@group(0) @binding(0)
var color_texture: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );

    let position = positions[vertex_index];

    var output: VertexOutput;
    output.position = vec4<f32>(position, 0.0, 1.0);
    output.uv = vec2<f32>(
        0.5 * (position.x + 1.0),
        0.5 * (1.0 - position.y),
    );
    return output;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    let dimensions = textureDimensions(color_texture);
    let max_coord = vec2<i32>(dimensions) - vec2<i32>(1, 1);
    let coord = clamp(
        vec2<i32>(input.uv * vec2<f32>(dimensions)),
        vec2<i32>(0, 0),
        max_coord,
    );

    return textureLoad(color_texture, coord, 0);
}
