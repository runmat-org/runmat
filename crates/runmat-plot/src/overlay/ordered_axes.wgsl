@group(0) @binding(0) var axes_tile: texture_2d<f32>;
@group(0) @binding(1) var<uniform> tile_origin: vec4<i32>;

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> @builtin(position) vec4<f32> {
    let corners = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(-1.0,  3.0),
        vec2<f32>( 3.0, -1.0),
    );
    return vec4<f32>(corners[vertex_index], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pixel: vec4<f32>) -> @location(0) vec4<f32> {
    let source = vec2<i32>(pixel.xy) - tile_origin.xy;
    let extent = vec2<i32>(textureDimensions(axes_tile));
    if (any(source < vec2<i32>(0)) || any(source >= extent)) {
        discard;
    }
    return textureLoad(axes_tile, source, 0);
}
