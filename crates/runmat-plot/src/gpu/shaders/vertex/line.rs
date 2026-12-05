pub const SHADER: &str = r#"// Line vertex shader for line plots and wireframes

struct Uniforms {
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    normal_matrix: mat3x4<f32>,
}

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) color: vec4<f32>,
    @location(2) normal: vec3<f32>,
    @location(3) tex_coords: vec2<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) world_position: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;

    let world_position = uniforms.model * vec4<f32>(input.position, 1.0);
    out.clip_position = uniforms.view_proj * world_position;
    out.world_position = world_position.xyz;
    out.color = input.color;

    return out;
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    // Simple line rendering
    return input.color;
}
"#;

/// The line shader for an instanced node (a CAD prototype's edges drawn as GPU hairlines): the
/// segments are in the prototype's coordinates and each placement (`core::InstanceRaw`,
/// locations 4 to 8) moves them, then colors them with its tint (selection, hover, role
/// highlights), as the instanced edge strokes do.
pub fn instanced() -> String {
    SHADER
        .replace(
            "struct VertexOutput {",
            "struct InstanceInput {\n    @location(4) row0: vec4<f32>,\n    @location(5) row1: vec4<f32>,\n    @location(6) row2: vec4<f32>,\n    @location(7) tint: vec4<f32>,\n    @location(8) extra: vec4<f32>,\n}\n\nstruct VertexOutput {",
        )
        .replace(
            "fn vs_main(input: VertexInput) -> VertexOutput {",
            "fn vs_main(input: VertexInput, inst: InstanceInput) -> VertexOutput {",
        )
        .replace(
            "let world_position = uniforms.model * vec4<f32>(input.position, 1.0);",
            "let local = vec4<f32>(input.position, 1.0);\n    let placed = vec3<f32>(dot(inst.row0, local), dot(inst.row1, local), dot(inst.row2, local));\n    let world_position = uniforms.model * vec4<f32>(placed, 1.0);",
        )
        .replace(
            "out.color = input.color;",
            "out.color = mix(input.color, vec4<f32>(inst.tint.rgb, input.color.a), inst.tint.a);",
        )
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_instanced_variant_places_segments_and_tints_them() {
        let s = super::instanced();
        for needle in [
            "inst: InstanceInput",
            "dot(inst.row0, local)",
            "vec4<f32>(placed, 1.0)",
            "inst.tint.a)",
        ] {
            assert!(s.contains(needle), "missing {needle}");
        }
    }
}
