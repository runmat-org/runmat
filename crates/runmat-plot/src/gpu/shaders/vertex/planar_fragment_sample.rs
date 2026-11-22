//! Optional output from a real planar paint fragment at one physical pixel.

use super::{LINE_DIRECT, POINT_DIRECT};

pub(crate) const WORDS: usize = 4;

/// Keep the actual vertex, fragment color and marker-discard routines. Only
/// the sampled fragment entry point records coverage. This is suitable for
/// the direct depth-free passes, whose emitted draw order is the paint order.
pub(crate) fn source(points: bool) -> String {
    let (paint, input, group) = if points {
        (POINT_DIRECT, "VSOut", 2)
    } else {
        (LINE_DIRECT, "VertexOutput", 1)
    };
    format!(
        r#"{paint}
struct FragmentSampleRequest {{
    pixel: vec2<u32>,
    draw_index: u32,
    _pad: u32,
}}

@group({group}) @binding(0)
var<uniform> sample_request: FragmentSampleRequest;
@group({group}) @binding(1)
var<storage, read_write> sampled_draws: array<atomic<u32>, {WORDS}>;

@fragment
fn fs_sample(input: {input}) -> @location(0) vec4<f32> {{
    let color = fragment_color(input);
    if (color.a > 0.0 && all(vec2<u32>(input.clip_position.xy) == sample_request.pixel)) {{
        let i = sample_request.draw_index;
        atomicOr(&sampled_draws[i >> 5u], 1u << (i & 31u));
    }}
    return color;
}}
"#
    )
}
