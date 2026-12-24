//! Triangles for outlines with corners pointing in, or with holes.

use lyon_tessellation::path::{math::point, Path};
use lyon_tessellation::{
    BuffersBuilder, FillOptions, FillRule, FillTessellator, FillVertex, VertexBuffers,
};

/// The corners of the triangles that fill `rings`, three to a triangle. A ring inside another is a
/// hole; one ring alone fills however it runs.
pub fn triangles(rings: &[Vec<[f32; 2]>]) -> Vec<[f32; 2]> {
    let mut path = Path::builder();
    for ring in rings.iter().filter(|r| r.len() >= 3) {
        path.begin(point(ring[0][0], ring[0][1]));
        for p in &ring[1..] {
            path.line_to(point(p[0], p[1]));
        }
        path.end(true);
    }
    let rule = if rings.len() > 1 {
        FillRule::EvenOdd
    } else {
        FillRule::NonZero
    };
    let options = FillOptions::default()
        .with_fill_rule(rule)
        .with_tolerance(1e-4);
    let mut out: VertexBuffers<[f32; 2], u32> = VertexBuffers::new();
    let filled = FillTessellator::new().tessellate_path(
        &path.build(),
        &options,
        &mut BuffersBuilder::new(&mut out, |v: FillVertex| v.position().to_array()),
    );
    if let Err(error) = filled {
        log::warn!("plane_scene: an outline could not be filled: {error:?}");
        return Vec::new();
    }
    out.indices
        .iter()
        .map(|i| out.vertices[*i as usize])
        .collect()
}
