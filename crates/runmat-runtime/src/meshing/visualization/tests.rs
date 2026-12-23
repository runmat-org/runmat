use super::*;

#[test]
fn section_clipping_keeps_boundary_triangles_inside_the_plane() {
    let points = [
        glam::Vec3::new(-1.0, 0.0, 0.0),
        glam::Vec3::new(1.0, 0.0, 0.0),
        glam::Vec3::new(-1.0, 1.0, 0.0),
    ];

    let clipped = clip_triangle_to_plane(&points, [1.0, 0.0, 0.0, 0.0]);

    assert_eq!(clipped.len(), 4);
    assert!(clipped
        .iter()
        .all(|point| plane_distance([1.0, 0.0, 0.0, 0.0], *point) <= 1.0e-7));
}
