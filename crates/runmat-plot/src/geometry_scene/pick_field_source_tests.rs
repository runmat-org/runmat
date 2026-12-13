use super::*;
use crate::core::ProjectionType;
use std::sync::Arc;

fn camera_looking_down_z() -> Camera {
    let mut camera = Camera::new();
    camera.position = Vec3::new(0.0, 0.0, 5.0);
    camera.target = Vec3::ZERO;
    camera.up = Vec3::Y;
    camera.aspect_ratio = 1.0;
    camera.projection = ProjectionType::Perspective {
        fov: 45.0_f32.to_radians(),
        near: 0.1,
        far: 100.0,
    };
    camera.mark_dirty();
    camera
}

/// A pick on a field scene's deformed triangle names the solver element and maps the hit back
/// onto the undeformed triangle with the same barycentric coordinates.
#[test]
fn a_field_scene_pick_returns_the_element_and_the_reference_point() {
    let grey = [0.5, 0.5, 0.5, 1.0];
    let normal = [0.0, 0.0, 1.0];
    let mut chunk = GeometrySceneChunk::indexed_triangles(
        "field",
        vec![
            vertex([-1.0, -1.0, 0.0], grey, normal),
            vertex([1.0, -1.0, 0.0], grey, normal),
            vertex([0.0, 1.0, 0.0], grey, normal),
        ],
        vec![0, 1, 2],
        cad_default_material(),
    );
    // The reference triangle is the drawn one at half size, shifted by +1 in x.
    chunk.field_source = Some(Arc::new(GeometrySceneFieldSource {
        triangle_elements: vec![Some(42)],
        reference_positions: vec![[0.5, -0.5, 0.0], [1.5, -0.5, 0.0], [1.0, 0.5, 0.0]],
    }));
    let index = GeometryScenePickIndex::build(&GeometryScene::new("scene", 1, vec![chunk]));
    let hit = index
        .pick(GeometryScenePickRequest {
            camera: camera_looking_down_z(),
            surface_size: [800.0, 800.0],
            position: [400.0, 400.0],
            mode: GeometryScenePickMode::Face,
        })
        .expect("center ray hits the triangle");
    assert_eq!(hit.source_element, Some(42));
    let reference = hit.reference_position.expect("reference point");
    let expected = [1.0 + hit.position[0] * 0.5, hit.position[1] * 0.5, 0.0];
    for axis in 0..3 {
        assert!(
            (reference[axis] - expected[axis]).abs() < 1.0e-5,
            "{reference:?} vs {expected:?}"
        );
    }
    let json = serde_json::to_value(&hit).unwrap();
    assert_eq!(json["sourceElement"], 42);
    assert!(json["referencePosition"].is_array());
}

/// Other scenes carry no field source, and their picks say nothing about elements.
#[test]
fn a_plain_scene_pick_has_no_element() {
    let grey = [0.5, 0.5, 0.5, 1.0];
    let normal = [0.0, 0.0, 1.0];
    let chunk = GeometrySceneChunk::indexed_triangles(
        "plain",
        vec![
            vertex([-1.0, -1.0, 0.0], grey, normal),
            vertex([1.0, -1.0, 0.0], grey, normal),
            vertex([0.0, 1.0, 0.0], grey, normal),
        ],
        vec![0, 1, 2],
        cad_default_material(),
    );
    let index = GeometryScenePickIndex::build(&GeometryScene::new("scene", 1, vec![chunk]));
    let hit = index
        .pick(GeometryScenePickRequest {
            camera: camera_looking_down_z(),
            surface_size: [800.0, 800.0],
            position: [400.0, 400.0],
            mode: GeometryScenePickMode::Face,
        })
        .expect("center ray hits the triangle");
    assert_eq!(hit.source_element, None);
    assert_eq!(hit.reference_position, None);
    let json = serde_json::to_value(&hit).unwrap();
    assert!(json.get("sourceElement").is_none());
}
