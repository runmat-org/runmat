use super::*;
use crate::analysis::{AnalysisRenderMesh, AnalysisRenderTopologySource};
use runmat_plot::geometry_scene::ScalarRangeSource;
use runmat_plot::{GeometrySceneDisplayMode, GeometryScenePresentation};

#[test]
fn large_surface_is_split_into_bounded_scene_chunks() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]; MAX_TRIANGLES_PER_TILE + 1],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: vec![Some(0); MAX_TRIANGLES_PER_TILE + 1],
            second_side: None,
        }],
    };
    let (scene, _) =
        scene_from_topology("run", &topology, None, None, "undeformed", 1.0, false).unwrap();
    let surfaces = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.render_data.pipeline_type == PipelineType::Triangles)
        .collect::<Vec<_>>();
    assert_eq!(surfaces.len(), 2);
    assert!(surfaces
        .iter()
        .all(|chunk| chunk.triangle_count() <= MAX_TRIANGLES_PER_TILE));
}

#[test]
fn selected_nodal_field_recolors_surface_and_preserves_wireframe_edges() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: vec![Some(0)],
            second_side: None,
        }],
    };
    let field = FieldData::inline(
        AnalysisFieldLocation::Node,
        1,
        vec![0.0, 1.0, 2.0],
        "temperature",
        "K",
    );
    let (scene, scale) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        None,
        "undeformed",
        1.0,
        false,
    )
    .unwrap();
    assert_eq!(scale, 0.0);
    assert_eq!(scene.chunks.len(), 2);
    assert_ne!(
        scene.chunks[0].vertices[0].color,
        scene.chunks[0].vertices[2].color
    );
    assert_eq!(
        scene
            .overlay
            .as_ref()
            .unwrap()
            .scalar_legend
            .as_ref()
            .unwrap()
            .unit,
        "K"
    );
    assert!(scene.title.is_none());
    let wireframe = scene.nodes_with_presentation(&GeometryScenePresentation {
        display_mode: GeometrySceneDisplayMode::Wireframe,
        ..GeometryScenePresentation::default()
    });
    // The surface stays drawn: the renderer's silhouette pipeline draws only its outline.
    assert!(!wireframe[0]
        .render_data
        .as_ref()
        .unwrap()
        .draw_calls
        .is_empty());
    assert!(!wireframe[1]
        .render_data
        .as_ref()
        .unwrap()
        .draw_calls
        .is_empty());
    let displacement = FieldData::inline(
        AnalysisFieldLocation::Node,
        3,
        vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0],
        "structural.displacement",
        "m",
    );
    let (deformed, true_scale) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        Some(&displacement),
        "true",
        1.0,
        false,
    )
    .unwrap();
    assert_eq!(true_scale, 1.0);
    assert_ne!(
        deformed.chunks[0].vertices[1].position,
        scene.chunks[0].vertices[1].position
    );
    let (undeformed, _) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        Some(&displacement),
        "undeformed",
        1.0,
        false,
    )
    .unwrap();
    assert_eq!(
        undeformed.chunks[0].vertices[1].position,
        scene.chunks[0].vertices[1].position
    );
    assert_eq!(
        undeformed.chunks[0].vertices[1].color,
        deformed.chunks[0].vertices[1].color
    );
    let (exaggerated, exaggerated_scale) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        Some(&displacement),
        "exaggerated",
        2.0,
        false,
    )
    .unwrap();
    assert!(exaggerated_scale >= 2.0);
    assert_eq!(
        exaggerated.chunks[0].vertices[1].color,
        scene.chunks[0].vertices[1].color
    );
    let (outlined, _) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        Some(&displacement),
        "true",
        1.0,
        true,
    )
    .unwrap();
    assert_eq!(outlined.chunks.len(), deformed.chunks.len() + 1);
    assert_eq!(
        outlined
            .chunks
            .iter()
            .find(|chunk| chunk.label.as_deref() == Some("Undeformed outline"))
            .unwrap()
            .vertices[0]
            .position,
        [0.0, 0.0, 0.0]
    );
}

#[test]
fn integration_point_values_are_averaged_per_element() {
    let field = FieldData::inline(
        AnalysisFieldLocation::Element,
        1,
        vec![1.0, 3.0, 5.0, 7.0],
        "integration point temperature",
        "K",
    );
    assert_eq!(field_magnitude(&field, 0, 2).unwrap(), 2.0);
    assert_eq!(field_magnitude(&field, 1, 2).unwrap(), 6.0);
}

#[test]
fn element_colours_follow_owner_indices_without_nodal_smoothing() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 2,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "reversed-owners".into(),
            vertices: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 0.0],
            ],
            triangles: vec![[0, 1, 2], [1, 3, 2]],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2), Some(3)],
            triangle_volume_element_indices: vec![Some(1), Some(0)],
            second_side: None,
        }],
    };
    let field = FieldData::inline(
        AnalysisFieldLocation::Element,
        1,
        vec![2.0, 8.0],
        "von Mises stress",
        "Pa",
    );
    let (scene, _) = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        None,
        "undeformed",
        1.0,
        false,
    )
    .unwrap();
    let surface = &scene.chunks[0];
    for vertex in &surface.vertices[..3] {
        assert_eq!(vertex.color, scalar_color(8.0, 2.0, 8.0));
    }
    for vertex in &surface.vertices[3..6] {
        assert_eq!(vertex.color, scalar_color(2.0, 2.0, 8.0));
    }
    // Shared geometry nodes do not blend the two distinct element values.
    assert_eq!(surface.vertices[1].position, surface.vertices[3].position);
    assert_ne!(surface.vertices[1].color, surface.vertices[3].color);
}

/// Closed unit-cube surface, `n` x `n` quads per face, wound outward.
fn dense_cube_topology(n: usize) -> AnalysisRenderTopology {
    let mut vertices = Vec::new();
    let mut triangles = Vec::new();
    let mut index = std::collections::HashMap::new();
    let mut vertex = |p: [f64; 3], vertices: &mut Vec<[f64; 3]>| -> u32 {
        let key = p.map(|v| (v * 1.0e6).round() as i64);
        *index.entry(key).or_insert_with(|| {
            vertices.push(p);
            (vertices.len() - 1) as u32
        })
    };
    for axis in 0..3 {
        for side in [0.0, 1.0] {
            for i in 0..n {
                for j in 0..n {
                    let point = |a: usize, b: usize| {
                        let mut p = [0.0; 3];
                        p[axis] = side;
                        p[(axis + 1) % 3] = a as f64 / n as f64;
                        p[(axis + 2) % 3] = b as f64 / n as f64;
                        p
                    };
                    let q = [
                        point(i, j),
                        point(i + 1, j),
                        point(i + 1, j + 1),
                        point(i, j + 1),
                    ]
                    .map(|p| vertex(p, &mut vertices));
                    // (axis+1, axis+2) is right-handed about +axis; flip on the low side.
                    if side == 1.0 {
                        triangles.push([q[0], q[1], q[2]]);
                        triangles.push([q[0], q[2], q[3]]);
                    } else {
                        triangles.push([q[0], q[2], q[1]]);
                        triangles.push([q[0], q[3], q[2]]);
                    }
                }
            }
        }
    }
    let vertex_count = vertices.len();
    let triangle_count = triangles.len();
    AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "cube".into(),
            vertices,
            triangles,
            regions: vec![],
            vertex_volume_node_indices: (0..vertex_count).map(Some).collect(),
            triangle_volume_element_indices: vec![Some(0); triangle_count],
            second_side: None,
        }],
    }
}

// witness: FEA-STRUCTURAL-PUBLIC-001/result_publication_defects @
//   linear_structural/tet10/numerical_kernel; coverage: partial;
//   boundary: a dense poster scene draws only its boundary triangles and, by default, feature
//   edges (the cube's 12 creases) instead of the full mesh wireframe; rendering itself is not
//   covered.
#[test]
fn dense_poster_scene_draws_boundary_triangles_and_feature_edges_only() {
    let n = 50;
    let topology = dense_cube_topology(n);
    let (scene, _) =
        scene_from_topology("run", &topology, None, None, "undeformed", 1.0, false).unwrap();
    let triangles = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.render_data.pipeline_type == PipelineType::Triangles)
        .map(|chunk| chunk.triangle_count())
        .sum::<usize>();
    assert_eq!(triangles, 12 * n * n);
    assert!(triangles > FULL_MESH_EDGE_TRIANGLE_LIMIT);
    let lines = scene
        .chunks
        .iter()
        .filter(|chunk| chunk.render_data.pipeline_type == PipelineType::Lines)
        .collect::<Vec<_>>();
    assert!(lines
        .iter()
        .all(|chunk| chunk.label.as_deref() == Some("Feature edges")));
    let segments = lines
        .iter()
        .map(|chunk| chunk.vertices.len() / 2)
        .sum::<usize>();
    assert_eq!(
        segments,
        12 * n,
        "only the cube's 12 crease edges are drawn"
    );
}

/// A result view of a coarse mesh draws its field with feature edges only: the full wireframe
/// (one line per mesh edge) reads as dots over the field at poster size. The mesh view keeps it.
#[test]
fn result_views_swap_the_full_wireframe_for_feature_edges() {
    let n = 4;
    let topology = dense_cube_topology(n);
    let (mut scene, _) =
        scene_from_topology("run", &topology, None, None, "undeformed", 1.0, false).unwrap();
    let segments = |scene: &GeometryScene, label: &str| {
        scene
            .chunks
            .iter()
            .filter(|chunk| chunk.render_data.pipeline_type == PipelineType::Lines)
            .filter(|chunk| chunk.label.as_deref() == Some(label))
            .map(|chunk| chunk.vertices.len() / 2)
            .sum::<usize>()
    };
    assert!(segments(&scene, "Solver mesh edges") > 12 * n);
    use_result_view_edges(&mut scene);
    assert_eq!(segments(&scene, "Solver mesh edges"), 0);
    assert_eq!(segments(&scene, "Feature edges"), 12 * n);
    // Applying it again changes nothing.
    let chunks = scene.chunks.len();
    use_result_view_edges(&mut scene);
    assert_eq!(scene.chunks.len(), chunks);
}

fn triangle_with_stress(values: Vec<f64>) -> (AnalysisRenderTopology, FieldData) {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: vec![Some(0)],
            second_side: None,
        }],
    };
    let field = FieldData::inline(AnalysisFieldLocation::Node, 1, values, "stress", "Pa");
    (topology, field)
}

fn scene_with(
    field_values: Vec<f64>,
    extremes: Option<(f64, f64)>,
    fixed: Option<(f64, f64)>,
) -> GeometryScene {
    let (topology, field) = triangle_with_stress(field_values);
    scene_from_topology_with_stats(
        "run",
        &topology,
        Some(&field),
        None,
        "undeformed",
        1.0,
        false,
        Some(SceneStats {
            element_count: 1,
            scale: legend::ScalarScale { extremes, fixed },
            ..SceneStats::default()
        }),
    )
    .unwrap()
    .0
}

#[test]
fn a_study_range_fixes_the_scale_clips_and_states_the_true_extremes() {
    // Before G70 a given range was widened to the data: the bar ran 0 to 14.2 MPa and the
    // 6 MPa vertex took the colour 42 % up the bar. With the study's 0–12 MPa range the bar
    // stays 0–12 MPa, 6 MPa takes the middle colour, 14.2 MPa saturates at the top colour, and
    // the legend states the 14.2 MPa peak above the range.
    let scene = scene_with(vec![0.0, 6e6, 14.2e6], None, Some((0.0, 12e6)));
    let legend = scene
        .overlay
        .as_ref()
        .unwrap()
        .scalar_legend
        .clone()
        .unwrap();
    assert_eq!((legend.minimum, legend.maximum), (0.0, 12e6));
    assert_eq!(legend.range_source, ScalarRangeSource::Study);
    assert_eq!(legend.above, Some(14.2e6));
    assert_eq!(legend.below, None);
    let colors: Vec<_> = scene.chunks[0].vertices.iter().map(|v| v.color).collect();
    assert_eq!(colors[1], scalar_color(0.5, 0.0, 1.0));
    assert_eq!(colors[2], scalar_color(1.0, 0.0, 1.0));
    assert_eq!(colors[0], scalar_color(0.0, 0.0, 1.0));
    // True extremes beyond the drawn surface (an interior minimum) are stated too.
    let interior = scene_with(vec![1e6, 6e6, 9e6], Some((-2e6, 9e6)), Some((0.0, 12e6)));
    let legend = interior.overlay.unwrap().scalar_legend.unwrap();
    assert_eq!((legend.below, legend.above), (Some(-2e6), None));
}

#[test]
fn without_a_study_range_the_scale_still_follows_the_data() {
    let scene = scene_with(vec![0.0, 6e6, 14.2e6], Some((0.0, 12e6)), None);
    let legend = scene.overlay.unwrap().scalar_legend.unwrap();
    assert_eq!((legend.minimum, legend.maximum), (0.0, 14.2e6));
    assert_eq!(legend.range_source, ScalarRangeSource::Data);
    assert_eq!((legend.below, legend.above), (None, None));
}

/// A field scene keeps, per drawn triangle, the solver volume element it came from and each
/// vertex's undeformed position, so a pick on the deformed shape can name the element and the
/// reference point it hit.
#[test]
fn field_scene_chunks_name_each_triangles_element_and_reference_corners() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 8,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]],
            regions: vec![],
            vertex_volume_node_indices: vec![Some(0), Some(1), Some(2)],
            triangle_volume_element_indices: vec![Some(7)],
            second_side: None,
        }],
    };
    let displacement = FieldData::inline(
        AnalysisFieldLocation::Node,
        3,
        vec![0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0, 0.1, 0.0],
        "structural.displacement",
        "m",
    );
    let (scene, _) = scene_from_topology(
        "run",
        &topology,
        Some(&displacement),
        Some(&displacement),
        "true",
        1.0,
        false,
    )
    .unwrap();
    let chunk = &scene.chunks[0];
    let source = chunk.field_source.as_deref().expect("field scene source");
    assert_eq!(source.triangle_elements, vec![Some(7)]);
    assert_eq!(
        source.reference_positions,
        vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    );
    // The drawn vertex moved; its reference did not.
    assert_eq!(chunk.vertices[1].position, [1.1, 0.0, 0.0]);
}

/// The triangles of a fine mesh come in any order, and its fields are stored in many blocks. Each
/// drawn value set is read once and in stored order, whatever the order of the triangles.
#[test]
fn a_view_reads_each_drawn_value_once_in_stored_order() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 4,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            triangles: vec![[0, 1, 2]; 6],
            regions: vec![],
            second_side: None,
            vertex_volume_node_indices: vec![Some(2), Some(0), Some(1)],
            triangle_volume_element_indices: [3, 0, 2, 0, 1, 3].map(Some).to_vec(),
        }],
    };
    let stress = FieldData::inline(
        AnalysisFieldLocation::Element,
        6,
        vec![1.0; 24],
        "structural.stress",
        "Pa",
    );
    let displacement = FieldData::inline(
        AnalysisFieldLocation::Node,
        3,
        vec![0.1; 9],
        "structural.displacement",
        "m",
    );
    for (field, shape, stress_reads, displacement_reads) in [
        (&stress, "undeformed", vec![0, 6, 12, 18], vec![0, 3, 6]),
        (&displacement, "exaggerated", vec![], vec![0, 3, 6]),
    ] {
        stress.reads.borrow_mut().clear();
        let moved = Some(&displacement);
        scene_from_topology("run", &topology, Some(field), moved, shape, 1.0, false).unwrap();
        assert_eq!(*stress.reads.borrow(), stress_reads, "{shape}");
        assert_eq!(*displacement.reads.borrow(), displacement_reads, "{shape}");
    }
}

/// A view that draws each quadratic face by its corners compares them with the midside nodes it
/// leaves out. Those nodes come in any order too: each value set is read once, in stored order.
#[test]
fn a_view_of_corners_reads_each_dropped_node_once_in_stored_order() {
    let topology = AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: 1,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0; 3]; 6],
            triangles: vec![[0, 1, 2]],
            regions: vec![],
            second_side: None,
            vertex_volume_node_indices: (0..6).map(Some).collect(),
            triangle_volume_element_indices: vec![Some(0)],
        }],
    };
    let values = |components: usize| (0..6 * components).map(|i| i as f64).collect();
    let node = AnalysisFieldLocation::Node;
    let stress = FieldData::inline(node, 6, values(6), "structural.nodal_stress", "Pa");
    let displacement = FieldData::inline(node, 3, values(3), "structural.displacement", "m");
    let dropped = [[2, 0, 5], [0, 1, 3], [1, 2, 4], [2, 0, 5]];
    let approximation = SurfaceApproximation::of_dropped(
        crate::analysis::SurfaceDetail::Corners,
        &topology,
        &dropped,
        Some(&stress),
        Some(&displacement),
        1.0,
    )
    .unwrap();
    assert!(approximation.position_error_m > 0.0);
    assert!(approximation.value_error.unwrap() > 0.0);
    assert_eq!(*stress.reads.borrow(), [0, 6, 12, 18, 24, 30]);
    assert_eq!(*displacement.reads.borrow(), [0, 3, 6, 9, 12, 15]);
}

/// The surface of a joint whose triangles `second` are drawn as the body on its second side.
fn joint_surface(
    triangles: Vec<[u32; 3]>,
    nodes: Vec<usize>,
    second: std::ops::Range<u32>,
) -> AnalysisRenderTopology {
    let drawn = crate::analysis::AnalysisRenderTriangleRange {
        start: second.start,
        count: second.end - second.start,
    };
    AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: triangles.len(),
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "mesh".into(),
            vertices: vec![[0.0; 3]; nodes.len()],
            regions: vec![],
            second_side: Some(crate::analysis::AnalysisSecondSide {
                bodies: Vec::new(),
                fields: Vec::new(),
                triangles: vec![drawn],
            }),
            vertex_volume_node_indices: nodes.into_iter().map(Some).collect(),
            triangle_volume_element_indices: (0..triangles.len()).map(Some).collect(),
            triangles,
        }],
    }
}

/// A temperature with a value on each side of a joint at each of its six nodes.
fn joint_temperature() -> FieldData {
    let side = |first: f64| {
        let values = (0..6).map(|node| first + f64::from(node * node)).collect();
        FieldData::inline(AnalysisFieldLocation::Node, 1, values, "temperature", "K")
    };
    let mut field = side(300.0);
    field.second_side = Some(Box::new(side(400.0)));
    field
}

/// Each side of a joint has its own stored field. The nodes drawn on a side are read from that
/// side's field, once and in stored order, and from no other.
#[test]
fn a_view_reads_each_side_of_a_joint_once_in_stored_order() {
    let triangles = vec![[0, 1, 2], [2, 1, 0], [3, 2, 1], [1, 2, 3]];
    let topology = joint_surface(triangles, vec![5, 3, 1, 0], 2..4);
    let field = joint_temperature();
    let shape = "undeformed";
    scene_from_topology("run", &topology, Some(&field), None, shape, 1.0, false).unwrap();
    assert_eq!(*field.reads.borrow(), [1, 3, 5]);
    let second = field.second_side.as_ref().unwrap();
    assert_eq!(*second.reads.borrow(), [0, 1, 3]);
}

/// The same for the midside nodes that a view of corners leaves out.
#[test]
fn a_view_of_corners_reads_each_side_of_a_joint_once_in_stored_order() {
    let topology = joint_surface(vec![[0, 1, 2], [2, 1, 0]], (0..6).collect(), 1..2);
    let field = joint_temperature();
    let values = (0..18).map(f64::from).collect();
    let node = AnalysisFieldLocation::Node;
    let displacement = FieldData::inline(node, 3, values, "structural.displacement", "m");
    let first = [[2, 0, 4], [0, 1, 3], [1, 2, 4]];
    let second = [[5, 1, 3], [1, 2, 3], [2, 5, 3]];
    SurfaceApproximation::of_dropped(
        crate::analysis::SurfaceDetail::Corners,
        &topology,
        &[first, second].concat(),
        Some(&field),
        Some(&displacement),
        1.0,
    )
    .unwrap();
    assert_eq!(*field.reads.borrow(), [0, 1, 2, 3, 4]);
    let side = field.second_side.as_ref().unwrap();
    assert_eq!(*side.reads.borrow(), [1, 2, 3, 5]);
    assert_eq!(*displacement.reads.borrow(), [0, 3, 6, 9, 12, 15]);
}
