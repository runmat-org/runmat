use super::*;
use runmat_geometry_core::{PreviewMeasure, PreviewSurfacePatch};

#[test]
fn one_tetrahedron_counts_its_edges_faces_nodes_and_node_pairs() {
    let linear = SolidMeshCounts {
        vertices: 4,
        tetrahedra: 1,
        boundary_facets: 4,
        order: ElementOrder::Tet4,
    };
    assert_eq!((linear.edges(), linear.faces()), (6, 4));
    assert_eq!((linear.nodes(), linear.node_pairs()), (4, 6));
    let quadratic = SolidMeshCounts {
        order: ElementOrder::Tet10,
        ..linear
    };
    assert_eq!((quadratic.nodes(), quadratic.node_pairs()), (10, 45));
}

/// A 100 x 100 x 3 mm plate: two flat faces with 3 mm of material behind them.
fn plate() -> PreviewMeasure {
    let face = 0.1 * 0.1;
    PreviewMeasure {
        volume_m3: face * 0.003,
        area_m2: 2.0 * face,
        patches: vec![PreviewSurfacePatch {
            area_m2: 2.0 * face,
            radius_m: None,
            thickness_m: Some(0.003),
            face_thickness_m: Some(0.003),
            gap_m: None,
            width_m: None,
        }],
    }
}

fn settings(target: f64, deviation: f64) -> MeshingRequestSettings {
    MeshingRequestSettings {
        target_edge_length_m: runmat_types::physical::Length::new(target),
        maximum_chordal_deviation_m: runmat_types::physical::Length::new(deviation),
        ..MeshingRequestSettings::default()
    }
}

#[test]
fn thin_walls_bound_the_size_and_refinement_grows_the_count() {
    let estimate = |target| {
        estimate_solid_mesh_size(&plate(), &settings(target, 1.0e-4))
            .unwrap()
            .counts
            .tetrahedra
    };
    // Above the wall thickness the wall sets the size: a 10 mm and a 30 mm target agree.
    assert_eq!(estimate(0.010), estimate(0.030));
    // Below it the count grows with the inverse cube of the size.
    let ratio = estimate(0.00025) as f64 / estimate(0.0005) as f64;
    assert!((6.0..=8.5).contains(&ratio), "{ratio}");
}

#[test]
fn curved_faces_refine_to_the_chordal_size() {
    let mut curved = plate();
    curved.patches[0].radius_m = Some(0.001);
    let count = |measure: &PreviewMeasure, deviation| {
        estimate_solid_mesh_size(measure, &settings(0.002, deviation))
            .unwrap()
            .counts
    };
    let flat = count(&plate(), 1.0e-5);
    let coarse = count(&curved, 1.0e-4);
    let fine = count(&curved, 1.0e-5);
    assert!(coarse.boundary_facets > flat.boundary_facets);
    assert!(fine.tetrahedra > coarse.tetrahedra);
    assert!(estimate_solid_mesh_size(&plate(), &settings(0.0, 1.0e-4)).is_none());
}

fn measure(json: &str) -> PreviewMeasure {
    serde_json::from_str(json).unwrap()
}

/// Production meshes of five parts (tetrahedra, boundary facets) against the estimate from
/// their preview measures (`runmat-geometry-io` test `preview_measure` writes a measure):
/// - a bracket of three 3 mm plates with 1.1 mm bores;
/// - a tuning fork of 6 x 8 mm bars;
/// - a 150 x 72 x 0.8 mm phone cover;
/// - the cover over a phone frame and its battery, three separate bodies;
/// - a lofted drone arm and the motor pod seated in it, whose pocket clears the pod by 0.1 to
///   0.2 mm. The empty gap once sized the estimate: it read 1,800 times the real mesh.
#[test]
fn estimates_are_within_a_factor_of_five_below_and_two_above_production_meshes() {
    use ElementOrder::{Tet10, Tet4};
    use MeshSizeDriver::{MaximumDeviation, TargetSize, WallThickness};
    let bracket = measure(include_str!(
        "../tests/fixtures/camera_bracket.preview-measure.json"
    ));
    let fork = measure(include_str!(
        "../tests/fixtures/tuning_fork.preview-measure.json"
    ));
    let cover = measure(include_str!(
        "../tests/fixtures/phone_cover.preview-measure.json"
    ));
    let phone = measure(include_str!("../tests/fixtures/phone.preview-measure.json"));
    let arm = measure(include_str!(
        "../tests/fixtures/arm_study.preview-measure.json"
    ));
    let measured = [
        (&bracket, Tet4, None, 1.5, 0.075, 47_156, 10_244, TargetSize),
        (&bracket, Tet4, None, 6.0, 0.3, 18_886, 5_206, WallThickness),
        (&fork, Tet4, None, 3.0, 0.15, 11_757, 3_584, TargetSize),
        (
            &cover,
            Tet4,
            None,
            4.0,
            0.2,
            273_729,
            109_404,
            WallThickness,
        ),
        (
            &phone,
            Tet10,
            Some(1),
            4.0,
            0.2,
            308_842,
            122_212,
            WallThickness,
        ),
        (
            &arm,
            Tet4,
            None,
            3.0,
            0.1,
            190_361,
            24_430,
            MaximumDeviation,
        ),
        (&arm, Tet4, None, 5.0, 0.5, 56_038, 10_132, MaximumDeviation),
    ];
    for (measure, order, cells, target_mm, deviation_mm, tetrahedra, facets, driver) in measured {
        let mut settings = settings(target_mm * 1.0e-3, deviation_mm * 1.0e-3);
        settings.element_order = order;
        settings.cells_across_gap = cells;
        let estimate = estimate_solid_mesh_size(measure, &settings).unwrap();
        let ratio = |estimated: u64, actual: u64| estimated as f64 / actual as f64;
        let elements = ratio(estimate.counts.tetrahedra, tetrahedra);
        let boundary = ratio(estimate.counts.boundary_facets, facets);
        eprintln!(
            "{target_mm} mm / {deviation_mm} mm: tetrahedra {} vs {tetrahedra} ({elements:.2}), facets {} vs {facets} ({boundary:.2}), {:?}",
            estimate.counts.tetrahedra, estimate.counts.boundary_facets, estimate.driver
        );
        assert!(
            (0.2..=2.0).contains(&elements),
            "{target_mm} mm: {elements}"
        );
        assert!(
            (0.2..=2.0).contains(&boundary),
            "{target_mm} mm: {boundary}"
        );
        assert_eq!(
            estimate.driver, driver,
            "{target_mm} mm / {deviation_mm} mm"
        );
    }
}

/// A clearance between two bodies is empty, so its width changes nothing.
#[test]
fn an_empty_gap_does_not_refine_the_estimate() {
    let mut seated = plate();
    seated.patches[0].gap_m = Some(1.0e-4);
    let settings = settings(0.002, 1.0e-4);
    assert_eq!(
        estimate_solid_mesh_size(&seated, &settings),
        estimate_solid_mesh_size(&plate(), &settings)
    );
}
