//! Every reader of a stored complex field takes each (re, im) pair as one value. The expected
//! magnitudes are worked out here from the pairs; a second, real field holds them, so a view of
//! the complex field must equal the view of that field, element by element.
use super::super::*;
use super::volume::{build_volume_scene, SectionPlaneChoice, VolumeViewKind, VolumeViewRequest};
use super::{build_scene_view, extrema::field_extrema, page_real_values};
use crate::operations::OperationContext;
use runmat_analysis_core::{
    AnalysisField, AnalysisFieldLayout, ComplexRepresentation, FieldLocation, ObservationQuantity,
};
use runmat_analysis_fea::results::field::RecoveredFieldNumericRepresentation;
use runmat_analysis_fea::ComputeBackend;
use runmat_meshing_core::fixtures::layered_box_mesh;
use runmat_meshing_core::CanonicalMeshingContract;
use runmat_plot::field_volume::Reduction;
use runmat_plot::GeometryScene;

const RUN: &str = "run_complex_fields";
const VECTOR: &str = "maxwell.element_electric_field";
const VECTOR_SIZE: &str = "probe.vector_magnitude";
const TWO_SETS: &str = "probe.two_sets";
const SCALAR: &str = "probe.pressure";
const SCALAR_SIZE: &str = "probe.pressure_magnitude";
const DISPLACEMENT: &str = "structural.displacement";
const REAL_VECTOR: &str = "probe.displacement";

struct Fixture {
    _host: super::super::tests::AnalysisTestHost,
    _directory: tempfile::TempDir,
    mesh_path: String,
    run: AnalysisRunResult,
    /// The stored numbers and the hand-worked magnitudes of the element vector and node scalar.
    vector: Vec<f64>,
    vector_size: Vec<f64>,
    scalar: Vec<f64>,
    scalar_size: Vec<f64>,
}

fn fixture() -> Fixture {
    let host = super::super::tests::analysis_test_guard();
    let directory = tempfile::tempdir().unwrap();
    let mesh = layered_box_mesh(
        [2, 2, 1],
        [1.0, 2.0, 1.0],
        &[(1.0, "lower"), (3.0, "upper")],
    );
    let mesh_path = directory.path().join("mesh.cbor");
    runmat_filesystem::write(mesh_path.clone(), mesh.canonical_encode().unwrap()).unwrap();
    let elements = mesh.topology.volume_elements.len();
    let nodes = mesh.topology.nodes.len();
    // The three directions are out of phase, and neighbours in storage differ in size.
    let size = |entity: usize, count: usize| 1.0 + ((entity * 7 + 3) % count) as f64;
    let mut vector = Vec::new();
    let mut vector_size = Vec::new();
    for element in 0..elements {
        let s = size(element, elements);
        // 1 + 4 + (4 + 16) = 25: the magnitude is 5 s.
        vector.extend([s, 0.0, 0.0, -2.0 * s, 2.0 * s, 4.0 * s]);
        vector_size.push(5.0 * s);
    }
    // Two value sets per element, of the magnitudes 5 s and 15 s.
    let two_sets = vector.chunks_exact(6).flat_map(|set| {
        let larger = set.iter().map(|value| 3.0 * value);
        set.iter().copied().chain(larger).collect::<Vec<_>>()
    });
    let two_sets = two_sets.collect::<Vec<_>>();
    let mut scalar = Vec::new();
    let mut scalar_size = Vec::new();
    for node in 0..nodes {
        let s = size(node, nodes);
        scalar.extend([-3.0 * s, 4.0 * s]);
        scalar_size.push(5.0 * s);
    }
    let complex =
        |layout: AnalysisFieldLayout| layout.representation(ComplexRepresentation::Complex);
    let electric = ObservationQuantity::ElectricField;
    let pressure = ObservationQuantity::AcousticPressure;
    let mut run = analysis_run_linear_static_with_options(
        &super::super::tests::sample_model(),
        ComputeBackend::Cpu,
        AnalysisRunOptions::default(),
        OperationContext::new(None, None),
    )
    .unwrap()
    .data;
    run.run_id = RUN.into();
    run.run.fields = vec![
        AnalysisField::host_f64(
            VECTOR,
            complex(AnalysisFieldLayout::vector3(
                electric,
                FieldLocation::Element,
            )),
            vec![elements, 3, 2],
            vector.clone(),
        ),
        AnalysisField::host_f64(
            VECTOR_SIZE,
            AnalysisFieldLayout::scalar(electric, FieldLocation::Element),
            vec![elements],
            vector_size.clone(),
        ),
        AnalysisField::host_f64(
            TWO_SETS,
            complex(AnalysisFieldLayout::vector3(
                electric,
                FieldLocation::Element,
            )),
            vec![2 * elements, 3, 2],
            two_sets,
        ),
        AnalysisField::host_f64(
            SCALAR,
            complex(AnalysisFieldLayout::scalar(pressure, FieldLocation::Node)),
            vec![nodes, 2],
            scalar.clone(),
        ),
        AnalysisField::host_f64(
            SCALAR_SIZE,
            AnalysisFieldLayout::scalar(pressure, FieldLocation::Node),
            vec![nodes],
            scalar_size.clone(),
        ),
        AnalysisField::host_f64(
            DISPLACEMENT,
            complex(AnalysisFieldLayout::vector3(
                ObservationQuantity::Displacement,
                FieldLocation::Node,
            )),
            vec![nodes, 3, 2],
            (0..nodes * 6).map(|index| -0.01 * index as f64).collect(),
        ),
        AnalysisField::host_f64(
            REAL_VECTOR,
            AnalysisFieldLayout::vector3(ObservationQuantity::Displacement, FieldLocation::Node),
            vec![nodes, 3],
            (0..nodes * 3).map(|index| index as f64 - 20.0).collect(),
        ),
    ];
    run.render_topology = render_topology_from_solver_mesh(Some(&mesh));
    let root = directory.path().join("results");
    let store = storage::FilesystemAnalysisArtifactStore::new(root.clone());
    storage::AnalysisArtifactStore::persist_run(&store, &run).unwrap();
    storage::configure_artifact_store(storage::AnalysisArtifactStoreConfig::Filesystem { root })
        .unwrap();
    Fixture {
        _host: host,
        _directory: directory,
        mesh_path: mesh_path.display().to_string(),
        run,
        vector,
        vector_size,
        scalar,
        scalar_size,
    }
}

fn context() -> OperationContext {
    OperationContext::new(None, None)
}

fn page(field: &str, offset: usize, limit: usize) -> AnalysisFieldPageResult {
    analysis_field_page_by_run_id_op(
        RUN,
        AnalysisFieldSelection::new(field, None),
        AnalysisFieldRequestOptions {
            offset: Some(offset),
            limit: Some(limit),
        },
        context(),
    )
    .unwrap()
    .data
}

fn surface(field: &str) -> GeometryScene {
    let terms = Default::default();
    build_scene_view(RUN, Some(field), "undeformed", 1.0, false, None, &terms)
        .unwrap()
        .0
}

fn legend(scene: &GeometryScene) -> (f64, f64) {
    let legend = scene.overlay.as_ref().unwrap().scalar_legend.as_ref();
    let legend = legend.unwrap();
    (legend.minimum, legend.maximum)
}

/// Position and colour of every drawn vertex.
fn drawn(scene: &GeometryScene) -> Vec<([f32; 3], [f32; 4])> {
    let vertices = scene.chunks.iter().flat_map(|chunk| &chunk.vertices);
    vertices.map(|v| (v.position, v.color)).collect()
}

fn range(values: &[f64]) -> (f64, f64) {
    let low = values.iter().copied().fold(f64::INFINITY, f64::min);
    let high = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (low, high)
}

fn close(left: (f64, f64), right: (f64, f64)) {
    let near = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs();
    assert!(
        near(left.0, right.0) && near(left.1, right.1),
        "{left:?} is not {right:?}"
    );
}

impl Fixture {
    fn section(&self, field: &str) -> GeometryScene {
        let request = VolumeViewRequest {
            field: AnalysisFieldSelection::new(field, None),
            kind: VolumeViewKind::Section,
            reduction: Reduction::Magnitude,
            range: None,
            legend: "magnitude".into(),
            unit: String::new(),
            plane: Some(SectionPlaneChoice {
                axis: 1,
                fraction: 0.3,
            }),
            cap_triangle_budget: 100_000,
        };
        build_volume_scene(RUN, &self.mesh_path, &request)
            .unwrap()
            .0
    }

    /// The probe at every element or node, from the saved run.
    fn probed(&self, field: &str, at: Vec<AnalysisResultsProbeLocation>) -> Vec<f64> {
        let request = AnalysisResultsProbeRequest {
            run_id: RUN.into(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(self.mesh_path.clone()),
            component: None,
            mode: None,
            at: AnalysisResultsProbeTarget::Many(at),
        };
        let probed = analysis_results_probe_by_run_id_op(request, context()).unwrap();
        let AnalysisResultsProbeData::Batch(batch) = probed.data else {
            panic!("a list of locations gives a batch");
        };
        let slots = batch.values.into_iter();
        slots
            .map(|slot| match slot {
                AnalysisResultsProbeSlot::Value(AnalysisResultsProbeValue {
                    value: AnalysisResultsProbeQuantity::Scalar(value),
                    ..
                }) => value,
                other => panic!("{other:?}"),
            })
            .collect()
    }

    /// Extremes with their entity, alike from the saved run and the session.
    fn extremes(&self, field: &str) -> AnalysisResultsExtremaData {
        let request = AnalysisResultsExtremaRequest {
            run_id: RUN.into(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(self.mesh_path.clone()),
            component: None,
            mode: None,
            region: None,
        };
        let saved = analysis_results_extrema_by_run_id_op(request.clone(), context()).unwrap();
        let session = analysis_results_extrema_op(&self.run, request, context()).unwrap();
        assert_eq!(saved.data, session.data);
        saved.data
    }

    /// Views, extremes and stored plot range of `field` against its hand-worked `magnitudes`,
    /// which the real field `reference` also holds.
    fn assert_views(&self, field: &str, reference: &str, magnitudes: &[f64]) {
        let expected = range(magnitudes);
        let index = storage::load_render_tile_index(RUN).unwrap().unwrap();
        let stored = index.field_summaries.iter().find(|s| s.field_id == field);
        let stored = stored.unwrap();
        close((stored.minimum, stored.maximum), expected);
        for (view, reference) in [
            (surface(field), surface(reference)),
            (self.section(field), self.section(reference)),
        ] {
            assert!(!drawn(&view).is_empty());
            for (view, reference) in drawn(&view).iter().zip(drawn(&reference)) {
                assert_eq!(view.0, reference.0);
                for (view, reference) in view.1.iter().zip(reference.1) {
                    assert!((view - reference).abs() < 1e-4, "{view} is not {reference}");
                }
            }
            assert_eq!(drawn(&view).len(), drawn(&reference).len());
        }
        close(legend(&surface(field)), expected);
        let drawn_extremes =
            field_extrema(RUN, &AnalysisFieldSelection::new(field, None), None, None).unwrap();
        close(
            (drawn_extremes.minimum.value, drawn_extremes.maximum.value),
            expected,
        );
        let at = |value: f64| magnitudes.iter().position(|size| *size == value).unwrap();
        assert_eq!(drawn_extremes.minimum.entity, at(expected.0));
        assert_eq!(drawn_extremes.maximum.entity, at(expected.1));
        let read = self.extremes(field);
        close((read.min.value, read.max.value), expected);
        assert_eq!(read.count, magnitudes.len());
        let entity = |extremum: &AnalysisResultsExtremum| extremum.element.or(extremum.node);
        assert_eq!(entity(&read.min), Some(at(expected.0)));
        assert_eq!(entity(&read.max), Some(at(expected.1)));
    }
}

/// Reads `field` in pages of `limit` values and joins the stored numbers.
fn paged(field: &str, limit: usize) -> Vec<f64> {
    let mut stored = Vec::new();
    let mut offset = 0;
    loop {
        let page = page(field, offset, limit);
        assert_eq!(page.offset, offset);
        let AnalysisFieldPageValues::ComplexInterleaved(values) = page.values else {
            panic!("{field} is complex");
        };
        assert_eq!(values.len(), 2 * page.count);
        stored.extend(values);
        offset += page.count;
        assert_eq!(page.truncated, page.offset > 0 || offset < page.total_count);
        if offset == page.total_count {
            return stored;
        }
        assert_eq!(page.count, limit);
    }
}

#[test]
fn a_complex_vector_field_is_read_as_six_numbers_per_element() {
    let fixture = fixture();
    let elements = fixture.vector_size.len();
    let first = page(VECTOR, 0, 3);
    assert_eq!((first.count, first.total_count), (3, 3 * elements));
    let descriptor = &first.descriptor;
    assert_eq!(descriptor.shape, [elements, 3]);
    assert_eq!(descriptor.value_count, 3 * elements);
    assert_eq!(descriptor.entity_count, elements);
    assert_eq!(descriptor.component_count, Some(3));
    assert_eq!(descriptor.size_bytes, Some(48 * elements as u64));
    assert_eq!(descriptor.dtype, "complex");
    assert_eq!(
        descriptor.numeric_representation,
        Some(RecoveredFieldNumericRepresentation::ComplexInterleaved)
    );
    // A page limit that cuts through the three directions loses and repeats nothing.
    for limit in [1, 4, 5, usize::MAX] {
        assert_eq!(paged(VECTOR, limit), fixture.vector);
    }
    let end = page(VECTOR, 3 * elements, 3);
    assert_eq!((end.count, end.total_count), (0, 3 * elements));
    assert_eq!(
        end.values,
        AnalysisFieldPageValues::ComplexInterleaved(vec![])
    );

    fixture.assert_views(VECTOR, VECTOR_SIZE, &fixture.vector_size);
    let (nodes, corners) = super::extrema::solver_mesh_entities(&fixture.mesh_path).unwrap();
    let centres = corners.iter().enumerate().map(|(element, corners)| {
        let sum = |axis: usize| corners.iter().map(|&node| nodes[node][axis]).sum::<f64>();
        let point_m = [0, 1, 2].map(|axis| sum(axis) / corners.len() as f64);
        AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
            element,
            point_m,
        })
    });
    let probed = fixture.probed(VECTOR, centres.collect());
    assert_eq!(probed.len(), elements);
    for (probed, expected) in probed.into_iter().zip(&fixture.vector_size) {
        close((probed, probed), (*expected, *expected));
    }
}

#[test]
fn a_complex_scalar_field_is_read_as_two_numbers_per_node() {
    let fixture = fixture();
    let nodes = fixture.scalar_size.len();
    let first = page(SCALAR, 0, 3);
    assert_eq!((first.count, first.total_count), (3, nodes));
    assert_eq!(first.descriptor.shape, [nodes]);
    for limit in [1, 4, usize::MAX] {
        assert_eq!(paged(SCALAR, limit), fixture.scalar);
    }
    fixture.assert_views(SCALAR, SCALAR_SIZE, &fixture.scalar_size);
    let at = (0..nodes)
        .map(|node| AnalysisResultsProbeLocation::Node(AnalysisResultsProbeNode { node }));
    let probed = fixture.probed(SCALAR, at.collect());
    for (probed, expected) in probed.into_iter().zip(&fixture.scalar_size) {
        close((probed, probed), (*expected, *expected));
    }
}

/// A real field keeps its page, its description and its stored range.
#[test]
fn a_real_field_is_read_as_one_number_per_value() {
    let fixture = fixture();
    let stored = fixture.run.run.fields.last().unwrap();
    let values = stored.as_host_f64().unwrap();
    let nodes = stored.shape[0];
    let part = page(REAL_VECTOR, 4, 5);
    assert_eq!(
        part.values,
        AnalysisFieldPageValues::Real(values[4..9].to_vec())
    );
    let mut whole = page(REAL_VECTOR, 0, usize::MAX);
    assert_eq!(
        page_real_values(std::mem::replace(
            &mut whole.values,
            AnalysisFieldPageValues::Real(vec![]),
        )),
        values
    );
    assert_eq!(
        serde_json::to_value(&whole.descriptor).unwrap(),
        serde_json::json!({
            "field_id": REAL_VECTOR,
            "family": whole.descriptor.family,
            "layout": {
                "quantity": "displacement",
                "location": "node",
                "value_shape": "vector3",
                "ordinal": { "kind": "single" },
            },
            "topology_id": whole.descriptor.topology_id,
            "element_kind": whole.descriptor.element_kind,
            "class_name": "fea.Field",
            "kind": "vector",
            "dtype": "double",
            "unit": "m",
            "location": "node",
            "shape": [nodes, 3],
            "element_count": 3 * nodes,
            "entity_count": nodes,
            "value_count": 3 * nodes,
            "component_count": 3,
            "residency": "cpu",
            "storage": whole.descriptor.storage,
            "size_bytes": 24 * nodes,
            "paging": whole.descriptor.paging,
            "storageRef": whole.descriptor.storage_ref,
        })
    );
    let sizes = values
        .chunks_exact(3)
        .map(|v| v.iter().map(|x| x * x).sum::<f64>().sqrt())
        .collect::<Vec<_>>();
    let index = storage::load_render_tile_index(RUN).unwrap().unwrap();
    let summary = |id: &str| {
        let found = index.field_summaries.iter().find(|s| s.field_id == id);
        found.map(|s| (s.minimum, s.maximum)).unwrap()
    };
    assert_eq!(summary(REAL_VECTOR), range(&sizes));
    assert_eq!(summary(SCALAR_SIZE), range(&fixture.scalar_size));
    assert_eq!(legend(&surface(SCALAR_SIZE)), range(&fixture.scalar_size));
}

/// A new result stores the range its picture is coloured in; for an old one it is read from the
/// values. Both are the same, also when an element holds several value sets.
#[test]
fn the_stored_range_and_the_range_of_the_values_are_the_same() {
    let fixture = fixture();
    let index = storage::load_render_tile_index(RUN).unwrap().unwrap();
    assert_eq!(index.field_summaries.len(), fixture.run.run.fields.len());
    for summary in &index.field_summaries {
        let selection = AnalysisFieldSelection::new(&summary.field_id, None);
        let read = super::super::field_range::drawn_range(RUN, &selection).unwrap();
        let stored = (summary.minimum, summary.maximum);
        assert_eq!(read, stored, "{}", summary.field_id);
        assert_eq!(legend(&surface(&summary.field_id)), stored);
    }
    let summary = index.field_summaries.iter();
    let mut summary = summary.filter(|summary| summary.field_id == TWO_SETS);
    let summary = summary.next().unwrap();
    // The element's colour is the mean of its two magnitudes, 10 s.
    let (low, high) = range(&fixture.vector_size);
    close((summary.minimum, summary.maximum), (2.0 * low, 2.0 * high));
}

/// No phase is chosen, so a complex displacement can't say where the body is. It keeps its
/// shape, whichever field colours it.
#[test]
fn a_complex_displacement_leaves_the_shape_undeformed() {
    let _fixture = fixture();
    for field in [None, Some(SCALAR_SIZE), Some(DISPLACEMENT)] {
        let view = |shape: &str| {
            let terms = Default::default();
            build_scene_view(RUN, field, shape, 1.0, false, None, &terms).unwrap()
        };
        let still = drawn(&view("undeformed").0);
        for shape in ["true", "exaggerated"] {
            let (scene, scale, _) = view(shape);
            assert_eq!(scale, 0.0, "{field:?} {shape}");
            assert!(drawn(&scene) == still, "{field:?} {shape}");
        }
    }
}
