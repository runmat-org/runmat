//! The component a view shows sets its colors, its legend's name, range and scale, and the
//! limits stated beside it.
use super::legend::{FieldLegendTerms, ShownQuantity};
use super::*;
use crate::analysis::{AnalysisFieldDescriptor, AnalysisRenderMesh, AnalysisRenderTopologySource};
use runmat_analysis_core::ObservationQuantity::{
    ContactPressure, Displacement, Stress, VonMisesStress,
};
use runmat_analysis_core::{
    AnalysisField, AnalysisFieldLayout, FieldLocation, FieldStatistic,
    ObservationComponent as Part, ObservationQuantity,
};
use runmat_plot::geometry_scene::ScalarColorScale;
use runmat_plot::scalar_legend::diverging_color;
use AnalysisResultsComponent::{Index, Named};

/// One triangle on each of `count` elements, side by side.
fn strip(count: usize) -> AnalysisRenderTopology {
    let vertices = (0..count).flat_map(|element| {
        let x = element as f64;
        [[x, 0.0, 0.0], [x + 0.9, 0.0, 0.0], [x, 0.9, 0.0]]
    });
    AnalysisRenderTopology {
        schema_version: "test".into(),
        source: AnalysisRenderTopologySource::AnalysisMesh,
        volume_element_count: count,
        meshes: vec![AnalysisRenderMesh {
            mesh_id: "strip".into(),
            vertices: vertices.collect(),
            triangles: (0..count as u32)
                .map(|element| [3 * element, 3 * element + 1, 3 * element + 2])
                .collect(),
            regions: vec![],
            second_side: None,
            vertex_volume_node_indices: vec![None; 3 * count],
            triangle_volume_element_indices: (0..count).map(Some).collect(),
        }],
    }
}

fn shown(component: AnalysisResultsComponent) -> ShownComponent {
    ShownComponent::component(ObservationQuantity::Stress, 6, Some(component), None).unwrap()
}

fn stress(sets: &[[f64; 6]], component: AnalysisResultsComponent) -> FieldData {
    FieldData::inline(
        AnalysisFieldLocation::Element,
        6,
        sets.concat(),
        "structural.stress",
        "Pa",
    )
    .showing(shown(component))
}

/// The color of each element and the legend.
fn draw(field: &FieldData, elements: usize) -> (Vec<[f32; 4]>, GeometrySceneScalarLegend) {
    let topology = strip(elements);
    let (scene, _) = scene_from_topology(
        "run",
        &topology,
        Some(field),
        None,
        "undeformed",
        1.0,
        false,
    )
    .unwrap();
    let surface = &scene.chunks[0];
    let colors = surface.vertices.chunks(3).map(|corner| corner[0].color);
    (
        colors.take(elements).collect(),
        scene.overlay.unwrap().scalar_legend.unwrap(),
    )
}

const TENSION: [f64; 6] = [100.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const COMPRESSION: [f64; 6] = [-100.0, 0.0, 0.0, 0.0, 0.0, 0.0];
const SHEAR: [f64; 6] = [0.0, 0.0, 0.0, 0.0, 0.0, 100.0];
const PRESSURE: [f64; 6] = [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0];

/// Tension and compression of one size have one von Mises stress and opposite xx stresses.
#[test]
fn colors_and_legend_follow_the_shown_component() {
    let sets = [TENSION, COMPRESSION, SHEAR, PRESSURE];
    let (colors, legend) = draw(&stress(&sets, Named(Part::VonMises)), 4);
    assert_eq!(legend.label, "Von Mises stress");
    assert_eq!(legend.scale, ScalarColorScale::Sequential);
    assert_eq!(legend.minimum, 0.0);
    assert!((legend.maximum - 100.0 * 3.0_f64.sqrt()).abs() < 1e-9);
    assert_eq!(colors[0], colors[1]);
    assert_eq!(colors[2], scalar_color(1.0, 0.0, 1.0), "shear is highest");
    assert_eq!(colors[3], scalar_color(0.0, 0.0, 1.0), "pressure is zero");

    let (colors, legend) = draw(&stress(&sets, Index(0)), 4);
    assert_eq!(legend.label, "Stress XX");
    assert_eq!(legend.scale, ScalarColorScale::Diverging);
    assert_eq!((legend.minimum, legend.maximum), (-100.0, 100.0));
    for (element, value) in [100.0, -100.0, 0.0, -100.0].into_iter().enumerate() {
        let [r, g, b] = diverging_color(value, -100.0, 100.0);
        assert_eq!(colors[element], [r, g, b, 1.0], "element {element}");
    }

    let (_, legend) = draw(&stress(&sets, Named(Part::Trace)), 4);
    assert_eq!((legend.minimum, legend.maximum), (-300.0, 100.0));
    let (_, legend) = draw(&stress(&sets, Named(Part::MinimumPrincipal)), 4);
    assert_eq!(legend.minimum, -100.0);
    assert!(legend.maximum.abs() < 1e-9);
}

/// Surface that no stored value belongs to is told apart from a value of zero.
#[test]
fn surface_without_a_value_does_not_look_like_zero() {
    let field = stress(&[TENSION, COMPRESSION, SHEAR], Index(0));
    let mut topology = strip(3);
    topology.meshes[0].triangle_volume_element_indices[1] = None;
    let draw = scene_from_topology(
        "run",
        &topology,
        Some(&field),
        None,
        "undeformed",
        1.0,
        false,
    );
    let vertices = &draw.unwrap().0.chunks[0].vertices;
    let (none, zero) = (vertices[3].color, vertices[6].color);
    assert_eq!(none, bodies::UNCOLORED_BY_SIGN);
    assert!(
        (0..3).all(|channel| zero[channel] - none[channel] > 0.4),
        "{zero:?} {none:?}"
    );
}

/// The range covers every stored value, also of elements the surface doesn't show.
#[test]
fn a_component_s_range_covers_every_stored_value() {
    let sets = [TENSION, COMPRESSION, SHEAR, PRESSURE];
    let range = |component| {
        component_range::component_range("range", &stress(&sets, component), None).unwrap()
    };
    assert_eq!(range(Index(0)), (-100.0, 100.0));
    assert_eq!(range(Named(Part::Trace)), (-300.0, 100.0));
    assert_eq!(range(Index(5)), (0.0, 100.0));
    // The same again, from the kept ranges.
    assert_eq!(range(Index(0)), (-100.0, 100.0));
}

fn field(id: &str, layout: AnalysisFieldLayout) -> AnalysisFieldDescriptor {
    let components = layout.component_count().unwrap();
    let shape = if components == 1 {
        vec![1]
    } else {
        vec![1, components]
    };
    let values = vec![0.0; components];
    AnalysisFieldDescriptor::from_field(&AnalysisField::host_f64(id, layout, shape, values))
}

fn picked(field: &AnalysisFieldDescriptor, component: AnalysisResultsComponent) -> ShownQuantity {
    ShownQuantity::of(&ShownComponent::of(field, false, Some(component)).unwrap())
}

/// The study's terms with one limit, on an output that reads the run field `source`.
fn limited(source: &str) -> FieldLegendTerms {
    let mut limit = super::legend::tests::yaw_arm_stress();
    limit.definition.output_id = "peak".into();
    limit.evidence.as_mut().unwrap().source_field_id = Some(source.into());
    let mut terms: FieldLegendTerms = serde_json::from_value(serde_json::json!({
        "display": {
            "output_id": "von_mises", "unit": "MPa", "unit_source": "display",
            "range": { "minimum": 0.0, "maximum": 12e6 }, "precision": 3
        },
        "component": "von_mises"
    }))
    .unwrap();
    terms.assessments = vec![limit];
    terms
}

/// Whether the fixed range and the limit hold for `shown`.
fn kept(
    terms: &FieldLegendTerms,
    source: &AnalysisFieldDescriptor,
    shown: ShownQuantity,
) -> (bool, bool) {
    let terms = terms.applying_to(shown, &|id| (id == source.field_id).then(|| source.clone()));
    assert_eq!(terms.display.as_ref().unwrap().unit.as_deref(), Some("MPa"));
    (terms.fixed_range().is_some(), !terms.assessments.is_empty())
}

#[test]
fn a_limit_and_a_fixed_range_hold_for_their_quantity_alone() {
    use FieldLocation::{Element, Node};
    let scalar = AnalysisFieldLayout::scalar;
    let element = field("structural.von_mises", scalar(VonMisesStress, Element));
    let nodal = field("structural.nodal_von_mises", scalar(VonMisesStress, Node));
    let stress = field(
        "structural.stress",
        AnalysisFieldLayout::symmetric_tensor3(Stress, Element),
    );
    let pressure = field("contact.pressure", scalar(ContactPressure, Node));
    let terms = limited("structural.von_mises");
    assert_eq!(terms.component, Some(Named(Part::VonMises)));
    let unpicked = |field| ShownQuantity::unpicked(field).unwrap();
    // The same quantity at the nodes, and worked out from the six-component stress.
    for shown in [&element, &nodal, &stress] {
        assert_eq!(
            kept(&terms, &element, unpicked(shown)),
            (true, true),
            "{}",
            shown.field_id
        );
    }
    for component in [Named(Part::MaximumPrincipal), Named(Part::Trace), Index(0)] {
        let shown = picked(&stress, component);
        assert_eq!(
            kept(&terms, &element, shown),
            (false, false),
            "{component:?}"
        );
    }
    // The same unit is not the same quantity, and a peak of combined modes is not a static one.
    assert_eq!(kept(&terms, &element, unpicked(&pressure)), (true, false));
    let mut peak = element.clone();
    peak.layout.statistic = Some(FieldStatistic::ComponentMagnitudeEnvelope);
    assert_eq!(kept(&terms, &element, unpicked(&peak)), (true, false));
    // An assessment whose field isn't known states no limit.
    let unknown = limited("structural.other");
    assert_eq!(kept(&unknown, &element, unpicked(&element)), (true, false));
}

/// A mode that moves along y alone, with rounding noise along x and nothing along z.
fn one_direction_mode(component: Part) -> FieldData {
    let node = |y: f64| [1e-13 * y, -y, 0.0];
    FieldData::inline(
        AnalysisFieldLocation::Node,
        3,
        [node(0.0), node(2.0), node(8.0)].concat(),
        "modal.mode_shape.1",
        "1",
    )
    .mode_shape()
    .showing(ShownComponent::component(Displacement, 3, Some(Named(component)), None).unwrap())
}

#[test]
fn a_mode_component_reads_against_the_peak_of_the_whole_shape() {
    let mut topology = strip(1);
    topology.meshes[0].vertex_volume_node_indices = vec![Some(0), Some(1), Some(2)];
    let whole = one_direction_mode(Part::Magnitude);
    let draw = |part, run: &str| {
        let field = one_direction_mode(part);
        let scale = component_range::mode_scale(run, &field, &whole, None).unwrap();
        let stats = SceneStats {
            element_count: 1,
            scale: legend::ScalarScale::of_extremes(Some(scale.range)),
            ..Default::default()
        };
        let (mut scene, _) = scene_from_topology_with_stats(
            run,
            &topology,
            Some(&field),
            None,
            "undeformed",
            1.0,
            false,
            Some(stats),
        )
        .unwrap();
        let mut legend = scene.overlay.take().unwrap().scalar_legend.unwrap();
        legend::present_relative_amplitude(&mut legend, "Mode 1".into(), Some(scale.peak)).unwrap();
        let colors = [0, 1, 2].map(|corner| scene.chunks[0].vertices[corner].color);
        ((legend.minimum, legend.maximum), colors)
    };
    let gray = diverging_color(0.0, -1.0, 1.0);
    // Along y the shape reaches -1 at its peak.
    let (range, colors) = draw(Part::Y, "mode-y");
    assert_eq!(range, (-1.0, 1.0));
    let [r, g, b] = diverging_color(-1.0, -1.0, 1.0);
    assert_eq!(colors[2], [r, g, b, 1.0]);
    // Rounding noise along x and exact zeros along z are drawn as zero, on the same scale.
    for part in [Part::X, Part::Z] {
        let (range, colors) = draw(part, "mode-still");
        assert_eq!(range, (-1.0, 1.0), "{part:?}");
        for color in colors {
            for channel in 0..3 {
                assert!(
                    (color[channel] - gray[channel]).abs() < 1e-3,
                    "{part:?} {color:?}"
                );
            }
        }
    }
}
