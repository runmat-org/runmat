use super::*;
use crate::analysis::operations::point_test_support::point_fixture;
use runmat_analysis_core::{AnalysisField, AnalysisFieldLayout, FieldLocation};
use AnalysisResultsComponent::{Index, Named};

const PARTS: [Part; 5] = [
    Part::VonMises,
    Part::MaximumPrincipal,
    Part::MinimumPrincipal,
    Part::Hydrostatic,
    Part::Trace,
];

fn stress(component: Option<AnalysisResultsComponent>) -> ShownComponent {
    ShownComponent::component(Quantity::Stress, 6, component, None).unwrap()
}

/// Von Mises, the two principals, hydrostatic and trace of a stress in published order
/// (xx, yy, zz, yz, xz, xy).
fn parts(set: [f64; 6]) -> [f64; 5] {
    PARTS.map(|part| stress(Some(Named(part))).value(&set))
}

fn assert_parts(set: [f64; 6], expected: [f64; 5]) {
    for ((part, got), want) in PARTS.iter().zip(parts(set)).zip(expected) {
        assert!(
            (got - want).abs() < 1e-6,
            "{part:?} of {set:?}: {got}, not {want}"
        );
    }
}

/// Hand values of the states a stress result is checked against. The norm of the six stored
/// numbers, which the view colored by before, is 100 for the shear and 173.2 for the pressure.
#[test]
fn stress_components_match_hand_values() {
    let root_three = 3.0_f64.sqrt();
    // Pure shear of 100 MPa in xy.
    assert_parts(
        [0.0, 0.0, 0.0, 0.0, 0.0, 100.0],
        [100.0 * root_three, 100.0, -100.0, 0.0, 0.0],
    );
    // 100 MPa of tension along x, then of compression.
    assert_parts(
        [100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [100.0, 100.0, 0.0, 100.0 / 3.0, 100.0],
    );
    assert_parts(
        [-100.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [100.0, 0.0, -100.0, -100.0 / 3.0, -100.0],
    );
    // An equal pressure of 100 MPa on every side.
    assert_parts(
        [-100.0, -100.0, -100.0, 0.0, 0.0, 0.0],
        [0.0, -100.0, -100.0, -100.0, -300.0],
    );
    // Tension of 100 with a shear of 50 in xz: 50 +- sqrt(50^2 + 50^2).
    assert_parts(
        [100.0, 0.0, 0.0, 0.0, 50.0, 0.0],
        [
            (100.0_f64.powi(2) + 3.0 * 50.0_f64.powi(2)).sqrt(),
            120.710_678_118_654_75,
            -20.710_678_118_654_75,
            100.0 / 3.0,
            100.0,
        ],
    );
}

#[test]
fn a_stress_without_a_pick_shows_its_von_mises_value() {
    let shown = stress(None);
    assert_eq!(shown.title(), "Von Mises stress");
    assert_eq!(shown.quantity(), Some((Quantity::VonMisesStress, None)));
    assert!((shown.value(&[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]) - 3.0_f64.sqrt()).abs() < 1e-12);
    // The stored plot range is of the norm.
    assert!(!shown.is_stored_range());
}

#[test]
fn each_component_is_named_and_says_whether_it_has_a_sign() {
    let named = |part| stress(Some(Named(part)));
    let cases = [
        (named(Part::VonMises), "Von Mises stress", false),
        (
            named(Part::MaximumPrincipal),
            "Maximum principal stress",
            true,
        ),
        (
            named(Part::MinimumPrincipal),
            "Minimum principal stress",
            true,
        ),
        (named(Part::Hydrostatic), "Hydrostatic stress", true),
        (named(Part::Trace), "Stress trace", true),
        (stress(Some(Index(3))), "Stress YZ", true),
        (stress(Some(Index(4))), "Stress XZ", true),
        (stress(Some(Index(5))), "Stress XY", true),
    ];
    for (shown, title, signed) in cases {
        assert_eq!(shown.title(), title);
        assert_eq!(shown.signed(), signed, "{title}");
    }
    let of = |quantity, count, component, statistic| {
        ShownComponent::component(quantity, count, component, statistic).unwrap()
    };
    let shear = of(Quantity::Strain, 6, Some(Index(5)), None);
    assert_eq!(shear.title(), "Strain XY (engineering)");
    let magnitude = of(Quantity::Displacement, 3, None, None);
    assert_eq!(magnitude.title(), "Displacement magnitude");
    assert!(!magnitude.signed() && magnitude.is_stored_range());
    let axis = of(Quantity::Displacement, 3, Some(Named(Part::Y)), None);
    assert_eq!(axis.title(), "Displacement Y");
    assert_eq!(axis.value(&[1.0, -2.0, 3.0]), -2.0);
    assert!(axis.signed() && !axis.is_stored_range());
    let temperature = of(Quantity::Temperature, 1, None, None);
    assert_eq!(temperature.title(), "Temperature");
    assert!(!temperature.signed() && temperature.is_stored_range());
    // A statistic of one entry has no sign to show.
    let rms = of(
        Quantity::Stress,
        6,
        Some(Index(0)),
        Some(FieldStatistic::RootMeanSquare),
    );
    assert_eq!(rms.title(), "RMS stress XX");
    assert!(!rms.signed() && !rms.is_field_default());
    let peak = of(
        Quantity::VonMisesStress,
        1,
        None,
        Some(FieldStatistic::ComponentMagnitudeEnvelope),
    );
    assert_eq!(peak.title(), "Peak von Mises stress");
}

/// Three different shears each come back under their own name, in published order.
#[test]
fn each_shear_is_read_under_its_own_name() {
    let set = [1.0, 2.0, 3.0, 40.0, 50.0, 60.0];
    let read = |index| {
        let shown = stress(Some(Index(index)));
        (shown.title(), shown.value(&set))
    };
    assert_eq!(read(3), ("Stress YZ".into(), 40.0));
    assert_eq!(read(4), ("Stress XZ".into(), 50.0));
    assert_eq!(read(5), ("Stress XY".into(), 60.0));
}

/// Strain is stored with engineering shear. A shear of 0.002 has principals of +-0.001 and an
/// equivalent strain of 2/3 sqrt(3/2 * 2 * 0.001^2) = 0.002 / sqrt(3).
#[test]
fn strain_components_use_half_the_engineering_shear() {
    let read = |part, set: [f64; 6]| {
        ShownComponent::component(Quantity::Strain, 6, Some(Named(part)), None)
            .unwrap()
            .value(&set)
    };
    let shear = [0.0, 0.0, 0.0, 0.0, 0.0, 0.002];
    assert!((read(Part::MaximumPrincipal, shear) - 0.001).abs() < 1e-12);
    assert!((read(Part::MinimumPrincipal, shear) + 0.001).abs() < 1e-12);
    assert!((read(Part::VonMises, shear) - 0.002 / 3.0_f64.sqrt()).abs() < 1e-12);
    let swelling = [0.001, 0.001, 0.001, 0.0, 0.0, 0.0];
    assert!(read(Part::VonMises, swelling).abs() < 1e-12);
}

/// What the point reads refuse, the view refuses with the same words.
#[test]
fn a_component_the_point_reads_refuse_is_refused_with_their_message() {
    let refusal =
        ShownComponent::component(Quantity::Stress, 6, Some(Named(Part::Magnitude)), None);
    let message = refusal.err().unwrap();
    assert!(
        message.contains("\"magnitude\" does not apply"),
        "{message}"
    );
}

/// The legend's ends are the Min and Max beside the picture, for every component a vector, a
/// stress and a strain offer: also where an element holds several stored sets.
#[test]
fn legend_ends_are_the_minimum_and_maximum_read_beside_the_picture() {
    use crate::analysis::operations::point_test_support::point_fixture;
    use runmat_analysis_core::{AnalysisField, AnalysisFieldLayout, FieldLocation};

    let mut fixture = point_fixture(runmat_meshing_core::ElementOrder::Tet10);
    let nodes = fixture.nodes.len();
    let sets = |count: usize, width: usize, unit: f64| -> Vec<f64> {
        (0..count * width)
            .map(|index| unit * ((index * 37 % 19) as f64 - 9.0))
            .collect()
    };
    let tensor = AnalysisFieldLayout::symmetric_tensor3;
    let fields = [
        ("ends.displacement", 3, nodes, 1e-3, {
            AnalysisFieldLayout::vector3(Quantity::Displacement, FieldLocation::Node)
        }),
        (
            "ends.nodal_stress",
            6,
            nodes,
            1e6,
            tensor(Quantity::Stress, FieldLocation::Node),
        ),
        ("ends.element_stress", 6, 4, 1e6, {
            tensor(Quantity::Stress, FieldLocation::Element)
        }),
        ("ends.element_strain", 6, 4, 1e-4, {
            tensor(Quantity::Strain, FieldLocation::Element)
        }),
    ];
    for (id, width, count, unit, layout) in fields.clone() {
        fixture.run.run.fields.push(AnalysisField::host_f64(
            id,
            layout,
            vec![count, width],
            sets(count, width, unit),
        ));
    }
    fixture.save();
    let entries = (0..6).map(Index);
    let tensor_components: Vec<_> = PARTS.into_iter().map(Named).chain(entries).collect();
    let axes = vec![
        Named(Part::Magnitude),
        Named(Part::X),
        Named(Part::Y),
        Named(Part::Z),
    ];
    for (id, width, ..) in fields {
        let components = if width == 3 {
            &axes
        } else {
            &tensor_components
        };
        for &component in components {
            let read = analysis_results_extrema_by_run_id_op(
                AnalysisResultsExtremaRequest {
                    run_id: fixture.run.run_id.clone(),
                    field_id: id.into(),
                    solver_mesh_artifact_path: Some(fixture.mesh_path.clone()),
                    component: Some(component),
                    mode: None,
                    region: None,
                },
                OperationContext::new(None, None),
            )
            .unwrap()
            .data;
            assert_eq!(
                crate::analysis::field_scene::component_legend_range(
                    &fixture.run.run_id,
                    id,
                    component,
                ),
                Ok((read.min.value, read.max.value)),
                "{id} {component:?}"
            );
        }
    }
}

/// A view refuses exactly the combinations of a statistic the point reads refuse, picked or by
/// default, with their words, and shows every other component.
#[test]
fn a_view_of_a_statistic_refuses_what_the_point_reads_refuse() {
    use FieldStatistic::{ComponentMagnitudeEnvelope, RootMeanSquare, Variance};
    let picks = |components: usize| {
        let parts = [Part::Magnitude, Part::X, Part::Y, Part::Z]
            .into_iter()
            .chain(PARTS);
        let entries = (0..components).map(Index);
        [None]
            .into_iter()
            .chain(parts.map(Named).chain(entries).map(Some))
    };
    let mut refused = Vec::new();
    for statistic in [ComponentMagnitudeEnvelope, RootMeanSquare, Variance] {
        for (quantity, components) in [
            (Quantity::Stress, 6),
            (Quantity::Strain, 6),
            (Quantity::Displacement, 3),
        ] {
            let layout = if components == 6 {
                AnalysisFieldLayout::symmetric_tensor3(quantity, FieldLocation::Element)
            } else {
                AnalysisFieldLayout::vector3(quantity, FieldLocation::Node)
            };
            let mut described = AnalysisFieldDescriptor::from_field(&AnalysisField::host_f64(
                "test",
                layout,
                vec![1, components],
                vec![0.0; components],
            ));
            described.layout.statistic = Some(statistic);
            for pick in picks(components) {
                let view = ShownComponent::of(&described, false, pick).err();
                let read = ShownComponent::component(quantity, components, pick, Some(statistic));
                assert_eq!(view, read.err(), "{statistic:?} {quantity:?} {pick:?}");
                if view.is_some_and(|message| message.starts_with("RunMat can't work out")) {
                    refused.push((statistic, components, pick));
                }
            }
        }
    }
    // Each tensor by default and by its five invariants; a variance vector's magnitude, both ways.
    assert_eq!(refused.len(), 3 * 2 * 6 + 2);
    assert!(refused.contains(&(Variance, 3, None)));
    assert!(!refused.contains(&(RootMeanSquare, 3, None)));
}

/// A stored harmonic stress and the stored statistics of a random response have no one number of
/// their own. A view that names no component (a study or a saved view from an older version) draws
/// the body without colors and says which to pick; with one picked it draws the field.
#[test]
fn a_saved_view_without_a_component_is_drawn_and_says_which_to_pick() {
    use crate::analysis::field_scene::{build_scene_view, legend::FieldLegendTerms};
    use runmat_analysis_core::ComplexRepresentation::Complex;
    let mut fixture = point_fixture(runmat_meshing_core::ElementOrder::Tet4);
    let topology = crate::analysis::render_topology_from_solver_mesh_at(
        Some(&fixture.mesh),
        crate::analysis::SurfaceDetail::Full,
    );
    fixture.run.render_topology = topology.map(|(topology, _)| topology);
    let stress = AnalysisFieldLayout::symmetric_tensor3(Quantity::Stress, FieldLocation::Element);
    let vector = AnalysisFieldLayout::vector3(Quantity::Displacement, FieldLocation::Node);
    let nodes = fixture.nodes.len();
    let ramp = |count: usize| {
        (0..count)
            .map(|index| index as f64 + 1.0)
            .collect::<Vec<_>>()
    };
    let statistic = |layout: &AnalysisFieldLayout, of| layout.clone().statistic(of);
    fixture.run.run.fields.extend([
        AnalysisField::host_f64(
            "harmonic.stress",
            stress.clone().representation(Complex),
            vec![1, 6, 2],
            ramp(12),
        ),
        AnalysisField::host_f64(
            "random.rms_stress",
            statistic(&stress, FieldStatistic::RootMeanSquare),
            vec![1, 6],
            ramp(6),
        ),
        AnalysisField::host_f64(
            "shock.peak_stress",
            statistic(&stress, FieldStatistic::ComponentMagnitudeEnvelope),
            vec![1, 6],
            ramp(6),
        ),
        AnalysisField::host_f64(
            "random.variance",
            statistic(&vector, FieldStatistic::Variance),
            vec![nodes, 3],
            ramp(3 * nodes),
        ),
    ]);
    fixture.save();
    let view = |field: &str, component| {
        let terms = FieldLegendTerms {
            component,
            ..Default::default()
        };
        let run = &fixture.run.run_id;
        let (scene, ..) =
            build_scene_view(run, Some(field), "undeformed", 1.0, false, None, &terms).unwrap();
        assert!(scene.triangle_count() > 0);
        scene.overlay.unwrap()
    };
    let six = "Choose one of the six components: XX, YY, ZZ, YZ, XZ, XY.";
    // The harmonic field here has the description of a stored one. Its complex values are read from
    // the run's frequencies, which this run doesn't have, so its entry isn't drawn.
    for (field, choose, title) in [
        ("harmonic.stress", six, None),
        ("random.rms_stress", six, Some("RMS stress YY")),
        ("shock.peak_stress", six, Some("Peak stress YY")),
        (
            "random.variance",
            "Choose one of the three components: X, Y, Z.",
            Some("Displacement Y variance"),
        ),
    ] {
        let plain = view(field, None);
        assert!(plain.scalar_legend.is_none(), "{field}");
        assert_eq!(plain.warnings.len(), 1, "{field}: {:?}", plain.warnings);
        assert!(plain.warnings[0].ends_with(choose), "{}", plain.warnings[0]);
        let Some(title) = title else { continue };
        let picked = view(field, Some(Index(1)));
        assert!(picked.warnings.is_empty(), "{:?}", picked.warnings);
        assert_eq!(picked.scalar_legend.unwrap().label, title);
    }
    // A field with a number of its own needs no pick.
    assert!(view("probe.stress", None).scalar_legend.is_some());
}

/// A complex vector and each of its axes are drawn as amplitudes, and are called that.
#[test]
fn a_complex_vector_and_its_axes_are_named_as_amplitudes() {
    let layout = AnalysisFieldLayout::vector3(Quantity::Displacement, FieldLocation::Node)
        .representation(runmat_analysis_core::ComplexRepresentation::Complex);
    let field = AnalysisField::host_f64("u", layout, vec![1, 3, 2], vec![0.0; 6]);
    let field = AnalysisFieldDescriptor::from_field(&field);
    let title = |part| {
        ShownComponent::of(&field, true, Some(Named(part)))
            .unwrap()
            .title()
    };
    assert_eq!(title(Part::X), "Displacement X amplitude");
    assert_eq!(title(Part::Magnitude), "Displacement amplitude");
}
