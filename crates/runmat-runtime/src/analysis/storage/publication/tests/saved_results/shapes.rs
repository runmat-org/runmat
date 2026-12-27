//! The shape a saved result is drawn in: a real displacement moves the body, a complex one does
//! not.
use super::*;
use crate::analysis::field_scene::{
    build_scene, build_scene_view,
    legend::{FieldLegendTerms, ScalarScale},
    SceneShape,
};
use runmat_analysis_core::ComplexRepresentation;
use runmat_plot::GeometryScene;

const DISPLACEMENT: &str = "structural.displacement";

fn positions(scene: &GeometryScene) -> Vec<[f32; 3]> {
    let vertices = scene.chunks.iter().flat_map(|chunk| &chunk.vertices);
    vertices.map(|vertex| vertex.position).collect()
}

fn app_view(run: &str, field: Option<&str>, mode: &str) -> Result<(GeometryScene, f64), String> {
    app_view_of(run, field, mode, &Default::default())
}

fn app_view_of(
    run: &str,
    field: Option<&str>,
    mode: &str,
    terms: &FieldLegendTerms,
) -> Result<(GeometryScene, f64), String> {
    build_scene_view(run, field, mode, 1.0, false, None, terms)
        .map(|(scene, scale, _)| (scene, scale))
        .map_err(|error| error.to_string())
}

/// As the snapshot draws it: colours and shape are chosen apart.
fn whole_scene(run: &str, field: &str, moved_by: &str, mode: &str) -> (GeometryScene, f64) {
    let (scene, scale, _) = build_scene(
        run,
        None,
        Some(&AnalysisFieldSelection::new(field, None)),
        Some(&AnalysisFieldSelection::new(moved_by, None)),
        ScalarScale::default(),
        SceneShape {
            mode,
            exaggeration: 1.0,
            deformation: None,
            show_undeformed_outline: false,
        },
        &Default::default(),
        crate::analysis::SurfaceDetail::Full,
    )
    .unwrap();
    (scene, scale)
}

/// Runs `check` on the one run of the named 0.7.8 study whose displacement is complex or real.
fn with_displacement(study: &str, complex: bool, check: impl Fn(&str)) {
    let _guard = tests::analysis_test_guard();
    let mut seen = 0;
    for saved in studies() {
        if saved.name != study || saved.release != "0.7.8" {
            continue;
        }
        with_copy(&saved, |_, _| {
            for (run, _) in &saved.shown {
                let selection = AnalysisFieldSelection::new(DISPLACEMENT, None);
                let options = AnalysisFieldRequestOptions::default();
                let page = analysis_field_page_by_run_id_op(run, selection, options, context());
                let Ok(page) = page else {
                    continue;
                };
                let layout = &page.data.descriptor.layout;
                if (layout.representation == ComplexRepresentation::Complex) == complex
                    && layout.ordinal == runmat_analysis_core::FieldOrdinal::Single
                {
                    check(run);
                    seen += 1;
                }
            }
        });
    }
    assert!(seen > 0 || std::env::var_os("RUNMAT_SAVED_RESULTS").is_some());
}

/// The amplitudes of a complex displacement are never negative, so they would move every point
/// towards +x, +y, +z.
#[test]
fn the_app_view_of_a_study_at_one_frequency_keeps_the_shape() {
    with_displacement("one-frequency", true, |run| {
        let still = positions(&app_view(run, None, "undeformed").unwrap().0);
        for mode in ["true", "exaggerated"] {
            let (scene, scale) = app_view(run, None, mode).unwrap();
            assert_eq!(scale, 0.0, "{mode}");
            assert!(positions(&scene) == still, "{mode}");
        }
    });
}

#[test]
fn a_whole_scene_of_a_study_at_one_frequency_keeps_the_shape() {
    with_displacement("one-frequency", true, |run| {
        let still = positions(&whole_scene(run, DISPLACEMENT, DISPLACEMENT, "undeformed").0);
        for mode in ["true", "exaggerated"] {
            let (scene, scale) = whole_scene(run, DISPLACEMENT, DISPLACEMENT, mode);
            assert_eq!(scale, 0.0, "{mode}");
            assert!(positions(&scene) == still, "{mode}");
        }
    });
}

/// A complex stress is colored by the entry picked; the complex displacement still moves nothing.
#[test]
fn a_picked_stress_of_a_study_at_one_frequency_keeps_the_shape() {
    let terms: FieldLegendTerms =
        serde_json::from_value(serde_json::json!({ "component": 0 })).unwrap();
    with_displacement("one-frequency", true, |run| {
        let view = |mode| app_view_of(run, Some("structural.stress"), mode, &terms).unwrap();
        let (still, _) = view("undeformed");
        let legend = still.overlay.as_ref().unwrap().scalar_legend.as_ref();
        let label = &legend.unwrap().label;
        assert!(label.starts_with("Stress XX"), "{label}");
        for mode in ["true", "exaggerated"] {
            let (scene, scale) = view(mode);
            assert_eq!(scale, 0.0, "{mode}");
            assert!(positions(&scene) == positions(&still), "{mode}");
        }
    });
}

#[test]
fn a_static_displacement_moves_the_shape_in_both_views() {
    with_displacement("heat-preload-modes", false, |run| {
        let index = load_render_tile_index(run).unwrap().unwrap();
        let summaries = index.field_summaries.iter();
        let mut largest = summaries.filter(|summary| summary.field_id == DISPLACEMENT);
        let largest = largest.next().unwrap().maximum;
        let still = positions(&app_view(run, None, "undeformed").unwrap().0);
        let extent = |axis: usize| {
            let along = still.iter().map(|position| f64::from(position[axis]));
            along.clone().fold(f64::MIN, f64::max) - along.fold(f64::MAX, f64::min)
        };
        let diagonal = (0..3).map(|axis| extent(axis).powi(2)).sum::<f64>().sqrt();
        let furthest = |scene: &GeometryScene, still: &[[f32; 3]]| {
            let moved = positions(scene);
            assert_eq!(moved.len(), still.len());
            let steps = moved.iter().zip(still).map(|(moved, still)| {
                let step = |axis: usize| f64::from(moved[axis] - still[axis]).powi(2);
                (0..3).map(step).sum::<f64>().sqrt()
            });
            steps.fold(0.0, f64::max)
        };
        let colour = "structural.von_mises";
        // The two views draw the triangles in different orders.
        let whole = positions(&whole_scene(run, colour, DISPLACEMENT, "undeformed").0);
        for ((scene, scale), still) in [
            (app_view(run, None, "exaggerated").unwrap(), &still),
            (app_view(run, Some(colour), "exaggerated").unwrap(), &still),
            (
                app_view(run, Some(DISPLACEMENT), "exaggerated").unwrap(),
                &still,
            ),
            (
                whole_scene(run, colour, DISPLACEMENT, "exaggerated"),
                &whole,
            ),
            (
                whole_scene(run, DISPLACEMENT, DISPLACEMENT, "exaggerated"),
                &whole,
            ),
        ] {
            assert!((scale * largest / (0.12 * diagonal) - 1.0).abs() < 1e-5);
            let part = furthest(&scene, still) / (0.12 * diagonal);
            assert!((part - 1.0).abs() < 1e-3, "{part}");
        }
    });
}
