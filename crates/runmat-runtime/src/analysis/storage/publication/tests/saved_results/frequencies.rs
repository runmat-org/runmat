//! The frequency a view, the extremes and the probe show of a saved frequency study.
use super::*;
use crate::analysis::field_range::tests::{forget_ranges, reads_during};
use crate::analysis::field_scene::{build_scene_view, legend::frequency_label};
use crate::analysis::{
    analysis_results_probe_by_run_id_op, AnalysisResultsComponent, AnalysisResultsProbeData,
    AnalysisResultsProbeElementPoint, AnalysisResultsProbeLocation, AnalysisResultsProbeNode,
    AnalysisResultsProbeQuantity, AnalysisResultsProbeRequest, AnalysisResultsProbeTarget,
};
use runmat_analysis_core::ObservationComponent;
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_plot::GeometryScene;

const DISPLACEMENT: &str = "structural.displacement";
/// The largest displacement at 900 Hz in the stored numbers.
const DISPLACEMENT_PEAK: f64 = 5.590_663_49e-10;
const PRESSURE: &str = "acoustic.pressure";
const VELOCITY: &str = "acoustic.particle_velocity";
const INTENSITY: &str = "acoustic.intensity";
const REACTION: &str = "structural.reaction_force";
/// The fields a view colours by a number that no component names.
const TENSORS: [&str; 3] = [
    "structural.stress",
    "structural.strain",
    "structural.nodal_stress",
];

/// Runs `check` on the last run of the named 0.7.8 study, with the path of its solver mesh.
fn with_run(name: &str, check: impl Fn(&str, String)) {
    let _guard = tests::analysis_test_guard();
    let mut seen = 0;
    for saved in studies() {
        if saved.name != name || saved.release != "0.7.8" {
            continue;
        }
        with_copy(&saved, |root, _| {
            let mesh = entries(&root.join("meshes"))
                .into_iter()
                .find(|path| path.to_str().unwrap().ends_with(".solver-mesh.cbor"));
            let mesh = mesh.unwrap().to_str().unwrap().to_owned();
            forget_ranges();
            check(&saved.shown.last().unwrap().0, mesh);
            seen += 1;
        });
    }
    assert!(seen > 0 || std::env::var_os("RUNMAT_SAVED_RESULTS").is_some());
}

fn try_view(run: &str, field: &str, mode: &str) -> Result<(GeometryScene, f64, bool), String> {
    let terms = Default::default();
    build_scene_view(run, Some(field), mode, 1.0, false, None, &terms)
        .map_err(|error| error.to_string())
}

fn view(run: &str, field: &str, mode: &str) -> GeometryScene {
    let (scene, scale, _) = try_view(run, field, mode).unwrap();
    assert_eq!(scale, 0.0, "{field} {mode}");
    scene
}

fn at(field: &str, hertz: f64) -> AnalysisFieldSelection {
    AnalysisFieldSelection::new(field, Some(RecoveredFieldSample::FrequencyHertz(hertz)))
}

/// What a legend calls the quantity of `field`.
fn name(field: &str) -> &'static str {
    match field {
        DISPLACEMENT => "Displacement",
        PRESSURE => "Acoustic pressure",
        VELOCITY => "Acoustic particle velocity",
        REACTION => "Reaction force",
        other => panic!("{other}"),
    }
}

/// The size of each stored value set of `field` at one frequency, worked out from the raw numbers.
fn sizes(run: &str, field: &str, hertz: f64) -> Vec<f64> {
    let every = AnalysisFieldRequestOptions {
        offset: Some(0),
        limit: Some(usize::MAX),
    };
    let lookup = load_field_values(run, &at(field, hertz), every).unwrap();
    let AnalysisFieldPageLookup::Page(page) = lookup else {
        panic!("{field} at {hertz} Hz");
    };
    // The squares of a value set's real and imaginary parts add up to the square of its size.
    let (numbers, width) = match page.values {
        AnalysisFieldPageValues::Real(numbers) => (numbers, 1),
        AnalysisFieldPageValues::ComplexInterleaved(numbers) => (numbers, 2),
    };
    let components = page.descriptor.component_count.unwrap_or(1);
    if width == 1 && components == 1 {
        return numbers;
    }
    let sets = numbers.chunks_exact(width * components);
    sets.map(|set| set.iter().map(|value| value * value).sum::<f64>().sqrt())
        .collect()
}

fn largest(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::MIN, f64::max)
}

fn smallest(values: &[f64]) -> f64 {
    values.iter().copied().fold(f64::MAX, f64::min)
}

fn close(left: f64, right: f64) {
    assert!(
        left == right || (left / right - 1.0).abs() < 1e-12,
        "{left} {right}"
    );
}

/// The picture, its legend, the extremes and the probe of `field` at the one of `frequencies`
/// where the field is largest, `hertz`. `amplitude` says whether the title calls it one.
fn every_reader_shows(
    run: &str,
    mesh: &str,
    field: &str,
    amplitude: bool,
    hertz: f64,
    frequencies: &[f64],
) {
    let shown = sizes(run, field, hertz);
    let (top, bottom) = (largest(&shown), smallest(&shown));
    for &other in frequencies.iter().filter(|&&other| other != hertz) {
        assert!(largest(&sizes(run, field, other)) < top, "{field}");
    }
    let mut legend_top = 0.0;
    for mode in ["undeformed", "true", "exaggerated"] {
        let legend = view(run, field, mode).overlay.unwrap().scalar_legend;
        let legend = legend.unwrap();
        if amplitude {
            let title = format!("{} amplitude · {}", name(field), frequency_label(hertz));
            assert_eq!(legend.label, title);
        } else {
            let frequency = format!(" · {}", frequency_label(hertz));
            assert!(legend.label.ends_with(&frequency), "{}", legend.label);
            assert!(!legend.label.contains("amplitude"), "{}", legend.label);
        }
        close(legend.minimum, bottom);
        close(legend.maximum, top);
        legend_top = legend.maximum;
    }

    // The app names the magnitude of a vector; a request without a component means the same.
    let vector = field != PRESSURE;
    let magnitude = AnalysisResultsComponent::Named(ObservationComponent::Magnitude);
    for component in [None, vector.then_some(magnitude)] {
        let request = AnalysisResultsExtremaRequest {
            run_id: run.into(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(mesh.into()),
            component,
            mode: None,
            region: None,
        };
        let extremes = analysis_results_extrema_by_run_id_op(request, context())
            .unwrap()
            .data;
        close(extremes.max.value, top);
        close(extremes.min.value, bottom);

        // The value read at the place of the maximum is the top of the legend.
        let place = match (extremes.max.node, extremes.max.element) {
            (Some(node), _) => {
                AnalysisResultsProbeLocation::Node(AnalysisResultsProbeNode { node })
            }
            (_, Some(element)) => {
                AnalysisResultsProbeLocation::ElementPoint(AnalysisResultsProbeElementPoint {
                    element,
                    point_m: extremes.max.position_m,
                })
            }
            _ => panic!("the maximum has a place"),
        };
        let request = AnalysisResultsProbeRequest {
            run_id: run.into(),
            field_id: field.into(),
            solver_mesh_artifact_path: Some(mesh.into()),
            component,
            mode: None,
            at: AnalysisResultsProbeTarget::One(place),
        };
        let probed = analysis_results_probe_by_run_id_op(request, context()).unwrap();
        let AnalysisResultsProbeData::One(probed) = probed.data else {
            panic!("one location has one value");
        };
        let AnalysisResultsProbeQuantity::Scalar(value) = probed.value else {
            panic!("a magnitude is one value");
        };
        close(value, legend_top);
    }

    // The raw values still ask for a frequency when there are several.
    let raw = analysis_field_page_by_run_id_op(
        run,
        AnalysisFieldSelection::new(field, None),
        AnalysisFieldRequestOptions::default(),
        context(),
    );
    assert_eq!(raw.is_err(), frequencies.len() > 1);
}

/// This study is shown at the first of its two frequencies, the acoustic sweep at the last of
/// three.
#[test]
fn a_displacement_is_shown_at_the_frequency_where_it_is_largest() {
    with_run("sweep", |run, mesh| {
        let frequencies = [900.0, 1550.0];
        every_reader_shows(run, &mesh, DISPLACEMENT, true, 900.0, &frequencies);
        let peak = largest(&sizes(run, DISPLACEMENT, 900.0));
        assert!((peak / DISPLACEMENT_PEAK - 1.0).abs() < 1e-8, "{peak}");
        every_reader_shows(run, &mesh, REACTION, true, 900.0, &frequencies);
    });
}

/// The largest pressure at each frequency, from the stored numbers, is 1.2097, 2.2743 and
/// 7.2233 Pa.
#[test]
fn an_acoustic_sweep_is_shown_at_the_frequency_of_its_largest_pressure() {
    with_run("acoustic-sweep", |run, mesh| {
        let frequencies = [100.0, 200.0, 400.0];
        for (hertz, peak) in frequencies
            .into_iter()
            .zip([1.20969181, 2.27427134, 7.22331438])
        {
            let stored = largest(&sizes(run, PRESSURE, hertz));
            assert!((stored / peak - 1.0).abs() < 1e-8, "{stored} {peak}");
        }
        every_reader_shows(run, &mesh, PRESSURE, true, 400.0, &frequencies);
        every_reader_shows(run, &mesh, VELOCITY, true, 400.0, &frequencies);
        // Another field of the run has its own frequency: the intensity of this standing wave is
        // zero at each one, and the first counts.
        let legend = view(run, INTENSITY, "true").overlay.unwrap().scalar_legend;
        assert_eq!(
            legend.unwrap().label,
            "Acoustic intensity magnitude · 100.00 Hz"
        );
    });
}

#[test]
fn a_study_at_one_frequency_is_shown_in_colour() {
    with_run("one-frequency", |run, mesh| {
        every_reader_shows(run, &mesh, DISPLACEMENT, true, 80.0, &[80.0]);
    });
    with_run("acoustic", |run, mesh| {
        every_reader_shows(run, &mesh, PRESSURE, true, 50.0, &[50.0]);
        every_reader_shows(run, &mesh, VELOCITY, true, 50.0, &[50.0]);
        every_reader_shows(run, &mesh, INTENSITY, false, 50.0, &[50.0]);
    });
}

/// No component is picked: a tensor has no one number at one frequency, so the body is drawn
/// without colours and the view says what to pick. At several it is refused as before.
#[test]
fn a_complex_tensor_shows_no_number_until_a_component_is_picked() {
    with_run("sweep", |run, mesh| {
        for field in TENSORS {
            let several = format!(
                "FEA field '{field}' has values at 2 frequencies; only one can be shown at a time"
            );
            for mode in ["undeformed", "true", "exaggerated"] {
                let error = try_view(run, field, mode).err().unwrap();
                assert_eq!(error, format!("RM.FEA.RESULTS.SAMPLE_REQUIRED: {several}"));
            }
            let request = AnalysisResultsExtremaRequest {
                run_id: run.into(),
                field_id: field.into(),
                solver_mesh_artifact_path: Some(mesh.clone()),
                component: None,
                mode: None,
                region: None,
            };
            let error = analysis_results_extrema_by_run_id_op(request, context()).unwrap_err();
            assert_eq!(error.message, several);
            assert_eq!(error.error_code, "RM.FEA.RESULTS_EXTREMA.SAMPLE_REQUIRED");
            let request = AnalysisResultsProbeRequest {
                run_id: run.into(),
                field_id: field.into(),
                solver_mesh_artifact_path: Some(mesh.clone()),
                component: None,
                mode: None,
                at: AnalysisResultsProbeTarget::One(AnalysisResultsProbeLocation::Node(
                    AnalysisResultsProbeNode { node: 0 },
                )),
            };
            let error = analysis_results_probe_by_run_id_op(request, context()).unwrap_err();
            assert_eq!(error.message, several);
            assert_eq!(error.error_code, "RM.FEA.RESULTS_PROBE.SAMPLE_REQUIRED");
        }
    });
    with_run("one-frequency", |run, _| {
        for field in TENSORS {
            let overlay = view(run, field, "true").overlay.unwrap();
            assert!(overlay.scalar_legend.is_none(), "{field}");
            let [reason] = &overlay.warnings[..] else {
                panic!("{field}: {:?}", overlay.warnings);
            };
            assert!(
                reason.ends_with("Choose one of the six components: XX, YY, ZZ, YZ, XZ, XY."),
                "{reason}"
            );
        }
    });
}

#[test]
fn requests_that_arrive_together_read_the_field_once() {
    with_run("sweep", |run, mesh| {
        let reads = reads_during(|| {
            std::thread::scope(|scope| {
                for request in 0..9 {
                    let mesh = &mesh;
                    scope.spawn(move || match request % 3 {
                        0 => drop(view(run, DISPLACEMENT, "true")),
                        1 => {
                            let request = AnalysisResultsExtremaRequest {
                                run_id: run.into(),
                                field_id: DISPLACEMENT.into(),
                                solver_mesh_artifact_path: Some(mesh.clone()),
                                component: None,
                                mode: None,
                                region: None,
                            };
                            analysis_results_extrema_by_run_id_op(request, context()).unwrap();
                        }
                        _ => {
                            let node = AnalysisResultsProbeNode { node: 0 };
                            let node = AnalysisResultsProbeLocation::Node(node);
                            let request = AnalysisResultsProbeRequest {
                                run_id: run.into(),
                                field_id: DISPLACEMENT.into(),
                                solver_mesh_artifact_path: Some(mesh.clone()),
                                component: None,
                                mode: None,
                                at: AnalysisResultsProbeTarget::One(node),
                            };
                            analysis_results_probe_by_run_id_op(request, context()).unwrap();
                        }
                    });
                }
            });
        });
        let read = |hertz| {
            let sample = Some(RecoveredFieldSample::FrequencyHertz(hertz));
            (run.to_string(), DISPLACEMENT.to_string(), sample)
        };
        assert_eq!(reads, [read(900.0), read(1550.0)]);
        let later = reads_during(|| {
            view(run, DISPLACEMENT, "true");
        });
        assert!(later.is_empty());
    });
}

#[test]
fn an_unknown_field_of_a_frequency_study_is_reported_as_unknown() {
    for study in ["sweep", "one-frequency", "acoustic", "acoustic-sweep"] {
        with_run(study, |run, mesh| {
            let request = AnalysisResultsExtremaRequest {
                run_id: run.into(),
                field_id: "no.such.field".into(),
                solver_mesh_artifact_path: Some(mesh),
                component: None,
                mode: None,
                region: None,
            };
            let error = analysis_results_extrema_by_run_id_op(request, context()).unwrap_err();
            assert!(error.error_code.ends_with("FIELD_NOT_FOUND"), "{error:?}");
        });
    }
}

/// The file of the record of `run` below `root`.
fn record_file(root: &Path, run: &str) -> PathBuf {
    entries(&root.join("publications"))
        .into_iter()
        .map(|publication| publication.join("runs").join(format!("{run}.json")))
        .find(|path| path.exists())
        .unwrap()
}

/// Writes `text` over the file at `path`, which keeps its size and time.
fn overwrite_unnoticed(path: &Path, text: &str) {
    let before = fs::metadata(path).unwrap();
    fs::write(path, text).unwrap();
    let file = fs::File::options().write(true).open(path).unwrap();
    file.set_modified(before.modified().unwrap()).unwrap();
    let after = fs::metadata(path).unwrap();
    assert_eq!(after.len(), before.len());
    assert_eq!(after.modified().unwrap(), before.modified().unwrap());
}

/// The record `text` with one frequency changed in one place.
fn with_one_change(text: &str) -> String {
    let changed = text.replacen("\"coordinate\":900.0", "\"coordinate\":905.0", 1);
    assert_ne!(changed, text);
    changed
}

/// A record is checked when it is decoded and then kept. One that changes on the disk is refused
/// whether or not the unchanged one was read before, also when its size and time stay the same.
#[test]
fn a_changed_record_is_refused_also_beside_a_kept_one() {
    for read_before in [false, true] {
        with_run("sweep", |run, mesh| {
            let root = Path::new(&mesh).parent().unwrap().parent().unwrap();
            if read_before {
                view(run, DISPLACEMENT, "true");
            }
            let record = record_file(root, run);
            let unchanged = fs::read_to_string(&record).unwrap();
            overwrite_unnoticed(&record, &with_one_change(&unchanged));
            for _ in 0..2 {
                assert!(try_view(run, DISPLACEMENT, "true").is_err());
            }
            overwrite_unnoticed(&record, &unchanged);
            view(run, DISPLACEMENT, "true");
        });
    }
}

/// A result opened anew is compared with the digest its publication holds, in every kind of
/// study, and a difference is named instead of a picture.
#[test]
fn a_result_opened_anew_is_compared_with_its_publication() {
    let _guard = tests::analysis_test_guard();
    let mut kinds = [0, 0];
    for saved in studies() {
        if saved.release != "0.7.8" {
            continue;
        }
        with_copy(&saved, |root, _| {
            for (run, _) in &saved.shown {
                let open = || {
                    let store = FilesystemAnalysisArtifactStore::new(root.to_path_buf());
                    set_artifact_store_for_tests(Arc::new(store));
                };
                open();
                let undrawn =
                    |mode| build_scene_view(run, None, mode, 1.0, false, None, &Default::default());
                if undrawn("undeformed").is_err() {
                    continue;
                }
                let record = record_file(root, run);
                let text = fs::read_to_string(&record).unwrap();
                // The version that saved a result is part of its digest. 0.7.8 did not write it,
                // and a record is readable with it.
                let changed = text.replacen(
                    "\"op_version\"",
                    "\"runmat_version\":\"0.7.7\",\"op_version\"",
                    1,
                );
                assert_ne!(changed, text);
                fs::write(&record, changed).unwrap();
                open();
                let error = undrawn("undeformed").err().unwrap().to_string();
                assert!(
                    error.contains("run differs from its committed publication"),
                    "{}: {error}",
                    saved.name
                );
                let standard = decode_persisted_artifact(text.as_bytes(), run).unwrap();
                let standard = matches!(standard, PersistedAnalysisArtifact::Standard(_));
                kinds[usize::from(standard)] += 1;
            }
        });
    }
    println!("{} frequency results, {} others", kinds[0], kinds[1]);
    assert!(
        kinds.iter().all(|&count| count > 0) || std::env::var_os("RUNMAT_SAVED_RESULTS").is_some()
    );
}

/// The record of the sweep for a body that reaches to z = 5 m, not 3 m, in as many bytes.
fn of_a_longer_body(record: &str) -> String {
    let extent = |z: &str| format!("\"source_bounds\":[[0.0,0.0,0.0],[1.0,2.0,{z}]]");
    assert_eq!(record.matches(&extent("3.0")).count(), 1);
    record.replace(&extent("3.0"), &extent("5.0"))
}

/// How far the picture reaches in z.
fn shown_length(run: &str) -> f32 {
    view(run, DISPLACEMENT, "true").bounds.max.z
}

/// A result that another one replaces under the same run id gives the new picture.
#[test]
fn a_replaced_result_gives_the_new_picture() {
    with_run("sweep", |run, mesh| {
        let root = Path::new(&mesh).parent().unwrap().parent().unwrap();
        assert_eq!(shown_length(run), 3.0);
        let record = record_file(root, run);
        let text = fs::read_to_string(&record).unwrap();
        overwrite_unnoticed(&record, &of_a_longer_body(&text));
        for _ in 0..2 {
            assert_eq!(shown_length(run), 5.0);
        }
        overwrite_unnoticed(&record, &text);
        assert_eq!(shown_length(run), 3.0);
    });
}

/// The same in a store that is read through snapshots and has no file times, as a browser project
/// is.
#[test]
fn a_store_without_file_times_shows_what_its_files_hold() {
    use runmat_filesystem::{FsProvider, MemoryFsProvider};
    with_run("sweep", |run, mesh| {
        let root = Path::new(&mesh).parent().unwrap().parent().unwrap();
        let provider = MemoryFsProvider::new();
        let stored = |file: &Path| Path::new("/results").join(file.strip_prefix(root).unwrap());
        for file in tree(root).keys() {
            let to = stored(&root.join(file));
            futures::executor::block_on(async {
                provider.create_dir_all(to.parent().unwrap()).await.unwrap();
                let bytes = fs::read(root.join(file)).unwrap();
                provider.write(&to, &bytes).await.unwrap();
                assert_eq!(provider.metadata(&to).await.unwrap().modified(), None);
            });
        }
        set_artifact_store_for_tests(Arc::new(FilesystemAnalysisArtifactStore {
            root: "/results".into(),
            provider: Arc::new(provider.clone()),
            manifests: RwLock::new(FilesystemManifestCache::default()),
        }));
        assert_eq!(shown_length(run), 3.0);

        let record = record_file(root, run);
        let text = fs::read_to_string(&record).unwrap();
        let file = stored(&record);
        let write = |text: &str| {
            futures::executor::block_on(provider.write(&file, text.as_bytes())).unwrap()
        };
        write(&with_one_change(&text));
        assert!(try_view(run, DISPLACEMENT, "true").is_err());
        write(&of_a_longer_body(&text));
        assert_eq!(shown_length(run), 5.0);
    });
}
