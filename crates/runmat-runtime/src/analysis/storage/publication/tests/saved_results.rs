//! Results that released versions of RunMat saved, opened by this version.
//!
//! `tests/saved-results/<release>/<study>.zip` holds one solved study of a release; the README in
//! that folder says what a study holds and when a release adds one. Set `RUNMAT_SAVED_RESULTS` to
//! a folder of the same layout to run these checks on other results; a study there may also be a
//! folder.
use super::*;
use crate::analysis::assessment::{reassess_saved_study, AssessmentEvaluationLimits};
use crate::analysis::study_result_manifest::{decode, read_saved_study_publication};
use crate::analysis::{
    analysis_field_page_by_run_id_op, analysis_results_by_run_id_op, analysis_results_compare_op,
    analysis_results_extrema_by_run_id_op, analysis_trends_op, AnalysisFieldPageValues,
    AnalysisFieldRequestOptions, AnalysisFieldSelection, AnalysisResultsCompareQuery,
    AnalysisResultsExtremaRequest, AnalysisResultsQuery, AnalysisStudyRunData,
    AnalysisStudyStepNumericalResultData, AnalysisTrendsQuery, PublishedResourceUsage,
};
use serde_json::Value;
use std::fs;

mod frequencies;
mod newer;
mod scripts;
mod shapes;
mod units;
mod unopened;

struct Study {
    release: String,
    name: String,
    folder: PathBuf,
    /// Holds `folder` while a packed study is in use.
    _unpacked: Option<tempfile::TempDir>,
    /// Run id and what the release shows for it.
    shown: Vec<(String, Value)>,
}

fn entries(path: &Path) -> Vec<PathBuf> {
    let mut found = fs::read_dir(path)
        .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    found.sort();
    found
}

fn folders(path: &Path) -> Vec<PathBuf> {
    let mut found = entries(path);
    found.retain(|path| path.is_dir());
    found
}

fn file_name(path: &Path) -> String {
    path.file_name().unwrap().to_str().unwrap().to_owned()
}

fn studies() -> Vec<Study> {
    let root = std::env::var_os("RUNMAT_SAVED_RESULTS").map_or_else(
        || Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/saved-results"),
        PathBuf::from,
    );
    let mut studies = Vec::new();
    for release in folders(&root) {
        for study in entries(&release) {
            let (folder, unpacked) = if study.is_dir() {
                (study.clone(), None)
            } else {
                let unpacked = tempfile::tempdir().unwrap();
                zip::ZipArchive::new(fs::File::open(&study).unwrap())
                    .unwrap()
                    .extract(unpacked.path())
                    .unwrap();
                (unpacked.path().to_path_buf(), Some(unpacked))
            };
            let mut shown = Vec::new();
            for index in 1.. {
                let Ok(bytes) = fs::read(folder.join(format!("shown-{index}.json"))) else {
                    break;
                };
                let value: Value = serde_json::from_slice(&bytes).unwrap();
                shown.push((value["run_id"].as_str().unwrap().to_owned(), value));
            }
            assert!(!shown.is_empty(), "{} shows no run", folder.display());
            studies.push(Study {
                // A folder name has no space: `0.7.9-preview` holds results of "0.7.9 preview".
                release: file_name(&release).replace('-', " "),
                name: study.file_stem().unwrap().to_str().unwrap().to_owned(),
                folder,
                _unpacked: unpacked,
                shown,
            });
        }
    }
    assert!(!studies.is_empty());
    studies
}

fn copy_tree(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::write(target, fs::read(entry.path()).unwrap()).unwrap();
        }
    }
}

/// Every result file below `root` with its content digest. The workspace journal, which holds the
/// lock that reading takes, is not a result file.
fn tree(root: &Path) -> BTreeMap<PathBuf, Digest> {
    let mut files = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(folder) = pending.pop() {
        for entry in fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path == root.join(".artifacts") {
                continue;
            }
            if path.is_dir() {
                pending.push(path);
            } else {
                let digest = Digest::sha256(fs::read(&path).unwrap());
                files.insert(path.strip_prefix(root).unwrap().to_owned(), digest);
            }
        }
    }
    files
}

/// Runs `check` with a private copy of the study's results as the configured artifact store.
fn with_copy(study: &Study, check: impl FnOnce(&Path, &FilesystemAnalysisArtifactStore)) {
    let project = tempfile::tempdir().unwrap();
    let root = project.path().join(".artifacts");
    copy_tree(&study.folder.join("results"), &root);
    let store = Arc::new(FilesystemAnalysisArtifactStore::new(root.clone()));
    set_artifact_store_for_tests(store.clone());
    check(&root, &store);
    reset_artifact_store_for_tests();
}

/// Compares every value the release shows with the value shown now. The release's JSON writes a
/// list of one entry as the entry, and leaves out nothing else.
fn compare(path: &str, shown: &Value, now: &Value, numbers: &mut usize) {
    match (shown, now) {
        (Value::Null, _) => {}
        (Value::Array(shown), Value::Array(now)) => {
            assert_eq!(shown.len(), now.len(), "{path}: length");
            for (index, (shown, now)) in shown.iter().zip(now).enumerate() {
                compare(&format!("{path}[{index}]"), shown, now, numbers);
            }
        }
        (shown, Value::Array(now)) if now.len() == 1 => compare(path, shown, &now[0], numbers),
        (Value::Object(shown), Value::Object(now)) => {
            for (key, shown) in shown {
                if matches!(
                    key.as_str(),
                    "__runmat_json_projection" | "class_name" | "run_id"
                ) || shown.is_null()
                {
                    continue;
                }
                let now = now
                    .get(key)
                    .unwrap_or_else(|| panic!("{path}.{key} is no longer shown: {shown}"));
                compare(&format!("{path}.{key}"), shown, now, numbers);
            }
        }
        (Value::Number(shown), Value::Number(now)) => {
            assert_eq!(shown.as_f64(), now.as_f64(), "{path}");
            *numbers += 1;
        }
        _ => assert_eq!(shown, now, "{path}"),
    }
}

fn full_query() -> AnalysisResultsQuery {
    AnalysisResultsQuery {
        include_field_values: true,
        include_transient_results: true,
        ..AnalysisResultsQuery::default()
    }
}

fn context() -> OperationContext {
    OperationContext::new(None, None)
}

/// Whether a version text such as `0.7.8` or `0.7.5 to 0.7.7` includes `release`.
fn names_release(versions: &str, release: &str) -> bool {
    match versions.split_once(" to ") {
        Some((first, last)) => first <= release && release <= last,
        None => versions == release,
    }
}

#[test]
fn results_of_earlier_releases_show_the_numbers_those_releases_show() {
    let _guard = tests::analysis_test_guard();
    for study in studies() {
        let label = format!("{}/{}", study.release, study.name);
        with_copy(&study, |root, store| {
            let before = tree(root);
            for (run_id, shown) in &study.shown {
                let data = analysis_results_by_run_id_op(run_id, full_query(), context())
                    .unwrap_or_else(|error| panic!("{label} {run_id}: {error:?}"))
                    .data;
                let origin = data.saved_by.clone().unwrap();
                assert!(origin.view_only, "{label}");
                assert!(
                    names_release(&origin.runmat_version, &study.release),
                    "{label}: {origin:?}"
                );
                let mut numbers = 0;
                let mut now = serde_json::to_value(&data).unwrap();
                // `fea.results` counts modes from one.
                for index in now["summary"]["available_mode_indices"]
                    .as_array_mut()
                    .unwrap()
                {
                    *index = (index.as_u64().unwrap() + 1).into();
                }
                let mut shown = shown.clone();
                // Checked above. A preview build named itself by its package version.
                shown.as_object_mut().unwrap().remove("saved_by");
                describe_complex_values(&mut shown);
                correct_the_unit_of_electric_displacement(&mut shown);
                if let Some(omitted) = shown.as_object_mut().unwrap().remove("omitted_fields") {
                    let omitted = omitted.as_array().unwrap();
                    let fields = now["fields"].as_array_mut().unwrap();
                    let before = fields.len();
                    fields.retain(|field| !omitted.contains(&field["field_id"]));
                    assert_eq!(before - fields.len(), omitted.len(), "{label}");
                }
                compare(&label, &shown, &now, &mut numbers);
                let frequency = store.load_run_metadata(run_id).unwrap().is_none();
                assert!(numbers > 0 || frequency, "{label} shows no number");
                if frequency {
                    every_page_opens(&label, run_id, &data);
                }
                println!("{label}: {numbers} numbers equal");
                extrema_match_the_shown_values(&label, run_id, &data);
            }
            let listed = store.list_stored_runs().unwrap();
            assert!(listed.unreadable.is_empty(), "{label}");
            for (run_id, _) in &study.shown {
                let standard = store.load_run_metadata(run_id).unwrap().is_some();
                let listed = listed.runs.iter().any(|(run, _)| run.run_id == *run_id);
                assert_eq!(standard, listed, "{label} {run_id}");
            }
            assert_eq!(tree(root), before, "{label}: reading changed a file");
        });
    }
}

/// Up to 0.7.8 the description of a complex field outside a frequency sweep counts the stored
/// real and imaginary parts. Now it counts complex values, as the description of a sweep's field
/// always did.
fn describe_complex_values(shown: &mut Value) {
    let descriptors = shown.get_mut("field_descriptors");
    let mut imaginary = 0;
    for descriptor in descriptors
        .into_iter()
        .flat_map(|d| d.as_array_mut().unwrap())
    {
        if descriptor["layout"]["representation"] != "complex" {
            continue;
        }
        let parts = descriptor["value_count"].as_u64().unwrap();
        assert_eq!(descriptor["size_bytes"].as_u64(), Some(8 * parts));
        assert_eq!(
            descriptor["shape"].as_array_mut().unwrap().pop(),
            Some(2.into())
        );
        descriptor["dtype"] = "complex".into();
        for count in ["value_count", "element_count"] {
            descriptor[count] = (parts / 2).into();
        }
        imaginary += parts / 2;
        descriptor["paging"] = serde_json::to_value(
            crate::analysis::AnalysisFieldPagingDescriptor::for_value_count(parts as usize / 2),
        )
        .unwrap();
    }
    // The summary adds up the counts of the descriptions.
    if imaginary > 0 {
        let total = &mut shown["summary"]["total_elements"];
        *total = (total.as_u64().unwrap() - imaginary).into();
    }
}

/// Up to 0.7.8 a unit came from words in the name of the field, so electric displacement read "m".
fn correct_the_unit_of_electric_displacement(shown: &mut Value) {
    for descriptor in shown["field_descriptors"]
        .as_array_mut()
        .into_iter()
        .flatten()
    {
        if descriptor["field_id"] == "maxwell.electric_displacement" && descriptor["unit"] == "m" {
            descriptor["unit"] = "C/m^2".into();
        }
    }
}

/// Views that are drawn together, and every later one, share one read of the values.
#[test]
fn the_range_of_an_earlier_complex_field_is_read_once() {
    use crate::analysis::field_range::tests::{forget_ranges, reads_during};
    use crate::analysis::field_scene::build_scene_view;
    const FIELD: &str = "maxwell.element_electric_field";
    let _guard = tests::analysis_test_guard();
    let mut seen = 0;
    for study in studies() {
        if study.name != "rotating-field" {
            continue;
        }
        with_copy(&study, |_, _| {
            let run_id = study.shown[0].0.as_str();
            let draw = || {
                let terms = Default::default();
                build_scene_view(run_id, Some(FIELD), "undeformed", 1.0, false, None, &terms)
                    .unwrap();
            };
            forget_ranges();
            let reads = reads_during(|| {
                std::thread::scope(|scope| {
                    for _ in 0..6 {
                        scope.spawn(draw);
                    }
                });
                draw();
            });
            assert_eq!(reads, [(run_id.to_string(), FIELD.to_string(), None)]);
            seen += 1;
        });
    }
    assert!(seen > 0 || std::env::var_os("RUNMAT_SAVED_RESULTS").is_some());
}

/// 0.7.8 stored a wrong plot range for each complex field of a harmonic electromagnetic run. Its
/// stored values are right, and so are the extremes its study outputs hold. Every reader shows
/// those, and the stored range is not shown.
#[test]
fn a_complex_field_of_an_earlier_release_is_drawn_in_the_range_of_its_values() {
    use crate::analysis::field_scene::{build_scene_view, extrema::field_extrema};
    const FIELD: &str = "maxwell.element_electric_field";
    let _guard = tests::analysis_test_guard();
    let mut seen = 0;
    for study in studies() {
        if study.name != "rotating-field" {
            continue;
        }
        with_copy(&study, |_, _| {
            let (run_id, shown) = &study.shown[0];
            let output = |id: &str| {
                let fields = shown["fields"].as_array().unwrap();
                let field = fields.iter().find(|field| field["field_id"] == id).unwrap();
                let value = &field["values"]["host_f64"];
                value.as_f64().or(value[0].as_f64()).unwrap()
            };
            let expected = (output("e_min"), output("e_max"));
            let index = load_render_tile_index(run_id).unwrap().unwrap();
            let stored = index.field_summaries.iter();
            let stored = stored.clone().find(|s| s.field_id == FIELD).unwrap();
            assert!(
                stored.maximum < 0.7 * expected.1,
                "the stored range is wrong"
            );

            let near = |value: f64, expected: f64| {
                assert!(
                    (value - expected).abs() <= 1e-12 * expected,
                    "{value} {expected}"
                );
            };
            for field in [FIELD, "electric"] {
                let terms = Default::default();
                let (scene, _, _) =
                    build_scene_view(run_id, Some(field), "undeformed", 1.0, false, None, &terms)
                        .unwrap();
                let legend = scene.overlay.unwrap().scalar_legend.unwrap();
                near(legend.minimum, expected.0);
                near(legend.maximum, expected.1);
                let selection = AnalysisFieldSelection::new(field, None);
                let extremes = field_extrema(run_id, &selection, None, None).unwrap();
                near(extremes.minimum.value, expected.0);
                near(extremes.maximum.value, expected.1);
            }
            seen += 1;
        });
    }
    assert!(seen > 0 || std::env::var_os("RUNMAT_SAVED_RESULTS").is_some());
}

/// Reads every page a frequency sweep lists; its results data holds no field values.
fn every_page_opens(label: &str, run_id: &str, data: &crate::analysis::AnalysisResultsData) {
    assert!(!data.field_descriptors.is_empty(), "{label}");
    let mut read = 0;
    for descriptor in &data.field_descriptors {
        // A page holds a limited number of values, so a large field takes several.
        let mut offset = 0;
        loop {
            let page = analysis_field_page_by_run_id_op(
                run_id,
                AnalysisFieldSelection::new(&descriptor.field_id, descriptor.sample),
                AnalysisFieldRequestOptions {
                    offset: Some(offset),
                    limit: Some(usize::MAX),
                },
                context(),
            )
            .unwrap_or_else(|error| panic!("{label} {}: {error:?}", descriptor.field_id))
            .data;
            let (AnalysisFieldPageValues::Real(values)
            | AnalysisFieldPageValues::ComplexInterleaved(values)) = &page.values;
            assert!(
                !values.is_empty() && values.iter().all(|value| value.is_finite()),
                "{label} {} at {offset}",
                descriptor.field_id
            );
            read += values.len();
            offset += page.count;
            assert!(
                offset <= page.total_count,
                "{label} {}",
                descriptor.field_id
            );
            if offset == page.total_count {
                break;
            }
        }
    }
    println!("{label}: {read} sweep values read");
}

/// Reads the extremes of every field through the stored mesh and compares them with the values
/// the release shows.
fn extrema_match_the_shown_values(
    label: &str,
    run_id: &str,
    data: &crate::analysis::AnalysisResultsData,
) {
    let mesh = capture_artifact_store()
        .unwrap()
        .filesystem_scope()
        .and_then(|(root, _)| {
            fs::read_dir(root.join("meshes"))
                .ok()?
                .map(|entry| entry.unwrap().path())
                .find(|path| path.to_str().unwrap().ends_with(".solver-mesh.cbor"))
        })
        .unwrap_or_else(|| panic!("{label} has no solver mesh"));
    let mut read = 0;
    for field in &data.fields {
        let AnalysisFieldValues::HostF64(values) = &field.values else {
            continue;
        };
        let Ok(extrema) = analysis_results_extrema_by_run_id_op(
            AnalysisResultsExtremaRequest {
                run_id: run_id.into(),
                field_id: field.field_id.clone(),
                solver_mesh_artifact_path: Some(mesh.display().to_string()),
                component: None,
                mode: None,
                region: None,
            },
            context(),
        ) else {
            continue;
        };
        if extrema.data.count == values.len() {
            let highest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let lowest = values.iter().copied().fold(f64::INFINITY, f64::min);
            assert_eq!(
                extrema.data.max.value, highest,
                "{label} {}",
                field.field_id
            );
            assert_eq!(extrema.data.min.value, lowest, "{label} {}", field.field_id);
            read += 1;
        }
    }
    println!(
        "{label}: extremes of {read} of {} fields",
        data.fields.len()
    );
}

#[test]
fn results_of_earlier_releases_are_refused_where_this_version_must_have_solved_them() {
    let _guard = tests::analysis_test_guard();
    for study in studies() {
        with_copy(&study, |root, store| {
            for (run_id, _) in &study.shown {
                let compared = analysis_results_compare_op(
                    AnalysisResultsCompareQuery {
                        baseline_run_id: run_id.clone(),
                        candidate_run_id: run_id.clone(),
                    },
                    context(),
                )
                .unwrap_err()
                .message;
                assert!(compared.contains("cannot be compared"), "{compared}");
                let assessed = store
                    .load_assessment_metadata(run_id, 1 << 30)
                    .err()
                    .unwrap()
                    .to_string();
                assert!(assessed.contains("cannot be checked"), "{assessed}");
                let continued = store
                    .export_initial_field(run_id, "thermal.temperature", 1 << 30)
                    .unwrap_err()
                    .to_string();
                assert!(
                    continued.contains("cannot start another calculation"),
                    "{continued}"
                );
                for message in [compared, assessed, continued] {
                    assert!(message.contains("can be viewed, plotted and exported"));
                    assert!(message.contains("run the study again"));
                }
            }
            // No criteria: the study is refused for what it is, not for what is asked of it.
            for (definition, path, _) in manifests(root) {
                let refused = reassess_saved_study(
                    definition,
                    &path,
                    &[],
                    AssessmentEvaluationLimits::default(),
                    || false,
                )
                .err()
                .unwrap()
                .to_string();
                assert!(refused.contains("cannot be checked"), "{refused}");
            }
            let trends = analysis_trends_op(AnalysisTrendsQuery::default(), context())
                .unwrap()
                .data;
            assert!(trends.summaries.is_empty());
            assert_eq!(
                trends.earlier_runs.len(),
                store.list_stored_runs().unwrap().runs.len()
            );
        });
    }
}

/// Every published study of `root`: its definition, manifest path and manifest.
fn manifests(root: &Path) -> Vec<(Digest, PathBuf, Value)> {
    folders(&root.join("publications"))
        .into_iter()
        .map(|publication| {
            let path = publication.join("manifest.json");
            let manifest: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
            let definition = manifest["study_definition_digest"].as_str().unwrap();
            (definition.parse().unwrap(), path, manifest)
        })
        .collect()
}

#[test]
fn the_studies_of_earlier_releases_are_read_for_a_redraw() {
    let _guard = tests::analysis_test_guard();
    let mut studies_read = 0;
    for study in studies() {
        with_copy(&study, |root, store| {
            store.persist_run(&run_with_id("current")).unwrap();
            for (definition, path, manifest) in manifests(root) {
                let label = format!("{}/{}", study.release, study.name);
                let published = read_saved_study_publication(definition, &path)
                    .unwrap_or_else(|error| panic!("{label}: {error}"));
                // A snapshot file holds the published study; it reads back as the same study.
                let text = serde_json::to_string(&published).unwrap();
                let snapshot: AnalysisStudyRunData = serde_json::from_str(&text).unwrap();
                assert_eq!(snapshot, published, "{label}");
                studies_read += 1;

                // Plans that this version estimates differently are an error in its own record.
                let unchecked = published
                    .steps
                    .iter()
                    .any(|step| match &step.numerical_result {
                        AnalysisStudyStepNumericalResultData::StructuralResponseSpectrum(
                            result,
                        ) => {
                            matches!(result.resource_usage, PublishedResourceUsage::Unchecked(_))
                        }
                        AnalysisStudyStepNumericalResultData::StructuralRandomResponse(result) => {
                            matches!(result.resource_usage, PublishedResourceUsage::Unchecked(_))
                        }
                        _ => false,
                    });
                let mut renamed = manifest;
                for step in renamed["public_run"]["steps"].as_array_mut().unwrap() {
                    step["run_id"] = "current".into();
                }
                let own = decode(definition, renamed);
                assert_eq!(own.is_err(), unchecked, "{label}");
                if let Err(error) = own {
                    println!("{label}: {error}");
                    assert!(
                        error.to_string().contains("memory plans"),
                        "{label}: {error}"
                    );
                }
            }
        });
    }
    println!("{studies_read} studies read for a redraw");
}

#[test]
fn the_origin_of_a_result_names_another_version_only() {
    let _guard = tests::analysis_test_guard();
    for study in studies() {
        with_copy(&study, |root, store| {
            store.persist_run(&run_with_id("current")).unwrap();
            let unreadable = run_with_id("unreadable");
            store.persist_run(&unreadable).unwrap();
            let record = root.join("runs/unreadable.json");
            let text = fs::read_to_string(&record).unwrap();
            // A record of this version with the format name of 0.7.4, not a real 0.7.4 record.
            let renamed =
                text.replace(ARTIFACT_SCHEMA_VERSION, "analysis_run_artifact/2026-11-002");
            assert_ne!(renamed, text);
            fs::write(&record, renamed).unwrap();
            // A new store holds nothing read before the change.
            set_artifact_store_for_tests(Arc::new(FilesystemAnalysisArtifactStore::new(
                root.to_path_buf(),
            )));

            for (run_id, _) in &study.shown {
                let origin = result_origin(run_id).unwrap().unwrap();
                assert!(origin.view_only);
                assert!(names_release(&origin.runmat_version, &study.release));
            }
            assert_eq!(result_origin("current"), Ok(None));
            let refused = result_origin("unreadable").unwrap_err();
            assert_eq!(
                refused,
                "This result was saved by RunMat 0.7.2, 0.7.3 or 0.7.4, and this version can't \
                 open it. Run the study again, or open the result in the version that saved it."
            );
            let opened = analysis_results_by_run_id_op("unreadable", full_query(), context())
                .unwrap_err()
                .message;
            assert!(opened.ends_with(&refused), "{opened}");
            assert_eq!(
                result_origin("absent"),
                Err("no stored result has run id `absent`".to_owned())
            );
        });
    }
}

fn run_with_id(run_id: &str) -> AnalysisRunResult {
    let mut run = run();
    run.run_id = run_id.to_owned();
    run
}

#[test]
fn a_new_result_leaves_the_results_of_earlier_releases_as_they_are() {
    let _guard = tests::analysis_test_guard();
    let new = run();
    for study in studies() {
        with_copy(&study, |root, store| {
            let before = tree(root);
            set_artifact_store_for_tests(Arc::new(FilesystemAnalysisArtifactStore::new(
                root.to_path_buf(),
            )));
            for id in ["incoming", "next"] {
                store.commit_publication(prepare(&new, &[id])).unwrap();
            }
            let mut standalone = new.clone();
            standalone.run_id = "standalone".into();
            store.persist_run(&standalone).unwrap();
            let after = tree(root);
            for (path, digest) in &before {
                assert_eq!(after.get(path), Some(digest), "{}", path.display());
            }
            let origin = store.record_origin("incoming").unwrap().unwrap();
            assert!(!origin.view_only);
            assert_eq!(origin.runmat_version, env!("CARGO_PKG_VERSION"));
            for (run_id, _) in &study.shown {
                assert!(store.record_origin(run_id).unwrap().unwrap().view_only);
            }
        });
    }
}

/// Files of the study's stored runs below `folder` of its publication.
fn record_files(root: &Path) -> Vec<PathBuf> {
    let publications = folders(&root.join("publications"));
    publications
        .iter()
        .flat_map(|publication| fs::read_dir(publication.join("runs")).unwrap())
        .map(|entry| entry.unwrap().path())
        .collect()
}

#[test]
fn a_damaged_or_missing_file_of_an_earlier_release_is_an_error_without_numbers() {
    let _guard = tests::analysis_test_guard();
    // The first stored number with a fraction; times are text and do not match.
    let number = regex::Regex::new(r#"":-?[0-9]+\.[0-9]"#).unwrap();
    for study in studies() {
        let read_all = || {
            study
                .shown
                .iter()
                .map(|(run_id, _)| analysis_results_by_run_id_op(run_id, full_query(), context()))
                .collect::<Vec<_>>()
        };
        // One digit of a stored number.
        with_copy(&study, |root, _| {
            for record in record_files(root) {
                let text = fs::read_to_string(&record).unwrap();
                let digit = number
                    .find(&text)
                    .unwrap_or_else(|| panic!("{}", record.display()))
                    .end()
                    - 1;
                let mut bytes = text.into_bytes();
                bytes[digit] = if bytes[digit] == b'7' { b'3' } else { b'7' };
                fs::write(&record, bytes).unwrap();
            }
            assert!(read_all().iter().all(Result::is_err));
        });
        // A record cut short.
        with_copy(&study, |root, _| {
            for record in record_files(root) {
                let bytes = fs::read(&record).unwrap();
                fs::write(&record, &bytes[..bytes.len() / 2]).unwrap();
            }
            assert!(read_all().iter().all(Result::is_err));
        });
        // A record that is gone.
        with_copy(&study, |root, _| {
            for record in record_files(root) {
                fs::remove_file(record).unwrap();
            }
            assert!(read_all().iter().all(Result::is_err));
        });
        // The stored values changed, then gone.
        for damage in [
            (|path: &Path| {
                let mut bytes = fs::read(path).unwrap();
                *bytes.last_mut().unwrap() ^= 1;
                fs::write(path, bytes).unwrap();
            }) as fn(&Path),
            |path: &Path| fs::remove_file(path).unwrap(),
        ] {
            with_copy(&study, |root, store| {
                for object in fs::read_dir(root.join("objects")).unwrap() {
                    damage(&object.unwrap().path());
                }
                for ((run_id, _), read) in study.shown.iter().zip(read_all()) {
                    // A sweep's values are read by page; its data holds none.
                    if store.load_run_metadata(run_id).unwrap().is_some() {
                        assert!(read.is_err(), "{} {run_id}", study.name);
                    }
                }
            });
        }
    }
}

/// A script can ask for both lists without checking first that they exist.
#[test]
fn the_trends_of_an_empty_project_have_both_lists() {
    let _guard = tests::analysis_test_guard();
    let project = tempfile::tempdir().unwrap();
    set_artifact_store_for_tests(Arc::new(FilesystemAnalysisArtifactStore::new(
        project.path().join(".artifacts"),
    )));
    let trends = futures::executor::block_on(crate::builtins::fea::fea_trends_builtin(
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    reset_artifact_store_for_tests();
    let runmat_value::Value::Object(trends) = trends else {
        panic!("{trends:?}");
    };
    for list in ["summaries", "earlier_runs", "unreadable_results"] {
        assert!(trends.properties().get(list).is_some(), "{list}");
    }
}
