//! Authored observations, isolated imported criteria and immutable cold reassessment.
use super::*;
use runmat_analysis_core::{AssessmentIssue, AssessmentStatus};
use runmat_analysis_fea::results::field::RecoveredFieldSample;
use runmat_runtime::analysis::assessment::{
    judged_moment, PublishedStudyAssessment, PublishedStudyReassessment,
};

fn invoke(project: &TempDir, args: &[&str]) -> Value {
    let output = runmat(project, args);
    assert!(
        output.status.success(),
        "command={args:?}\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("typed command JSON")
}

#[test]
fn authored_transient_and_frequency_assessments_reopen_without_re_solving_the_numerical_run() {
    for (source, study) in [
        (
            include_str!("../fixtures/typed_box_transient_assessments.fea"),
            "structural_transient",
        ),
        (
            include_str!("../fixtures/typed_box_frequency_assessments.fea"),
            "structural_harmonic",
        ),
    ] {
        let project = TempDir::new().unwrap();
        fs::create_dir_all(project.path().join("src/geometry")).unwrap();
        fs::write(
            project.path().join("runmat.toml"),
            "[package]\nname = \"assessment-qualification\"\n[sources]\nroots = [\"src\"]\n",
        )
        .unwrap();
        fs::write(
            project.path().join("src/geometry/box.brep"),
            include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep"),
        )
        .unwrap();
        fs::write(
            project.path().join("src/verify_peak.m"),
            include_str!("../fixtures/verify_peak.m"),
        )
        .unwrap();
        fs::write(
            project.path().join("src/materials.module"),
            include_str!("../fixtures/materials.module"),
        )
        .unwrap();
        let source_path = project.path().join("src/main.fea");
        fs::write(&source_path, source).unwrap();
        let checked = invoke(
            &project,
            &[
                "--offline",
                "check",
                "src/main.fea",
                "--study",
                study,
                "--json",
            ],
        );
        assert_eq!(checked["status"], "valid");
        let run = invoke(
            &project,
            &[
                "--offline",
                "run",
                "src/main.fea",
                "--study",
                study,
                "--json",
            ],
        );
        let reports: Vec<PublishedStudyAssessment> =
            serde_json::from_value(run["assessments"].clone()).unwrap();
        assert_eq!(reports.len(), 2);
        assert!(reports
            .iter()
            .all(|report| report.result.status == AssessmentStatus::Passed));
        assert!(reports
            .iter()
            .any(|report| report.function_execution_identity.is_some()));
        let values: Vec<_> = reports
            .iter()
            .map(|report| report.evidence.as_ref().unwrap().value)
            .collect();
        assert!(
            values.iter().all(|value| *value > 0.0 && *value < 0.001),
            "{values:?}"
        );
        let manifest = run["result_manifest_artifact_path"].as_str().unwrap();
        let manifest_path = project.path().join(manifest);
        let original_bytes = fs::read(&manifest_path).unwrap();
        let definition = run["study_definition_digest"].as_str().unwrap();
        let reassess_args = [
            "--offline",
            "reassess",
            "src/main.fea",
            "--study",
            study,
            "--original-definition",
            definition,
            "--result-manifest",
            manifest,
            "--json",
        ];
        for (revised, expected) in [
            (
                source
                    .replace("maximum = 1 mm", "maximum = 0.000000000001 m")
                    .replace("parameters = [1 mm]", "parameters = [0.000000000001 m]"),
                AssessmentStatus::Failed,
            ),
            (
                source.replace("evidence = authored_samples", "evidence = certified_bound"),
                AssessmentStatus::Indeterminate,
            ),
        ] {
            fs::write(&source_path, revised).unwrap();
            // Each command starts a fresh process: it must reopen authenticated saved evidence.
            let report: PublishedStudyReassessment =
                serde_json::from_value(invoke(&project, &reassess_args)).unwrap();
            assert_eq!(report.assessments.len(), reports.len());
            assert_eq!(report.study_definition.to_string(), definition);
            assert!(report
                .assessments
                .iter()
                .all(|assessment| assessment.result.status == expected));
            assert_eq!(
                report
                    .assessments
                    .iter()
                    .map(|assessment| assessment.evidence.as_ref().unwrap().value)
                    .collect::<Vec<_>>(),
                values
            );
            assert_eq!(
                report
                    .assessments
                    .iter()
                    .map(|assessment| &assessment.run_id)
                    .collect::<Vec<_>>(),
                reports
                    .iter()
                    .map(|assessment| &assessment.run_id)
                    .collect::<Vec<_>>()
            );
            assert_eq!(fs::read(&manifest_path).unwrap(), original_bytes);
        }
    }
}

/// A sweep with a limit on an output that names no frequency: the value at the last one, which
/// says nothing about the others. The same limit on the largest sample has a verdict, and so has
/// a limit that the last value already breaks.
#[test]
fn a_limit_on_the_last_frequency_of_a_sweep_has_no_verdict() {
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("src/geometry")).unwrap();
    let source = include_str!("../fixtures/typed_box_frequency_assessments.fea").replace(
        "    assessment deflection {",
        "    assessment last_deflection {\n        value = output.spatial_peak\n        maximum = 1 mm\n        evidence = authored_samples\n    }\n    assessment last_broken {\n        value = output.spatial_peak\n        maximum = 0.000000000001 m\n        evidence = authored_samples\n    }\n    assessment deflection {",
    );
    for (path, contents) in [
        (
            "runmat.toml",
            b"[package]\nname = \"last-frequency\"\n[sources]\nroots = [\"src\"]\n".as_slice(),
        ),
        (
            "src/geometry/box.brep",
            include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep").as_slice(),
        ),
        (
            "src/verify_peak.m",
            include_bytes!("../fixtures/verify_peak.m").as_slice(),
        ),
        (
            "src/materials.module",
            include_bytes!("../fixtures/materials.module").as_slice(),
        ),
        ("src/main.fea", source.as_bytes()),
    ] {
        fs::write(project.path().join(path), contents).unwrap();
    }
    let run = invoke(
        &project,
        &[
            "--offline",
            "run",
            "src/main.fea",
            "--study",
            "structural_harmonic",
            "--json",
        ],
    );
    let reports: Vec<PublishedStudyAssessment> =
        serde_json::from_value(run["assessments"].clone()).unwrap();
    for report in &reports {
        assert_eq!(
            (report.result.status, report.last_value_only.is_some()),
            match report.definition.assessment_id.as_str() {
                "last_deflection" => (AssessmentStatus::Indeterminate, true),
                "last_broken" => (AssessmentStatus::Failed, true),
                _ => (AssessmentStatus::Passed, false),
            },
            "{report:?}"
        );
    }
    assert_eq!(reports.len(), 4);
}

/// An output without `sample` is the value at the end time: here, the last point of the history
/// that reads the same reduction. A limit on it judges every computed time, so the pulse's peak
/// fails a limit that the end value is within, and the study's own history gives the same peak.
#[test]
fn a_limit_on_a_transient_output_judges_every_computed_time() {
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("src/geometry")).unwrap();
    let limit = |name: &str, output: &str, rule: &str| {
        format!(
            "    assessment {name} {{\n        value = output.{output}\n        {rule}\n        \
             evidence = authored_samples\n    }}\n"
        )
    };
    // The deflection ends near 2e-10 m after a peak near 3.5e-9 m.
    let (tight, wide) = ("maximum = 0.000000001 m", "maximum = 1 mm");
    let point = "    output tip = interpolate(magnitude(analysis.response.field.node.displacement), at = [0.5 m, 0.5 m, 0.5 m])\n    output tip_history = sample(output.tip, over = time, at = [0 s, 0.01 s, 0.02 s, 0.03 s, 0.04 s, 0.05 s, 0.06 s, 0.07 s, 0.08 s, 0.09 s, 0.1 s])\n    output tip_peak = max(output.tip_history, over = time)\n";
    let added = [
        "    output last = sample(output.spatial_peak, over = time, at = [0.1 s])\n    output last_peak = max(output.last, over = time)\n    output least = min(output.peak_history, over = time)\n",
        point,
        &limit("within", "spatial_peak", wide),
        &limit("hidden", "spatial_peak", tight),
        &limit("lowest", "spatial_peak", "minimum = 0.00000000001 m"),
        &limit("lowest_within", "spatial_peak", "minimum = -1 mm"),
        &limit(
            "between",
            "spatial_peak",
            "minimum = -0.00000001 m\n        maximum = 0.000000001 m",
        ),
        &limit("tip_limit", "tip", tight),
        &limit(
            "end_function",
            "spatial_peak",
            "function = verify_peak\n        parameters = [1 mm]",
        ),
    ]
    .concat();
    let peak = "    output peak = max(output.peak_history, over = time)\n";
    let source = include_str!("../fixtures/typed_box_transient_assessments.fea")
        .replace(peak, &format!("{peak}{added}"));
    for (path, contents) in [
        (
            "runmat.toml",
            b"[package]\nname = \"final-output\"\n[sources]\nroots = [\"src\"]\n".as_slice(),
        ),
        (
            "src/geometry/box.brep",
            include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep").as_slice(),
        ),
        (
            "src/verify_peak.m",
            include_bytes!("../fixtures/verify_peak.m").as_slice(),
        ),
        (
            "src/materials.module",
            include_bytes!("../fixtures/materials.module").as_slice(),
        ),
        ("src/main.fea", source.as_bytes()),
    ] {
        fs::write(project.path().join(path), contents).unwrap();
    }
    let run = invoke(
        &project,
        &[
            "--offline",
            "run",
            "src/main.fea",
            "--study",
            "structural_transient",
            "--json",
        ],
    );
    // The output keeps stating the value at the end.
    let value = |id| super::structural_impact::published_scalar(project.path(), id);
    let end = value("spatial_peak");
    assert!(end > 0.0);
    assert_eq!(end, value("last_peak"));
    assert!(end < value("peak"));
    let reports: Vec<PublishedStudyAssessment> =
        serde_json::from_value(run["assessments"].clone()).unwrap();
    let report = |id: &str| {
        reports
            .iter()
            .find(|report| report.definition.assessment_id == id)
            .unwrap()
    };
    use AssessmentStatus::{Failed, Passed};
    for (id, status, decided, time) in [
        ("within", Passed, "peak", 0.01),
        ("hidden", Failed, "peak", 0.01),
        ("lowest", Failed, "least", 0.0),
        ("lowest_within", Passed, "least", 0.0),
        ("between", Failed, "peak", 0.01),
        ("tip_limit", Failed, "tip_peak", 0.01),
    ] {
        let report = report(id);
        assert_eq!(report.result.status, status, "{report:?}");
        assert_eq!(report.last_value_only, None);
        assert_eq!(report.judged_samples.as_ref().unwrap().count, 11);
        let evidence = report.evidence.as_ref().unwrap();
        assert_eq!(evidence.value, value(decided), "{id}");
        assert_eq!(
            judged_moment(report),
            Some(RecoveredFieldSample::TimeSeconds(time)),
            "{id}"
        );
    }
    let line = report("hidden").summary_line.as_ref().unwrap();
    assert!(
        line.starts_with("Peak ") && line.contains(" at 0.01 s, of 11 times · limit "),
        "{line}"
    );
    let start = &report("lowest").judged_samples.as_ref().unwrap().message;
    assert!(
        start.contains("at the start, 0 s.")
            && start.contains("sample(output.spatial_peak, over = time, at = [0.1 s])"),
        "{start}"
    );
    // A function gets one value, and the end value can't stand for the run.
    let function = report("end_function");
    assert_eq!(
        (function.result.status, function.result.issue),
        (
            AssessmentStatus::Indeterminate,
            Some(AssessmentIssue::IncompleteOutput)
        )
    );
    assert!(function.last_value_only.is_some());
    assert_eq!(function.judged_samples, None);
    // A limit on a written sample judges that sample alone.
    assert_eq!(report("deflection").judged_samples, None);

    // Without one of the computed times the run can't show that the limit held.
    let field_id = "transient.displacement.5";
    let publications = project.path().join(".artifacts/publications");
    let mut lost = 0;
    for publication in fs::read_dir(publications).unwrap() {
        for record in fs::read_dir(publication.unwrap().path().join("runs")).unwrap() {
            let record: Value =
                serde_json::from_slice(&fs::read(record.unwrap().path()).unwrap()).unwrap();
            for field in record["fields"].as_array().unwrap() {
                if field["field_id"] != field_id {
                    continue;
                }
                for chunk in field["manifest"]["chunks"].as_array().unwrap() {
                    let digest = chunk["digest"].as_str().unwrap();
                    let object = digest.strip_prefix("sha256:").unwrap();
                    fs::remove_file(project.path().join(".artifacts/objects").join(object))
                        .unwrap();
                    lost += 1;
                }
            }
        }
    }
    assert!(lost > 0);
    let again = invoke(
        &project,
        &[
            "--offline",
            "reassess",
            "src/main.fea",
            "--study",
            "structural_transient",
            "--original-definition",
            run["study_definition_digest"].as_str().unwrap(),
            "--result-manifest",
            run["result_manifest_artifact_path"].as_str().unwrap(),
            "--json",
        ],
    );
    let again: PublishedStudyReassessment = serde_json::from_value(again).unwrap();
    let within = again
        .assessments
        .iter()
        .find(|report| report.definition.assessment_id == "within")
        .unwrap();
    assert_eq!(within.result.status, AssessmentStatus::Indeterminate);
    assert_eq!(within.judged_samples, None);
    let message = within.last_value_only.as_ref().unwrap();
    assert!(
        message.contains("The rest of the run couldn't be judged: "),
        "{message}"
    );
}

/// A function gets one value, so an end value leaves it without a verdict. Writing the lines that
/// the message gives, with times for `[...]`, and giving the function the largest sample decides
/// it. The lines are read from the message itself.
#[test]
fn following_the_message_on_an_end_value_gives_a_verdict() {
    let fixture = include_str!("../fixtures/typed_box_transient_assessments.fea");
    let (before, _) = fixture.split_once("    output peak_history").unwrap();
    let limit = |output: &str| {
        format!(
            "    assessment deflection {{
        value = output.{output}
        function = verify_peak
        parameters = [1 mm]
        evidence = authored_samples
    }}
"
        )
    };
    let project = TempDir::new().unwrap();
    fs::create_dir_all(project.path().join("src/geometry")).unwrap();
    for (path, contents) in [
        (
            "runmat.toml",
            b"[package]\nname = \"end-value\"\n[sources]\nroots = [\"src\"]\n".as_slice(),
        ),
        (
            "src/geometry/box.brep",
            include_bytes!("../../../runmat-geometry/io/tests/fixtures/box.brep").as_slice(),
        ),
        (
            "src/verify_peak.m",
            include_bytes!("../fixtures/verify_peak.m").as_slice(),
        ),
        (
            "src/materials.module",
            include_bytes!("../fixtures/materials.module").as_slice(),
        ),
    ] {
        fs::write(project.path().join(path), contents).unwrap();
    }
    let reports = |body: &str| -> Vec<PublishedStudyAssessment> {
        fs::write(
            project.path().join("src/main.fea"),
            format!("{before}{body}}}\n"),
        )
        .unwrap();
        let checked = invoke(&project, &["--offline", "check", "src/main.fea", "--json"]);
        assert_eq!(checked["status"], "valid");
        let run = invoke(&project, &["--offline", "run", "src/main.fea", "--json"]);
        serde_json::from_value(run["assessments"].clone()).unwrap()
    };
    let end = reports(&limit("spatial_peak"));
    assert_eq!(end[0].result.status, AssessmentStatus::Indeterminate);
    let message = end[0].last_value_only.as_ref().unwrap();
    let lines: String = message
        .split('`')
        .filter(|text| text.starts_with("output "))
        .map(|line| format!("    {}\n", line.replace("[...]", "[0.01 s, 0.02 s, 0.1 s]")))
        .collect();
    let followed = reports(&(lines + &limit("largest")));
    assert_eq!(followed.len(), 1);
    assert_eq!(
        followed[0].result.status,
        AssessmentStatus::Passed,
        "{followed:?}"
    );
}
