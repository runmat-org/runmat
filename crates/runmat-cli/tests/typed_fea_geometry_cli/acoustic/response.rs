//! Cavity modes and pressure transients run through the authored CLI and publish fields.
use super::super::*;

fn project(study: &str) -> TempDir {
    let project = TempDir::new().unwrap();
    fs::create_dir(project.path().join("src")).unwrap();
    fs::write(project.path().join("runmat.toml"),
        "[package]\nname = \"typed-acoustic-response\"\n[sources]\nroots = [\"src\"]\n[runtime.fea]\nartifact_root = \"artifacts\"\nstudy_artifact_root = \"study-artifacts\"\n").unwrap();
    fs::write(
        project.path().join("src/makePart.m"),
        "function part = makePart()\npart = geometry.finish(geometry.box(1, 1, 1));\nend\n",
    )
    .unwrap();
    fs::write(project.path().join("src/materials.module"), MATERIALS).unwrap();
    fs::write(project.path().join("src/main.fea"), study).unwrap();
    project
}

fn run_summary(project: &TempDir, study: &str) -> Value {
    let output = runmat(
        project,
        &["run", "src/main.fea", "--study", study, "--json"],
    );
    assert!(
        output.status.success(),
        "stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn run(project: &TempDir, study: &str) -> (Value, AnalysisRunResultView) {
    let summary = run_summary(project, study);
    let run_id = summary["step_run_ids"][0].as_str().unwrap().to_string();
    let store = FilesystemAnalysisArtifactStore::new(project.path().join("artifacts"));
    let run = store
        .load_run(&run_id)
        .unwrap()
        .expect("standard run record");
    (summary, AnalysisRunResultView(run))
}

struct AnalysisRunResultView(runmat_runtime::analysis::AnalysisRunResult);
impl AnalysisRunResultView {
    fn field(&self, id: &str) -> Vec<&runmat_analysis_core::AnalysisField> {
        self.0
            .run
            .fields
            .iter()
            .filter(|f| f.field_id == id)
            .collect()
    }

    fn unique_field(&self, id: &str) -> &runmat_analysis_core::AnalysisField {
        let fields = self.field(id);
        assert_eq!(fields.len(), 1, "exactly one public field {id}");
        fields[0]
    }

    fn assert_inventory(&self, expected: impl IntoIterator<Item = String>) {
        let mut expected: Vec<_> = expected.into_iter().collect();
        let mut actual: Vec<_> = self
            .0
            .run
            .fields
            .iter()
            .map(|f| f.field_id.clone())
            .collect();
        expected.sort();
        actual.sort();
        assert_eq!(actual, expected, "complete public field inventory");
    }
}

/// Five modes of the unit cube with rigid walls.
fn rigid_cavity(outputs: &str) -> TempDir {
    project(&study("acoustic modal { modes = 5 }", outputs).replace(
        "    constraint drive {\n        acoustic.pressure { target = geometry.part.region.surface; value = signal.pulse }\n    }\n",
        "    load walls {\n        acoustic.rigid_wall { target = geometry.part.region.surface }\n    }\n",
    ))
}

// witness: FEA-ACOUSTIC-MODAL-001/rigid_box_modes @ acoustic_modal/tet10/public_study; coverage:
//   partial;
//   boundary: A rigid unit cube on a quadratic mesh run through the CLI returns a zero-frequency
//   uniform mode and three axial modes within 2 percent of c/2L = 171.5 Hz; the first ten modes
//   within 0.5 percent are not asserted.
// witness: FEA-ACOUSTIC-MODAL-001/modal_publication @ acoustic_modal/tet10/public_study; coverage:
//   partial;
//   check: rigid-cavity-modes; boundary: The modal run publishes modal.frequency_hz and five acoustic.pressure mode fields and
//   is numerically acceptable; residuals and normalization are not asserted; a cabin-sized model is
//   not run.
#[test]
fn rigid_cube_cavity_modes_match_rectangular_room_frequencies() {
    let project =
        rigid_cavity("    output mode_shapes = analysis.sound.field.node.acoustic_pressure\n");
    let (summary, run) = run(&project, "response");
    assert_eq!(summary["procedure"], "acoustic_modal");
    let frequencies = run.field("modal.frequency_hz");
    let values = frequencies[0].as_host_f64().unwrap();
    // c / 2L = 171.5 Hz for the three axial modes of the unit cube; 0 Hz uniform mode.
    assert!(values[0].abs() < 1e-3, "{values:?}");
    for value in &values[1..4] {
        assert!((value - 171.5).abs() / 171.5 < 0.02, "{values:?}");
    }
    run.assert_inventory(
        (1..=5)
            .map(|mode| format!("acoustic.mode_shape.{mode}"))
            .chain(["modal.frequency_hz".into(), "modal.eigenvalue".into()]),
    );
    for mode in 1..=5 {
        let pressure = run.unique_field(&format!("acoustic.mode_shape.{mode}"));
        assert!(!pressure.as_host_f64().unwrap().is_empty());
        assert!(pressure
            .as_host_f64()
            .unwrap()
            .iter()
            .all(|value| value.is_finite()));
    }
    assert!(run.0.numerically_acceptable);
}

#[test]
fn check_refuses_a_reduced_cavity_mode_output_and_says_what_the_analysis_gives() {
    let project = rigid_cavity(
        "    output peak = max(analysis.sound.field.node.acoustic_pressure, over = geometry.part.region.surface)\n",
    );
    let output = runmat(&project, &["check", "src/main.fea"]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(!output.status.success(), "{text}");
    for part in [
        "output `peak`",
        "an acoustic modal analysis gives its mode shapes",
    ] {
        assert!(text.contains(part), "{text}");
    }
}

// witness: FEA-ACOUSTIC-TRANSIENT-001/pressure_time_history_publication @
//   acoustic_transient/tet10/public_study; coverage: partial;
//   boundary: A quadratic-mesh pulse study run through the CLI publishes 21 native pressure
//   snapshots and the complete authored history on a 21-point time axis ending at 2 ms, all
//   finite, with the prescribed surface carrying the pulse peak at 0.5 ms. The run is reopened
//   from public storage before these assertions.
#[test]
fn pressure_transient_publishes_its_complete_time_history() {
    let project = project(&study(
        "acoustic transient { start_time = 0 s; end_time = 2 ms; time_step = 0.1 ms }",
        r#"
    output pressure_history {
        value = sample(
            analysis.sound.field.node.acoustic_pressure,
            over = time,
            at = [0 ms, 0.1 ms, 0.2 ms, 0.3 ms, 0.4 ms, 0.5 ms, 0.6 ms,
                  0.7 ms, 0.8 ms, 0.9 ms, 1 ms, 1.1 ms, 1.2 ms, 1.3 ms,
                  1.4 ms, 1.5 ms, 1.6 ms, 1.7 ms, 1.8 ms, 1.9 ms, 2 ms],
        )
        retention = explicit_samples
        maximum_samples = 21
    }
"#,
    ));
    let (summary, run) = run(&project, "response");
    assert_eq!(summary["procedure"], "acoustic_transient");
    run.assert_inventory(
        (1..=21)
            .map(|index| format!("acoustic.pressure.time.{index}"))
            .chain([
                "acoustic.time_s".into(),
                "acoustic.energy_j".into(),
                "acoustic.boundary_absorbed_energy_j".into(),
            ]),
    );
    let snapshots: Vec<_> = (1..=21)
        .map(|index| run.unique_field(&format!("acoustic.pressure.time.{index}")))
        .collect();
    assert_eq!(snapshots.len(), 21);
    let times = run.field("acoustic.time_s")[0].as_host_f64().unwrap();
    assert_eq!(times.len(), 21);
    assert!((times[20] - 2e-3).abs() < 1e-12);
    // The prescribed surface carries the exact pulse peak at 0.5 ms; the interior responds.
    let at_peak = snapshots[5].as_host_f64().unwrap();
    let peak = at_peak.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert!((peak - 1.0).abs() < 1e-9 || peak > 1.0, "{peak}");
    assert!(snapshots.iter().all(|field| field
        .as_host_f64()
        .unwrap()
        .iter()
        .all(|v| v.is_finite())));
    assert!(at_peak.iter().any(|v| (v - 1.0).abs() < 1e-9));
    let [history] = run.0.run.observation_histories.as_slice() else {
        panic!("one cold-authored acoustic pressure history");
    };
    assert_eq!(history.manifest().observation_id.0, "pressure_history");
    assert_eq!(history.manifest().samples.len(), 21);
    assert_eq!(
        history.manifest().samples.first().unwrap().coordinate,
        runmat_analysis_fea::results::field::RecoveredFieldSample::TimeSeconds(0.0)
    );
    assert_eq!(
        history.manifest().samples.last().unwrap().coordinate,
        runmat_analysis_fea::results::field::RecoveredFieldSample::TimeSeconds(2e-3)
    );
}

#[test]
fn pressure_transient_reduces_the_pressure_it_publishes() {
    let project = project(&study(
        "acoustic transient { start_time = 0 s; end_time = 0.9 ms; time_step = 0.1 ms }",
        r#"
    output largest = max(analysis.sound.field.node.acoustic_pressure, over = geometry.part.region.body)
    output lowest = min(analysis.sound.field.node.acoustic_pressure, over = geometry.part.region.body)
    output pressure = analysis.sound.field.node.acoustic_pressure
    output largest_history = sample(output.largest, over = time, at = [200 us, 500 us, 900 us])
    output pressure_history = sample(output.pressure, over = time,
        at = [0 us, 100 us, 200 us, 300 us, 400 us, 500 us, 600 us, 700 us, 800 us, 900 us])
    output peak = max(output.largest_history, over = time)
"#,
    ));
    // In binary, 900 us is not 0.9 ms: the last sample is still the end of the transient.
    assert_ne!(900.0 * 1.0e-6, 0.9 * 1.0e-3);
    let (_, run) = run(&project, "response");
    let snapshot = |time: usize| {
        run.unique_field(&format!("acoustic.pressure.time.{}", time + 1))
            .as_host_f64()
            .unwrap()
    };
    let largest = |time: usize| {
        snapshot(time)
            .iter()
            .copied()
            .fold(f64::NEG_INFINITY, f64::max)
    };
    let last = |id: &str| {
        run.0
            .run
            .observations
            .iter()
            .find(|output| output.observation_id.0 == id)
            .unwrap_or_else(|| panic!("no output `{id}`"))
            .field
            .as_host_f64()
            .unwrap()
    };
    assert_eq!(last("largest"), [largest(9)]);
    let lowest = snapshot(9).iter().copied().fold(f64::INFINITY, f64::min);
    assert_eq!(last("lowest"), [lowest]);
    assert_eq!(last("pressure"), snapshot(9));
    let history = run
        .0
        .run
        .observation_histories
        .iter()
        .find(|history| history.manifest().observation_id.0 == "largest_history")
        .expect("the sampled largest pressure");
    let sampled: Vec<_> = history
        .samples()
        .iter()
        .map(|sample| sample.result.field.as_host_f64().unwrap()[0])
        .collect();
    assert_eq!(sampled, [2, 5, 9].map(largest));
    assert!(sampled[1] >= 1.0, "{sampled:?}");
    let [peak] = run.0.run.series_reductions.as_slice() else {
        panic!("one reduction over time");
    };
    let runmat_analysis_fea::results::observation::SeriesReductionPayload::Values { field, .. } =
        &peak.payload
    else {
        panic!("one value over time");
    };
    let highest = sampled.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(field.as_host_f64().unwrap(), [highest]);
}

/// The value of output `id` at each frequency of a sweep.
fn over_frequency(project: &TempDir, summary: &Value, id: &str) -> Vec<f64> {
    let run_id = summary["step_run_ids"][0].as_str().unwrap();
    let store = FilesystemAnalysisArtifactStore::new(project.path().join("artifacts"));
    let retained = store.load_acoustic_frequency(run_id).unwrap().unwrap();
    let runmat_runtime::analysis::AnalysisStudyStepNumericalResultData::AcousticFrequency(sweep) =
        &retained.numerical_result
    else {
        panic!("an acoustic sweep");
    };
    sweep
        .entries
        .iter()
        .map(|entry| {
            entry
                .observations
                .iter()
                .find(|result| result.observation_id.0 == id)
                .unwrap_or_else(|| panic!("no output `{id}`"))
                .field
                .as_host_f64()
                .unwrap()[0]
        })
        .collect()
}

/// The level at a point is that of the pressure amplitude there, at every frequency.
#[test]
fn a_sound_level_at_a_point_follows_the_amplitude_over_frequency() {
    const FREQUENCIES_HZ: [f64; 3] = [50.0, 70.0, 90.0];
    let source = |frequencies: &str, outputs: &str| {
        let model = MODEL
            .replace("order = quadratic", "order = linear")
            .replace("value = signal.pulse", "value = 1 Pa");
        let (before, rest) = model.split_once("    signal pulse").unwrap();
        let (_, drive) = rest.split_once("    constraint drive").unwrap();
        format!(
            "{before}    constraint drive{drive}
study response {{
    geometry = geometry.part
    mesh = mesh.volume
    model = model.cavity
    analysis sound {{ acoustic harmonic {{ frequencies = {frequencies} Hz }} }}
{outputs}}}
"
        )
    };
    let pressure = "analysis.sound.field.node.acoustic_pressure";
    let points = [
        ("center", "[0.5 m, 0.5 m, 0.5 m]"),
        ("corner", "[0.3 m, 0.2 m, 0.4 m]"),
    ];
    let mut outputs = String::new();
    for (name, at) in points {
        outputs += &format!(
            "    output {name}_level = interpolate(level({pressure}), at = {at})
    output {name}_amplitude = interpolate(magnitude({pressure}), at = {at})
    output {name}_levels = sample(output.{name}_level, over = frequency, at = [50, 70, 90] Hz)
    output {name}_amplitudes = sample(output.{name}_amplitude, over = frequency, at = [50, 70, 90] Hz)
    output {name}_loudest = max(output.{name}_levels, over = frequency)
    assessment {name}_limit {{ value = output.{name}_loudest; maximum = 60; evidence = authored_samples }}
"
        );
    }
    let swept = project(&source("[50, 70, 90]", &outputs));
    let summary = run_summary(&swept, "response");
    let history = |id: &str| over_frequency(&swept, &summary, id);
    // A peak amplitude, referred to its root mean square and 20 uPa.
    let level = |amplitude: f64| 20.0 * (amplitude / 2.0_f64.sqrt() / 20.0e-6).log10();
    let mut middle = Vec::new();
    for (index, (name, _)) in points.iter().enumerate() {
        let levels = history(&format!("{name}_levels"));
        let amplitudes = history(&format!("{name}_amplitudes"));
        assert_eq!(levels.len(), FREQUENCIES_HZ.len());
        for (decibel, amplitude) in levels.iter().zip(&amplitudes) {
            assert!((decibel - level(*amplitude)).abs() < 1.0e-9, "{name}");
        }
        assert!(amplitudes[0] != amplitudes[1] && amplitudes[1] != amplitudes[2]);
        let loudest = levels.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let assessment = &summary["assessments"][index]["result"];
        assert_eq!(assessment["measured"]["value_si"].as_f64(), Some(loudest));
        // 1 Pa on the walls is 91 dB, so a limit of 60 dB fails.
        assert_eq!(assessment["status"], "failed");
        middle.push(levels[1]);
    }
    assert_ne!(middle[0], middle[1]);

    let single = project(&source(
        "[70]",
        &format!(
            "    output here = interpolate(level({pressure}), at = {})\n",
            points[0].1
        ),
    ));
    let summary = run_summary(&single, "response");
    let here = over_frequency(&single, &summary, "here")[0];
    assert!((here - middle[0]).abs() < 1.0e-6, "{here} {}", middle[0]);
}

fn study(analysis: &str, outputs: &str) -> String {
    format!(
        "{MODEL}\nstudy response {{\n    geometry = geometry.part\n    mesh = mesh.volume\n    model = model.cavity\n    analysis sound {{ {analysis} }}\n{outputs}\n}}\n"
    )
}

const MATERIALS: &str = r#"material fluid = {
    mass_density = 1.2 kg/m^3
    acoustic = {
        speed_of_sound = 343 m/s
        damping_ratio = 0.0
    }
}
"#;

const MODEL: &str = r#"
import { makePart } from "./makePart.m"
import { fluid } from "./materials.module"
geometry part {
    generated by makePart { arguments {} }
    region body : solid {
        select result
        expect exactly_one
    }
    region surface : face {
        select result
        expect one_or_more
    }
}
mesh volume on geometry.part {
    tetrahedra {
        order = quadratic
        target_size = 0.25 m
        maximum_deviation = 0.02 m
    }
}
model cavity {
    assign material.fluid to geometry.part.region.body
    signal pulse : pressure over time {
        samples = [
            { at = 0 s, value = 0 Pa },
            { at = 0.5 ms, value = 1 Pa },
            { at = 1 ms, value = 0 Pa },
            { at = 10 ms, value = 0 Pa },
        ]
        interpolation = linear
        extrapolation = reject
    }
    constraint drive {
        acoustic.pressure { target = geometry.part.region.surface; value = signal.pulse }
    }
}
"#;
