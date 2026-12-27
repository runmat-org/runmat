//! What `runmat check` and `runmat run` say about loads that jump often, or that rise far between
//! two time steps.
use super::*;
use std::io::{BufRead, BufReader};
use std::process::Stdio;

const ADDS_STEPS: &str = "fea.admission.load_adds_time_steps";
const PEAK_MISSED: &str = "fea.admission.load_peak_missed";

/// A bar heated inside by the samples `source`, for 10 s in steps of `time_step`.
fn heated(source: &str, time_step: &str) -> String {
    let model = format!(
        "{HOT}
    signal source : heat_generation_density over time {{ {source} }}
    excitation heater {{ heat_generation {{ target = geometry.bar.region.body; signal = signal.source }} }}
    load insulated {{ thermal.heat_flux {{ target = geometry.bar.region.end_b; value = 0 W/m^2 }} }}
    load_case heated {{ include excitation.heater }}"
    );
    let study = warm_up("", "").replace("time_step = 1 s", &format!("time_step = {time_step}"));
    bar(&model, &study)
}

/// Straight lines between `points`, given in seconds and W/m³.
fn lines(points: &[(f64, f64)]) -> String {
    let samples = points
        .iter()
        .map(|(time, value)| format!("{{ at = {time} s, value = {value} W/m^3 }}"))
        .collect::<Vec<_>>();
    sampled(&samples.join(", "), "")
}

/// The notices about loads in a printed check or result, as code and text.
fn notices(payload: &Value) -> Vec<(String, String)> {
    payload["diagnostics"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|entry| {
            [ADDS_STEPS, PEAK_MISSED].contains(&entry["code"].as_str().unwrap_or_default())
        })
        .map(|entry| {
            // The check writes `Warning` and a result `warning`.
            let severity = entry["severity"].as_str().unwrap();
            assert!(severity.eq_ignore_ascii_case("warning"), "{entry:#}");
            let text = |key: &str| entry[key].as_str().unwrap().to_owned();
            (text("code"), text("message"))
        })
        .collect()
}

/// The notices of `source`, which the check, the run and the saved result give alike. The text of
/// a run has each once, on the error stream; its `--json` output has them with the result.
fn said(source: &str) -> Vec<(String, String)> {
    let checked = checked(source);
    let (temp, project) = project(source, "");
    let run = runmat(&temp, &project, &["run", "study.fea"]);
    let stdout = String::from_utf8_lossy(&run.stdout);
    let stderr = String::from_utf8_lossy(&run.stderr);
    assert!(run.status.success(), "{stdout}\n{stderr}");
    let saved = saved(&temp.path().join("artifacts"));
    for (_, message) in &checked {
        assert_eq!(stderr.matches(message.as_str()).count(), 1, "{stderr}");
        assert!(!stdout.contains(message.as_str()), "{stdout}");
    }
    assert_eq!(saved, checked);

    let (success, stdout, stderr) = command("run", source);
    assert!(success, "{stdout}\n{stderr}");
    let payload: Value = serde_json::from_str(stdout.trim()).unwrap();
    let printed = match payload["cases"].as_array() {
        Some(cases) => cases
            .iter()
            .flat_map(|case| notices(&case["result"]))
            .collect(),
        None => notices(&payload),
    };
    assert_eq!(printed, checked);
    checked
}

/// The notices in the manifests of the results saved below `folder`.
fn saved(folder: &Path) -> Vec<(String, String)> {
    let mut found = Vec::new();
    let mut manifests = 0;
    for entry in fs::read_dir(folder.join("publications")).unwrap() {
        let manifest = entry.unwrap().path().join("manifest.json");
        if manifest.is_file() {
            manifests += 1;
            let manifest: Value = serde_json::from_slice(&fs::read(manifest).unwrap()).unwrap();
            collect(&manifest, &mut found);
        }
    }
    assert!(manifests > 0, "no saved result in {}", folder.display());
    found
}

fn collect(value: &Value, found: &mut Vec<(String, String)>) {
    found.extend(notices(value));
    match value {
        Value::Object(fields) => fields.values().for_each(|field| collect(field, found)),
        Value::Array(items) => items.iter().for_each(|item| collect(item, found)),
        _ => {}
    }
}

fn checked(source: &str) -> Vec<(String, String)> {
    let (success, stdout, stderr) = command("check", source);
    assert!(success, "{stdout}\n{stderr}");
    notices(&serde_json::from_str(stdout.trim()).unwrap())
}

fn missed(message: &str) -> Vec<(String, String)> {
    vec![(PEAK_MISSED.into(), message.into())]
}

#[test]
fn a_pulse_between_two_steps_is_named_until_the_steps_include_it() {
    let pulse = lines(&[
        (0.0, 0.0),
        (4.4, 0.0),
        (4.5, 5.4e5),
        (4.6, 0.0),
        (20.0, 0.0),
    ]);
    let expected = missed(
        "Load `heater` reaches 540000 W/m^3 at 4.5 s, but the chosen time steps miss it: the \
         largest value they use is 0 W/m^3. Use a time step of 0.1 s or less to include it.",
    );
    assert_eq!(said(&heated(&pulse, "1 s")), expected);
    assert_eq!(said(&heated(&pulse, "0.1 s")), []);
}

#[test]
fn a_pulse_on_a_level_is_named() {
    let pulse = lines(&[
        (0.0, 5.4e5),
        (4.4, 5.4e5),
        (4.5, 1.08e6),
        (4.6, 5.4e5),
        (20.0, 5.4e5),
    ]);
    let expected = missed(
        "Load `heater` reaches 1080000 W/m^3 at 4.5 s, but the chosen time steps miss it: the \
         largest value they use is 540000 W/m^3. Use a time step of 0.1 s or less to include it.",
    );
    assert_eq!(said(&heated(&pulse, "1 s")), expected);
}

#[test]
fn of_a_pulse_up_and_a_deeper_one_down_the_deeper_one_is_named() {
    let pulses = lines(&[
        (0.0, 0.0),
        (2.4, 0.0),
        (2.5, 5.4e5),
        (2.6, 0.0),
        (4.4, 0.0),
        (4.5, -6.0e5),
        (4.6, 0.0),
        (20.0, 0.0),
    ]);
    let expected = missed(
        "Load `heater` reaches -600000 W/m^3 at 4.5 s, but the chosen time steps miss it: the \
         smallest value they use is 0 W/m^3. Use a time step of 0.1 s or less to include it.",
    );
    assert_eq!(said(&heated(&pulses, "1 s")), expected);
}

#[test]
fn a_noisy_record_and_a_slow_curve_have_no_notice() {
    let mut state = 0x2545_F491_4F6C_DD1D_u64;
    let record = (0..10_000)
        .map(|index| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let noise = (state >> 11) as f64 / (1u64 << 52) as f64 - 1.0;
            (f64::from(index) * 0.001_1, (5.4e5 * noise).round())
        })
        .collect::<Vec<_>>();
    let slow = (0..=40)
        .map(|index| {
            let time = f64::from(index) * 0.5;
            (
                time,
                (5.4e5 * (time / 10.0 * std::f64::consts::PI).sin()).round(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(said(&heated(&lines(&record), "1 s")), []);
    assert_eq!(checked(&heated(&lines(&record), "0.5 s")), []);
    assert_eq!(said(&heated(&lines(&slow), "2.5 s")), []);
}

/// A heat source that switches between two levels at each of `times`.
fn switching(times: &[f64]) -> String {
    let samples = [0.0]
        .iter()
        .chain(times)
        .enumerate()
        .map(|(index, time)| {
            let value = if index % 2 == 0 { 5.4e5 } else { 1.0e5 };
            format!("{{ at = {time} s, value = {value} W/m^3 }}")
        })
        .chain([String::from("{ at = 20 s, value = 0 W/m^3 }")])
        .collect::<Vec<_>>();
    format!(
        "samples = [{}]; interpolation = left_endpoint; extrapolation = reject",
        samples.join(", ")
    )
}

#[test]
fn only_jumps_that_add_steps_count() {
    // None of these times is a whole second, where the run has a step anyway.
    let between = |count: u32| {
        (0..count)
            .map(|index| f64::from(10 + 16 * index) / 100.0)
            .collect::<Vec<_>>()
    };
    let with_whole_seconds = |count: u32| {
        let mut times = between(count);
        times.extend((1..10).map(f64::from));
        times.sort_by(f64::total_cmp);
        times
    };
    assert_eq!(
        said(&heated(&switching(&with_whole_seconds(51)), "1 s")),
        [(
            ADDS_STEPS.to_owned(),
            "Load `heater` changes suddenly 51 times. The run adds a time step at each change, \
             so it can take much longer and use more memory and disk space."
                .to_owned()
        )]
    );
    assert_eq!(
        checked(&heated(&switching(&with_whole_seconds(50)), "1 s")),
        []
    );
}

#[test]
fn a_force_pulse_is_named_in_the_units_of_the_study() {
    // The first time in the study, its start, is in seconds.
    let pulsed = bar(&force_pulse(AT_REST), &push("", ""));
    assert_eq!(
        said(&pulsed),
        missed(
            "Load `hammer` reaches 500 N at 0.0003 s, but the chosen time steps miss it: the \
             largest value they use is 0 N. Use a time step of 2e-5 s or less to include it."
        )
    );
}

/// `model` with a hammer blow of 500 N from 0.28 ms to 0.32 ms on the free end.
fn force_pulse(model: &str) -> String {
    format!(
        "{model}
    signal hammer : force over time {{
        samples = [
            {{ at = 0 ms, value = 0 N }}, {{ at = 0.28 ms, value = 0 N }},
            {{ at = 0.3 ms, value = 500 N }}, {{ at = 0.32 ms, value = 0 N }},
            {{ at = 2 ms, value = 0 N }},
        ]
        interpolation = linear
        extrapolation = reject
    }}
    excitation hammer {{
        force {{ target = geometry.bar.region.end_b; signal = signal.hammer; direction = global([0, -1, 0]) }}
    }}
    load_case struck {{ include excitation.hammer }}"
    )
}

#[test]
fn a_current_pulse_is_named() {
    let pulse =
        "{ at = 0 s, value = 0 A }, { at = 4.4 s, value = 0 A }, { at = 4.5 s, value = 18000 A }, \
                 { at = 4.6 s, value = 0 A }, { at = 20 s, value = 0 A }";
    let study = warm_up("", "").replace("thermal transient", ELECTROTHERMAL);
    assert_eq!(
        said(&bar(&format!("{HOT}{}", current(pulse)), &study)),
        missed(
            "Load `supply` reaches 18000 A at 4.5 s, but the chosen time steps miss it: the \
             largest value they use is 0 A. Use a time step of 0.1 s or less to include it."
        )
    );
}

#[test]
fn a_run_names_the_jumps_before_it_solves() {
    let times = (0..51)
        .map(|index| f64::from(10 + 16 * index) / 100.0)
        .collect::<Vec<_>>();
    let (temp, project) = project(&heated(&switching(&times), "1 s"), "");
    let mut run = runmat_command(&temp, &project, &["run", "study.fea"])
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .expect("run runmat");
    let mut lines = BufReader::new(run.stderr.take().unwrap()).lines();
    let named = lines
        .by_ref()
        .map(Result::unwrap)
        .any(|line| line.contains("changes suddenly 51 times"));
    assert!(named);
    assert!(run.try_wait().unwrap().is_none());
    assert!(!temp.path().join("artifacts/publications").exists());
    // Read to the end, so that the run never waits for its reader.
    lines.for_each(drop);
    assert!(run.wait().unwrap().success());
}

#[test]
fn a_sweep_names_a_load_once() {
    let pulse = lines(&[
        (0.0, 0.0),
        (4.4, 0.0),
        (4.5, 5.4e5),
        (4.6, 0.0),
        (20.0, 0.0),
    ]);
    let source = heated(&pulse, "1 s")
        .replace(
            "model bar {",
            "model bar {
    input film : heat_transfer_coefficient { default = 35 W/m^2/K }
    load air { thermal.convection { target = geometry.bar.region.end_a; ambient_temperature = 300 K; coefficient = input.film } }",
        )
        .replace(
            "study bar {",
            "study bar {
    input film : heat_transfer_coefficient { default = 35 W/m^2/K }",
        )
        .replace("model = model.bar", "model = model.bar(film = input.film)")
        + "
sweep cooling over study.bar {
    axis film { still = 10 W/m^2/K; fan = 100 W/m^2/K }
}
";
    // The file has a study and a sweep; each names the load once.
    let checked = checked(&source);
    assert_eq!(checked.len(), 2, "{checked:?}");
    let run = ["run", "study.fea", "--sweep", "cooling", "--json"];
    let (success, stdout, stderr) = in_project(&source, "", &run);
    assert!(success, "{stdout}\n{stderr}");
    let payload: Value = serde_json::from_str(stdout.trim()).unwrap();
    for case in payload["cases"].as_array().unwrap() {
        assert_eq!(notices(&case["result"]), checked[..1], "{case:#}");
    }
    assert_eq!(stderr.matches("the chosen time steps miss it").count(), 1);
}
