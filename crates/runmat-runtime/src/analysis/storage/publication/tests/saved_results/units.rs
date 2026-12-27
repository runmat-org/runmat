//! The units of outputs, which the saved study of a run determines and its record does not.
use super::*;
use crate::builtins::{
    common::test_support::builtin_arguments,
    fea::{fea_field_builtin, fea_results_builtin},
};
use futures::executor::block_on;
use runmat_analysis_core::{AnalysisFieldLayout, FieldLocation, ObservationQuantity};
use runmat_value::Value as ScriptValue;

fn study(name: &str) -> Study {
    studies()
        .into_iter()
        .find(|study| study.name == name)
        .unwrap_or_else(|| panic!("no saved study `{name}`"))
}

/// The unit a script reads from `fea.field(fea.results(run_id), <output>)`.
fn script_unit(run_id: &str, output: &str) -> Result<String, String> {
    let text = |text: &str| ScriptValue::String(text.into());
    let read = async {
        let results = fea_results_builtin(builtin_arguments(vec![
            text(run_id),
            text("IncludeFieldValues"),
            ScriptValue::Bool(true),
        ]))
        .await?;
        let selector = crate::call_builtin_async("fea.OutputField.named", &[text(output)])
            .await?
            .value()
            .clone();
        fea_field_builtin(builtin_arguments(vec![results, selector])).await
    };
    let field = block_on(read).map_err(|error| error.message().to_string())?;
    let ScriptValue::Object(field) = field else {
        panic!("fea.field returns an object");
    };
    match field.properties().get("unit") {
        Some(ScriptValue::String(unit)) => Ok(unit.display().to_string()),
        other => panic!("unit of {output}: {other:?}"),
    }
}

/// The unit of a reduced temperature stored under `field_id` in the run `run_id`.
fn reduced_unit(run_id: &str, field_id: &str) -> Result<Option<String>, String> {
    let layout =
        AnalysisFieldLayout::scalar(ObservationQuantity::Temperature, FieldLocation::Global);
    let field = AnalysisField::host_f64(field_id, layout, vec![1], vec![300.0]);
    let mut descriptor = crate::analysis::AnalysisFieldDescriptor::from_field(&field);
    assert_eq!(descriptor.unit, None, "the field alone states no unit");
    state_output_units(run_id, [&mut descriptor])?;
    Ok(descriptor.unit)
}

#[test]
fn an_output_of_a_saved_run_has_the_unit_its_study_gives_it() {
    let _guard = tests::analysis_test_guard();
    let sweep = study("acoustic");
    with_copy(&sweep, |_, _| {
        let run_id = &sweep.shown[0].0;
        assert_eq!(script_unit(run_id, "transmission_loss").unwrap(), "dB");
        assert_eq!(script_unit(run_id, "pressure").unwrap(), "Pa");
    });
    let channel = study("heated-channel");
    with_copy(&channel, |_, _| {
        let run_id = &channel.shown[0].0;
        assert_eq!(
            reduced_unit(run_id, "outlet_max").unwrap().as_deref(),
            Some("K")
        );
        // The study defines no such output, whatever the name says.
        assert_eq!(reduced_unit(run_id, "mean_temperature").unwrap(), None);
    });
}

#[test]
fn a_run_without_its_study_opens_and_shows_no_unit_for_a_reduced_output() {
    let _guard = tests::analysis_test_guard();
    let sweep = study("acoustic");
    with_copy(&sweep, |root, _| {
        let run_id = &sweep.shown[0].0;
        for (_, manifest, _) in manifests(root) {
            fs::remove_file(manifest).unwrap();
        }
        assert_eq!(script_unit(run_id, "transmission_loss").unwrap(), "");
        assert_eq!(script_unit(run_id, "pressure").unwrap(), "Pa");
    });
}

/// A damaged study is an error where a unit is read from it. A field whose own record gives its
/// unit does not read the study.
#[test]
fn a_study_file_cut_short_is_an_error_only_where_a_unit_needs_it() {
    let _guard = tests::analysis_test_guard();
    let sweep = study("acoustic");
    with_copy(&sweep, |root, _| {
        let run_id = &sweep.shown[0].0;
        for (_, manifest, _) in manifests(root) {
            let bytes = fs::read(&manifest).unwrap();
            fs::write(manifest, &bytes[..bytes.len() / 2]).unwrap();
        }
        let error = script_unit(run_id, "transmission_loss").unwrap_err();
        assert!(error.contains("the saved study of a run"), "{error}");
        assert_eq!(script_unit(run_id, "pressure").unwrap(), "Pa");
    });
}

/// The in-memory store keeps the descriptor and the manifest of a study together.
#[test]
fn a_study_kept_in_memory_gives_the_same_units() {
    let _guard = tests::analysis_test_guard();
    let channel = study("heated-channel");
    with_copy(&channel, |root, _| {
        let run_id = &channel.shown[0].0;
        let (_, _, manifest) = manifests(root).pop().unwrap();
        let store = InMemoryAnalysisArtifactStore::new();
        assert!(store.load_run_outputs(run_id).unwrap().is_none());
        let identity = Digest::sha256(b"publication");
        let saved = serde_json::to_vec(&(Value::Null, manifest)).unwrap();
        store.publications.write().unwrap().insert(identity, saved);
        store
            .publication_runs
            .write()
            .unwrap()
            .insert(run_id.clone(), identity);
        let outputs = store.load_run_outputs(run_id).unwrap().unwrap();
        assert_eq!(outputs.unit("outlet_max").as_deref(), Some("K"));
        assert_eq!(outputs.unit("another"), None);
    });
}
