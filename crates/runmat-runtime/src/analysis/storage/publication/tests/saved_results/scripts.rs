//! `fea.results` in a script, on every saved study.
use super::*;
use crate::builtins::{
    common::test_support::builtin_arguments,
    fea::{fea_field_builtin, fea_results_builtin},
};
use futures::executor::block_on;
use runmat_value::Value;

fn results(run_id: &str, options: &[Value]) -> Value {
    let mut args = vec![Value::String(run_id.into())];
    args.extend_from_slice(options);
    block_on(fea_results_builtin(builtin_arguments(args)))
        .unwrap_or_else(|error| panic!("{run_id}: {}", error.message()))
}

#[test]
fn a_script_reads_the_results_of_every_study_kind() {
    let _guard = tests::analysis_test_guard();
    let mut sweeps = 0;
    for study in studies() {
        with_copy(&study, |_, store| {
            for (run_id, _) in &study.shown {
                let every_value = [
                    Value::String("IncludeFieldValues".into()),
                    Value::Bool(true),
                    Value::String("IncludeTransientResults".into()),
                    Value::Bool(true),
                ];
                for options in [&[][..], &every_value[..]] {
                    let Value::Object(object) = results(run_id, options) else {
                        panic!("{}: fea.results returns an object", study.name);
                    };
                    assert_eq!(
                        object.properties().get("run_id"),
                        Some(&Value::String(run_id.as_str().into()))
                    );
                }
                let shown = results(run_id, &every_value);
                let fields = analysis_results_by_run_id_op(run_id, full_query(), context())
                    .unwrap()
                    .data
                    .fields;
                // Authored outputs have plain names; solver fields have dotted ones.
                for field in fields.iter().filter(|field| !field.field_id.contains('.')) {
                    let selector = block_on(crate::call_builtin_async(
                        "fea.OutputField.named",
                        &[Value::String(field.field_id.as_str().into())],
                    ))
                    .unwrap()
                    .value()
                    .clone();
                    let read = block_on(fea_field_builtin(builtin_arguments(vec![
                        shown.clone(),
                        selector,
                    ])));
                    if let Err(error) = read {
                        panic!("{} {}: {}", study.name, field.field_id, error.message());
                    }
                }
                sweeps += usize::from(store.load_run_metadata(run_id).unwrap().is_none());
            }
        });
    }
    println!("{sweeps} frequency sweeps read");
    assert!(sweeps > 0, "no frequency sweep among the saved studies");
}
