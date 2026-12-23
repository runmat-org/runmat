use super::*;

async fn with_text_output(
    runtime: Option<crate::context::RuntimeContext>,
    args: Vec<Value>,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::with_text_output(
        runtime,
        crate::execution::RootedValues::new(args)
            .map_err(|error| error.into_runtime_error())?
            .into(),
    )
    .await
}
use futures::executor::block_on;

#[test]
fn text_runner_accepts_known_options_and_rejects_unknown_or_incomplete_pairs() {
    // Dynamic callers may bypass static inference. Reject two outputs
    // before processing constructor parameters or allocating a runner.
    let requested = crate::output_count::push_output_count(Some(2)).unwrap();
    let extra = block_on(with_text_output(None, vec![Value::string("OutputDetail")])).unwrap_err();
    let too_many_results =
        block_on(super::run(None, Value::Num(0.0), Value::Num(0.0))).unwrap_err();
    drop(requested);
    assert_eq!(
        extra.identifier(),
        Some("RunMat:Testing:TooManyRunnerOutputs")
    );
    assert_eq!(
        too_many_results.identifier(),
        Some("RunMat:Testing:TooManyRunOutputs")
    );

    let odd = futures::executor::block_on(with_text_output(
        None,
        vec![Value::String("OutputDetail".into())],
    ))
    .unwrap_err();
    assert_eq!(odd.identifier(), Some("RunMat:Testing:InvalidRunner"));

    let invalid = futures::executor::block_on(with_text_output(
        None,
        vec![
            Value::String("UnknownOption".into()),
            Value::String("Verbose".into()),
        ],
    ))
    .unwrap_err();
    assert_eq!(
        invalid.identifier(),
        Some("RunMat:Testing:UnsupportedRunnerOption")
    );
    let options = crate::call::BuiltinArguments::from_borrowed(
        &[
            Value::string("OutputDetail"),
            Value::string("Terse"),
            Value::string("LoggingLevel"),
            Value::Int(runmat_value::IntValue::U64(4)),
        ],
        None,
    )
    .unwrap();
    assert_eq!(
        parse_text_options(None, &options).unwrap(),
        RunnerTextOutput {
            progress: TestVerbosity::Terse,
            diagnostics: TestVerbosity::Terse,
            logging: TestVerbosity::Verbose,
        }
    );
}

#[test]
fn add_plugin_updates_the_public_cell_shape() {
    let runner = block_on(with_text_output(None, Vec::new())).unwrap();
    let unsupported = Value::Object(runmat_value::ObjectInstance::new(
        runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.owned(),
    ));
    let denied = add_plugin(None, runner.value().clone(), unsupported).unwrap_err();
    assert_eq!(
        denied.identifier(),
        Some("RunMat:Testing:UnsupportedRunnerPlugin")
    );

    let plugin = block_on(super::xml_plugin_for_junit(
        None,
        crate::call::BuiltinArguments::from_borrowed(&[Value::string("results.xml")], None)
            .unwrap(),
    ))
    .unwrap();
    let result = add_plugin(None, runner.value().clone(), plugin.value().clone()).unwrap();
    assert!(matches!(result, Value::OutputList(values) if values.is_empty()));
    let plugins = block_on(crate::object::resolve::load_member(
        runner.value().clone(),
        "Plugins".into(),
        false,
        None,
    ))
    .unwrap();
    let Value::Cell(plugins) = plugins.value() else {
        panic!("runner.Plugins should be a cell array");
    };
    assert_eq!(plugins.shape, [1, 1]);
    assert_eq!(plugins.rows, 1);
    assert_eq!(plugins.cols, 1);
    assert_eq!(plugins.data().len(), 1);
    assert_eq!(plugins.data()[0], *plugin.value());
}
