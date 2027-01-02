use futures::executor::block_on;
use runmat_builtins::{builtin_catalog_entry_by_name, infer_catalog_call};
use runmat_types::{CallRequest, LiteralContext, OutputSelection, RequestedOutputCount};
use runmat_value::{CharArray, ComplexTensor, StringArray, Value};

fn reject(name: &str, args: &[Value], max_outputs: usize, code: &str, id: Option<&str>) {
    let entry = builtin_catalog_entry_by_name(name).unwrap();
    let runtime = crate::user_functions::test_support::exact_fixture_runtime();
    for outputs in 0..=max_outputs {
        let request = CallRequest {
            arguments: args.iter().map(crate::value_fact::value_fact).collect(),
            literals: LiteralContext::default(),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(outputs)),
        };
        let inferred = infer_catalog_call(entry, &request);
        assert!(
            inferred.diagnostics.iter().any(|d| d.code == code),
            "{name} {args:?} -> {outputs}: {:?}",
            inferred.diagnostics
        );
        let actual = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &runtime, name, args, outputs,
        ));
        let error = actual
            .err()
            .unwrap_or_else(|| panic!("{name} accepted {args:?} -> {outputs}"));
        if let Some(expected) = id {
            assert_eq!(
                error.identifier(),
                Some(expected),
                "{name} {args:?} -> {outputs}"
            );
        }
    }
}

#[test]
fn complex_empties_are_neither_device_reset_nor_default_tolerance() {
    for shape in [vec![0, 0], vec![1, 0], vec![0, 1]] {
        let empty = Value::ComplexTensor(ComplexTensor::new(vec![], shape).unwrap());
        reject(
            "gpuDevice",
            std::slice::from_ref(&empty),
            1,
            "RM.GPU_DEVICE.UNSUPPORTED_ARGUMENT",
            runmat_builtins::GPU_DEVICE_ERROR_UNSUPPORTED_ARGUMENT.identifier,
        );
        let mut args = vec![
            Value::FunctionHandle("sin".into()),
            Value::Num(0.),
            Value::Num(1.),
            empty,
        ];
        for n in 4..=8 {
            args.resize(n, Value::Num(0.));
            reject(
                "quad",
                &args,
                2,
                "RM-CATALOG-QUAD-SCALAR",
                runmat_builtins::QUAD_ERROR_INVALID_ARGUMENT.identifier,
            );
        }
    }
}

#[test]
fn exception_text_requires_one_row_or_a_string_scalar() {
    let mut invalid = vec![Value::CharArray(
        CharArray::from_unicode_scalars(vec![], 0, 1).unwrap(),
    )];
    for shape in [vec![0, 0], vec![0, 1], vec![1, 0]] {
        invalid.push(Value::StringArray(StringArray::new(vec![], shape).unwrap()));
    }
    for n in 2..=5 {
        let mut args = vec![
            Value::from("RunMat:test:message"),
            Value::from(format!("message{}", " %s".repeat(n - 2)).as_str()),
        ];
        args.resize(n, Value::from("text"));
        for index in 0..2 {
            for value in &invalid {
                let mut bad = args.clone();
                bad[index] = value.clone();
                reject(
                    "MException",
                    &bad,
                    1,
                    "RM.MEXCEPTION.CONSTRUCTOR_INPUT",
                    runmat_builtins::MEXCEPTION_CONSTRUCTOR_INPUT_ERROR.identifier,
                );
            }
        }
    }
}

#[test]
fn empty_character_matrix_cannot_supply_datetime_format_or_locale() {
    let date = block_on(crate::call_builtin_sequence_async_with_outputs(
        "datetime",
        &[Value::Num(2024.), Value::Num(1.), Value::Num(2.)],
        1,
    ))
    .unwrap();
    let full = [
        date.value().iter().next().unwrap().clone(),
        Value::from("yyyy-MM-dd"),
        Value::from("en_US"),
    ];
    for n in 2..=3 {
        block_on(crate::call_builtin_sequence_async_with_outputs(
            "cellstr",
            &full[..n],
            1,
        ))
        .unwrap();
        for index in 1..n {
            let mut args = full[..n].to_vec();
            args[index] = Value::CharArray(CharArray::from_unicode_scalars(vec![], 0, 0).unwrap());
            reject("cellstr", &args, 1, "RM-CATALOG-CELLSTR-FORMAT", None);
        }
    }
}

#[test]
fn empty_character_row_cannot_name_a_directory() {
    let _lock = runmat_filesystem::provider_override_lock();
    reject(
        "cd",
        &[Value::CharArray(CharArray::new_row(""))],
        1,
        "RM-CATALOG-CD-PATH",
        Some("RunMat:cd:EmptyFolder"),
    );
}
