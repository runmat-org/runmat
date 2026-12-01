use super::*;
use crate::builtins::common::test_support;
use crate::make_cell;
use runmat_value::{ComplexTensor, IntValue, StringArray, SymbolicExpr, Tensor};

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn disp_preserves_rank_zero_scalar_and_rank_one_row_display() {
    let _outputs = crate::output_count::push_output_count(Some(0)).expect("output-count scope");
    let cases = [
        (
            Value::Tensor(Tensor::new(vec![7.0], Vec::new()).unwrap()),
            "     7\n",
        ),
        (
            Value::Tensor(Tensor::new(vec![7.0, 8.0], vec![2]).unwrap()),
            "     7     8\n",
        ),
        (
            Value::ComplexTensor(ComplexTensor::new(vec![(1.0, 2.0)], Vec::new()).unwrap()),
            "1+2i\n",
        ),
        (
            Value::ComplexTensor(
                ComplexTensor::new(vec![(1.0, 2.0), (3.0, 4.0)], vec![2]).unwrap(),
            ),
            "  1+2i    3+4i\n",
        ),
    ];
    for (value, expected) in cases {
        crate::console::reset_thread_buffer();
        futures::executor::block_on(disp_builtin(
            value,
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("display exact-rank tensor");
        let entries = crate::console::take_thread_buffer();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].text, expected);
    }
}

#[test]
fn disp_descriptor_signatures_cover_core_forms() {
    let labels: Vec<&str> = DISP_DESCRIPTOR
        .signatures
        .iter()
        .map(|sig| sig.label)
        .collect();
    assert!(labels.contains(&"disp(X)"));
    assert!(DISP_DESCRIPTOR.signatures[0].outputs.is_empty());
}

#[test]
fn disp_rejects_outputs_and_prints_nothing_for_empty_builtin_values() {
    let _outputs = crate::output_count::push_output_count(Some(1)).expect("output-count scope");
    let err = futures::executor::block_on(disp_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:disp:TooManyOutputs"));
    drop(_outputs);
    crate::console::reset_thread_buffer();
    futures::executor::block_on(disp_builtin(
        Value::Tensor(Tensor::zeros(vec![0, 0])),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap();
    assert!(crate::console::take_thread_buffer().is_empty());
    for value in [
        Value::ComplexTensor(ComplexTensor::new(Vec::new(), vec![0, 0]).unwrap()),
        Value::StringArray(StringArray::new(Vec::new(), vec![0, 1, 2]).unwrap()),
    ] {
        crate::console::reset_thread_buffer();
        futures::executor::block_on(disp_builtin(
            value,
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .unwrap();
        assert!(crate::console::take_thread_buffer().is_empty());
    }
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn string_scalar_without_quotes() {
    let lines = format_for_disp(&Value::String("Simulation complete.".into()));
    assert_eq!(lines, vec!["Simulation complete.".to_string()]);
    let text = Value::string("<b>User text</b>");
    let captured = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
        None,
        text,
        test_support::builtin_arguments(vec![Value::string("SuppressMarkup"), Value::Bool(true)]),
    ))
    .unwrap();
    assert_eq!(captured, Value::string("<b>User text</b>\n"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[cfg_attr(not(target_arch = "wasm32"), test)]
fn formatted_display_text_flags_accept_numeric_zero_and_one() {
    let render = |flag: Value| {
        futures::executor::block_on(formatted_text::formatted_display_text_builtin(
            None,
            Value::Bool(true),
            test_support::builtin_arguments(vec![
                Value::string("UseTrueFalseForLogical"),
                flag.clone(),
                Value::string("SuppressMarkup"),
                flag,
            ]),
        ))
    };
    let words = render(Value::Bool(true)).unwrap();
    let digits = render(Value::Bool(false)).unwrap();
    assert_ne!(words, digits);
    assert_eq!(render(Value::Num(1.0)).unwrap(), words);
    assert_eq!(render(Value::Num(0.0)).unwrap(), digits);
    assert_eq!(render(Value::Int(IntValue::U8(1))).unwrap(), words);
    assert_eq!(
        render(Value::Tensor(Tensor::new(vec![0.0], vec![1, 1]).unwrap())).unwrap(),
        digits
    );
    for invalid in [
        Value::Num(2.0),
        Value::Num(f64::NAN),
        Value::Tensor(Tensor::new(vec![0.0, 1.0], vec![1, 2]).unwrap()),
        Value::string("true"),
    ] {
        assert!(render(invalid).is_err());
    }
}

#[test]
fn formatted_display_text_scopes_all_options_and_does_not_emit_console_output() {
    use runmat_value::{select_display_format_owner, DisplayFormatOwner};
    let owner = DisplayFormatOwner::new(FormatMode::Long);
    let _scope = select_display_format_owner(&owner);
    let table = crate::builtins::table::table_from_columns(
        vec!["Amount".into(), "Enabled".into()],
        vec![Value::Num(12.5), Value::Bool(true)],
    )
    .unwrap();
    let capture = |runtime: Option<RuntimeContext>, suppress, spacing: &str| {
        let managed = runtime.is_some();
        let result = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
            runtime,
            table.clone(),
            test_support::builtin_arguments(vec![
                Value::string("NumericFormat"),
                Value::string("bank"),
                Value::string("LineSpacing"),
                Value::string(spacing),
                Value::string("SuppressMarkup"),
                Value::Bool(suppress),
                Value::string("UseTrueFalseforLogical"),
                Value::Bool(true),
            ]),
        ))
        .unwrap();
        let Value::String(text) = result else {
            panic!("expected a string scalar")
        };
        assert_eq!(text.has_retained_claim(), managed);
        text.as_str().unwrap().to_owned()
    };
    crate::console::reset_thread_buffer();
    let rich = capture(None, false, "loose");
    let plain = capture(None, true, "compact");
    let (runtime, ledger) = managed_display_context(16_384);
    assert_eq!(capture(Some(runtime.clone()), false, "loose"), rich);
    assert_eq!(capture(Some(runtime.clone()), true, "compact"), plain);
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert!(rich.contains("<strong>Amount</strong>"), "{rich}");
    assert!(rich.contains("\n\n"), "{rich}");
    assert!(!plain.contains("<strong>"), "{plain}");
    assert!(!plain.contains("\n\n"), "{plain}");
    assert!(plain.contains("12.50") && plain.contains("true"), "{plain}");
    assert_eq!(get_display_format(), FormatMode::Long);
    assert_eq!(get_display_presentation().spacing, DisplaySpacing::Compact);
    assert!(crate::console::take_thread_buffer().is_empty());

    let matrix = Value::Tensor(Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).unwrap());
    for value in [
        matrix,
        Value::LogicalArray(LogicalArray::new(vec![1, 0], vec![1, 2]).unwrap()),
        Value::string("line α\r\nline 🙂\n\n"),
        Value::Tensor(Tensor::zeros(vec![0, 0])),
    ] {
        let capture = |runtime| {
            futures::executor::block_on(formatted_text::formatted_display_text_builtin(
                runtime,
                value.clone(),
                test_support::builtin_arguments(vec![]),
            ))
            .unwrap()
        };
        let result = capture(Some(runtime.clone()));
        assert_eq!(result, capture(None));
        let Value::String(text) = &result else {
            panic!("expected captured text")
        };
        let bytes = text.as_str().unwrap().len();
        if bytes != 0 {
            assert!(text.has_retained_claim());
            let physical = runmat_value::Utf8Text::requested_bytes_for_capacity(bytes).unwrap();
            assert_eq!(
                ledger.snapshot().live_claimed_bytes,
                crate::context::host_allocation::HostAllocationPlan::retained_exact_output_bytes(
                    physical as u64,
                    1
                )
                .unwrap()
            );
        }
        drop(result);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    assert!(crate::console::take_thread_buffer().is_empty());
}

pub(super) fn managed_display_context(
    capacity: u64,
) -> (
    crate::context::RuntimeContext,
    crate::context::host_effect::ManagedHostEffectLedger,
) {
    use crate::context::host_effect::ManagedHostEffectLedger;
    use crate::context::{
        ParallelCapability, RuntimeParallelResources, RuntimeParallelService, RuntimeServicePorts,
    };
    struct Managed(ManagedHostEffectLedger);
    impl RuntimeParallelService for Managed {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let state = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(state.free_bytes()),
                epoch: state.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let ledger = ManagedHostEffectLedger::new(capacity);
    let runtime = crate::context::RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(
        RuntimeServicePorts::default().with_parallel(std::rc::Rc::new(Managed(ledger.clone()))),
    );
    (runtime, ledger)
}

#[test]
fn formatted_display_text_admits_exact_scalar_text_and_retires_last_alias() {
    use crate::context::host_allocation::HostAllocationPlan;
    let (runtime, ledger) = managed_display_context(16_384);
    let owner = runmat_value::DisplayFormatOwner::new(FormatMode::Long);
    let _style = runmat_value::select_display_format_owner(&owner);
    crate::console::reset_thread_buffer();
    let cases = [
        (Value::string("é🙂"), false, "é🙂\n"),
        (Value::string(""), false, "\n"),
        (Value::string("one\r\n"), false, "one\n"),
        (
            Value::string("<b>User text</b>"),
            false,
            "<b>User text</b>\n",
        ),
        (
            Value::String(runmat_value::StringElement::Missing),
            false,
            "<missing>\n",
        ),
        (Value::Bool(true), false, "1\n"),
        (Value::Bool(false), true, "false\n"),
        (
            Value::LogicalArray(LogicalArray::new(vec![1], vec![1, 1]).unwrap()),
            true,
            "true\n",
        ),
    ];
    for (value, words, expected) in cases {
        let result = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
            Some(runtime.clone()),
            value,
            test_support::builtin_arguments(vec![
                Value::from("UseTrueFalseForLogical"),
                Value::Bool(words),
                Value::from("SuppressMarkup"),
                Value::Bool(true),
            ]),
        ))
        .unwrap();
        assert_eq!(result, Value::string(expected));
        let Value::String(text) = &result else {
            unreachable!();
        };
        assert!(text.has_retained_claim());
        let physical =
            runmat_value::Utf8Text::requested_bytes_for_capacity(expected.len()).unwrap();
        let retained = HostAllocationPlan::retained_exact_output_bytes(physical as u64, 1).unwrap();
        assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
        let alias = result.clone();
        drop(result);
        assert_eq!(ledger.snapshot().live_claimed_bytes, retained);
        drop(alias);
        assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
        assert_eq!(get_display_format(), FormatMode::Long);
    }

    // Exercise the capture owner itself under managed policy. Formatting the
    // completed entries must not run either producer again or disturb the
    // parent presentation and capture stack.
    let authority = CapturedHostAllocation::capture(&runtime).unwrap();
    let (outer, captured) = runtime
        .with_formatted_display_capture(
            DisplayPresentation {
                numeric: FormatMode::Bank,
                ..Default::default()
            },
            &authority,
        )
        .unwrap();
    let calls = std::cell::Cell::new(0);
    let (inner_text, outer_calls) =
        futures::executor::block_on(outer.construct_result_unboxed(|selected| {
            let calls = &calls;
            async move {
                calls.set(calls.get() + 1);
                assert_eq!(get_display_format(), FormatMode::Bank);
                crate::console::record_console_output(ConsoleStream::Stdout, "outer é\n")?;
                disp_builtin(
                    Value::Num(12.5),
                    test_support::builtin_arguments(Vec::new()),
                )
                .await?;
                let inner_authority = CapturedHostAllocation::capture(&selected).unwrap();
                let (inner, captured) = selected.with_formatted_display_capture(
                    DisplayPresentation {
                        numeric: FormatMode::ShortE,
                        ..Default::default()
                    },
                    &inner_authority,
                )?;
                inner
                    .construct_result_unboxed(|_| async {
                        calls.set(calls.get() + 1);
                        assert_eq!(get_display_format(), FormatMode::ShortE);
                        crate::console::record_console_output(ConsoleStream::Stderr, "inner 🙂\n")?;
                        Ok(())
                    })
                    .await?;
                let text =
                    formatted_text::finish_captured_display(&selected, &inner_authority, captured)?;
                assert_eq!(get_display_format(), FormatMode::Bank);
                crate::console::record_console_output(ConsoleStream::Stdout, "outer resume\n")?;
                Ok((text, calls.get()))
            }
        }))
        .unwrap();
    let outer_text =
        formatted_text::finish_captured_display(&runtime, &authority, captured).unwrap();
    assert_eq!(outer_calls, 2);
    assert_eq!(calls.get(), 2);
    assert_eq!(inner_text, Value::string("inner 🙂\n"));
    assert_eq!(outer_text, Value::string("outer é\n12.50\nouter resume\n"));
    assert_eq!(get_display_format(), FormatMode::Long);
    drop((inner_text, outer_text));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    assert!(crate::console::take_thread_buffer().is_empty());
}

#[test]
fn formatted_display_text_scalar_admission_refuses_capacity_cancel_and_unowned_renderers() {
    let (small, ledger) = managed_display_context(1);
    let error = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
        Some(small),
        Value::string("payload"),
        test_support::builtin_arguments(Vec::new()),
    ))
    .err()
    .unwrap();
    assert!(matches!(
        error.gpu_gather_retry,
        crate::GpuGatherRetry::Never
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    let (runtime, ledger) = managed_display_context(16_384);
    let error = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
        Some(runtime.clone()),
        Value::Symbolic(SymbolicExpr::variable("not_a_measured_text_renderer")),
        test_support::builtin_arguments(Vec::new()),
    ))
    .unwrap_err();
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:InsufficientResourceEvidence")
    );
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    let source = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(source.token());
    source.cancel(runmat_execution::CancellationReason::User);
    let error = futures::executor::block_on(formatted_text::formatted_display_text_builtin(
        Some(runtime),
        Value::Bool(true),
        test_support::builtin_arguments(Vec::new()),
    ))
    .err()
    .unwrap();
    assert!(error
        .identifier()
        .is_some_and(|id| id.ends_with("Cancelled")));
    assert!(matches!(
        error.gpu_gather_retry,
        crate::GpuGatherRetry::Never
    ));
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn symbolic_scalar_displays_expression() {
    let lines = format_for_disp(&Value::Symbolic(SymbolicExpr::variable("x")));

    assert_eq!(lines, vec!["x".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn struct_field_string_has_quotes() {
    let mut sv = runmat_value::UnboundedStructValueBuilder::new();
    sv.insert("msg", Value::String("ok".into()));
    let lines = render_value(&Value::Struct(sv.finish()), RenderMode::TopLevel);
    assert_eq!(lines, vec!["    msg: \"ok\"".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn numeric_matrix_right_aligned() {
    let tensor = Tensor::new(vec![1.0, 3.0, 2.0, 4.0], vec![2, 2]).expect("tensor");
    let lines = format_for_disp(&Value::Tensor(tensor));
    assert_eq!(
        lines,
        vec!["     1     2".to_string(), "     3     4".to_string()]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn numeric_tensor_three_dimensional_pages() {
    let tensor = Tensor::new((1..=8).map(|v| v as f64).collect::<Vec<_>>(), vec![2, 2, 2]).unwrap();
    let lines = format_for_disp(&Value::Tensor(tensor));
    assert_eq!(
        lines,
        vec![
            "(:,:,1) =".to_string(),
            "     1     3".to_string(),
            "     2     4".to_string(),
            String::new(),
            "(:,:,2) =".to_string(),
            "     5     7".to_string(),
            "     6     8".to_string()
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn complex_tensor_three_dimensional_pages() {
    let data: Vec<(f64, f64)> = vec![
        (1.0, 0.0),
        (2.0, 0.0),
        (3.0, 0.0),
        (4.0, 0.0),
        (5.0, 0.5),
        (6.0, 0.5),
        (7.0, 0.5),
        (8.0, 0.5),
    ];
    let tensor = ComplexTensor::new(data, vec![2, 2, 2]).unwrap();
    let lines = format_for_disp(&Value::ComplexTensor(tensor));
    assert_eq!(
        lines,
        vec![
            "(:,:,1) =".to_string(),
            "     1       3".to_string(),
            "     2       4".to_string(),
            String::new(),
            "(:,:,2) =".to_string(),
            "5+0.5000i  7+0.5000i".to_string(),
            "6+0.5000i  8+0.5000i".to_string()
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn string_array_left_aligned() {
    let array = StringArray::new(
        vec![
            "alpha".into(),
            "gamma".into(),
            "beta".into(),
            "delta".into(),
        ],
        vec![2, 2],
    )
    .expect("string array");
    let lines = format_for_disp(&Value::StringArray(array));
    assert_eq!(
        lines,
        vec![
            "\"alpha\"  \"beta\"".to_string(),
            "\"gamma\"  \"delta\"".to_string()
        ]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cell_array_summaries() {
    let cell = make_cell(vec![Value::Num(1.0), Value::String("alpha".into())], 1, 2).expect("cell");
    let lines = format_for_disp(&cell);
    assert_eq!(lines, vec!["    {[1]}    {[\"alpha\"]}".to_string()]);
}

/// MATLAB R2026 cell display: every element in braces, four spaces apart;
/// scalars and character rows in full, everything else as size and class.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn cell_elements_display_in_braces() {
    let empty_char = Value::CharArray(runmat_value::CharArray::literal(""));
    let row = Value::CharArray(runmat_value::CharArray::new_row("a"));
    let cell = make_cell(vec![empty_char, row], 1, 2).expect("cell");
    assert_eq!(
        format_for_disp(&cell),
        vec!["    {0×0 char}    {'a'}".to_string()]
    );
    let matrix = Value::Tensor(Tensor::new(vec![1.0; 6], vec![2, 3]).expect("tensor"));
    let empty = Value::Tensor(Tensor::new(Vec::new(), vec![0, 0]).expect("tensor"));
    let inner = make_cell(vec![Value::Num(1.0)], 1, 1).expect("cell");
    let cell = make_cell(vec![matrix, empty, inner, Value::Bool(true)], 2, 2).expect("cell");
    assert_eq!(
        format_for_disp(&cell),
        vec![
            "    {2×3 double}    {0×0 double}".to_string(),
            "    {1×1 cell  }    {[       1]}".to_string(),
        ]
    );
    // Short numeric rows show inline; numbers right-align inside the brackets.
    let row = Value::Tensor(Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).expect("tensor"));
    let matrix = Value::Tensor(Tensor::new(vec![1.0; 6], vec![2, 3]).expect("tensor"));
    let text = Value::CharArray(runmat_value::CharArray::new_row("abc"));
    let cell = make_cell(vec![Value::Num(1.0), text, row, matrix], 2, 2).expect("cell");
    assert_eq!(
        format_for_disp(&cell),
        vec![
            "    {[    1]}    {'abc'     }".to_string(),
            "    {[1 2 3]}    {2×3 double}".to_string(),
        ]
    );
    // MATLAB `cellfun` page: `{[1 2 3 4 5 6 7 8 9 10]}`; rows that fit show whole.
    let eleven =
        Value::Tensor(Tensor::new((1..=11).map(f64::from).collect(), vec![1, 11]).expect("tensor"));
    let cell = make_cell(vec![eleven], 1, 1).expect("cell");
    assert_eq!(
        format_for_disp(&cell),
        vec!["    {[1 2 3 4 5 6 7 8 9 10 11]}".to_string()]
    );
    // MATLAB `cell` page (R2023b and later): a long row shows as much as fits,
    // then its size and class.
    let hundred = Value::Tensor(
        Tensor::new((1..=100).map(f64::from).collect(), vec![1, 100]).expect("tensor"),
    );
    let cell = make_cell(vec![hundred], 1, 1).expect("cell");
    assert_eq!(
        format_for_disp(&cell),
        vec!["    {[1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 … ] (1×100 double)}".to_string()]
    );
    let flags = Value::LogicalArray(
        runmat_value::LogicalArray::new(vec![1, 0], vec![1, 2]).expect("logical"),
    );
    let cell = make_cell(vec![flags], 1, 1).expect("cell");
    assert_eq!(format_for_disp(&cell), vec!["    {[1 0]}".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn struct_field_matrix_summarised() {
    let tensor = Tensor::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]).expect("tensor");
    let mut sv = runmat_value::UnboundedStructValueBuilder::new();
    sv.insert("A", Value::Tensor(tensor));
    let lines = render_value(&Value::Struct(sv.finish()), RenderMode::TopLevel);
    assert_eq!(lines, vec!["    A: [2×2 double]".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn integer_64_bit_display() {
    let lines = format_for_disp(&Value::Int(IntValue::U64(u64::MAX)));
    assert_eq!(lines, vec![u64::MAX.to_string()]);
}

#[test]
fn every_integer_scalar_class_formats_exactly() {
    for (value, expected) in [
        (IntValue::I8(i8::MIN), i8::MIN.to_string()),
        (IntValue::I16(i16::MIN), i16::MIN.to_string()),
        (IntValue::I32(i32::MIN), i32::MIN.to_string()),
        (IntValue::I64(i64::MIN), i64::MIN.to_string()),
        (IntValue::U8(u8::MAX), u8::MAX.to_string()),
        (IntValue::U16(u16::MAX), u16::MAX.to_string()),
        (IntValue::U32(u32::MAX), u32::MAX.to_string()),
        (IntValue::U64(u64::MAX), u64::MAX.to_string()),
    ] {
        assert_eq!(format_for_disp(&Value::Int(value)), vec![expected]);
    }
}

#[test]
fn integer_hex_format_uses_each_class_bit_width() {
    set_display_format(FormatMode::Hex);
    for (value, expected) in [
        (IntValue::I8(-1), "ff"),
        (IntValue::I16(-1), "ffff"),
        (IntValue::I32(-1), "ffffffff"),
        (IntValue::I64(-1), "ffffffffffffffff"),
        (IntValue::U8(1), "01"),
        (IntValue::U16(1), "0001"),
        (IntValue::U32(1), "00000001"),
        (IntValue::U64(1), "0000000000000001"),
    ] {
        assert_eq!(format_for_disp(&Value::Int(value)), vec![expected]);
    }
    set_display_format(FormatMode::Short);
}

#[test]
fn integer_short_and_long_formats_remain_exact_decimal() {
    for mode in [FormatMode::Short, FormatMode::Long] {
        set_display_format(mode);
        assert_eq!(
            format_for_disp(&Value::Int(IntValue::U64(u64::MAX))),
            vec![u64::MAX.to_string()]
        );
        assert_eq!(
            format_for_disp(&Value::Int(IntValue::I64(i64::MIN))),
            vec![i64::MIN.to_string()]
        );
    }
    set_display_format(FormatMode::Short);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn integer_tensor_display_uses_exact_backing_storage() {
    let tensor = Tensor::new_integer(IntegerStorage::U64(vec![u64::MAX, 1_u64 << 63]), vec![1, 2])
        .expect("integer tensor");

    let lines = format_for_disp(&Value::Tensor(tensor));

    // One field for the array: the widest element after three spaces.
    assert_eq!(lines, vec![format!("   {}    {}", u64::MAX, 1_u64 << 63)]);
}

/// MATLAB's integer and logical layout: `int8([-5.5 5.5])` is `   -6    6`
/// (www.mathworks.com/help/matlab/ref/int8.html) and logical arrays show
/// `   1   0   1`; double matrices keep the disp field (`     1     2`).
#[test]
fn integer_and_logical_arrays_share_one_field() {
    let int8 = Tensor::new_integer(IntegerStorage::I8(vec![-6, 6]), vec![1, 2]).unwrap();
    assert_eq!(format_for_disp(&Value::Tensor(int8)), vec!["   -6    6"]);
    let mixed = Tensor::new_integer(IntegerStorage::I32(vec![1, 2, 100, 3]), vec![2, 2]).unwrap();
    assert_eq!(
        format_for_disp(&Value::Tensor(mixed)),
        vec!["     1   100", "     2     3"]
    );
    let logical = LogicalArray::new(vec![1, 0, 1], vec![1, 3]).unwrap();
    assert_eq!(
        format_for_disp(&Value::LogicalArray(logical.clone())),
        vec!["   1   0   1"]
    );
    let matrix = Tensor::new(vec![1.0, 2.0, 3.0], vec![1, 3]).unwrap();
    assert_eq!(
        crate::builtins::io::disp::dense_array_display_text(&Value::Tensor(matrix)).as_deref(),
        Some("     1     2     3")
    );
    assert_eq!(
        crate::builtins::io::disp::dense_array_display_text(&Value::LogicalArray(logical))
            .as_deref(),
        Some("   1   0   1")
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn integer_tensor_nested_summary_preserves_class() {
    let tensor =
        Tensor::new_integer(IntegerStorage::I16(vec![1, 2]), vec![1, 2]).expect("integer tensor");
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("values", Value::Tensor(tensor));

    let lines = render_value(&Value::Struct(fields.finish()), RenderMode::TopLevel);

    assert_eq!(lines, vec!["    values: [1×2 int16]".to_string()]);
}

#[test]
fn implicit_numeric_empty_summary_preserves_class_and_shape() {
    let integer =
        Tensor::new_integer(IntegerStorage::I16(Vec::new()), vec![0, 5]).expect("integer empty");
    assert_eq!(
        format_for_display(&Value::Tensor(integer)),
        vec!["0×5 empty int16 matrix"]
    );

    let single = Tensor::from_f32(Vec::new(), vec![0, 0, 6]).expect("single empty");
    assert_eq!(
        format_for_display(&Value::Tensor(single)),
        vec!["0×0×6 empty single array"]
    );

    assert_eq!(
        format_for_display(&Value::Tensor(Tensor::zeros(vec![0, 0]))),
        vec!["[]"]
    );
}

#[test]
fn explicit_disp_of_numeric_empty_remains_silent() {
    let integer =
        Tensor::new_integer(IntegerStorage::U8(Vec::new()), vec![0, 5]).expect("integer empty");
    assert!(format_for_disp(&Value::Tensor(integer)).is_empty());
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn native_single_tensor_nested_summary_preserves_class() {
    let tensor = Tensor::from_numeric_storage(
        runmat_value::NumericStorage::F32(vec![1.0, 2.0]),
        vec![1, 2],
    )
    .expect("single tensor");
    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("values", Value::Tensor(tensor));

    let lines = render_value(&Value::Struct(fields.finish()), RenderMode::TopLevel);

    assert_eq!(lines, vec!["    values: [1×2 single]".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn integer_sparse_cell_summary_preserves_class() {
    let sparse = runmat_value::SparseTensor::new_integer(
        2,
        2,
        vec![0, 1, 2],
        vec![0, 1],
        IntegerStorage::U64(vec![(1_u64 << 53) + 1, u64::MAX]),
    )
    .expect("integer sparse");
    let cell = make_cell(vec![Value::SparseTensor(sparse.clone())], 1, 1).expect("cell");

    assert_eq!(format_for_disp(&cell), vec!["    {2×2 uint64}".to_string()]);

    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("values", Value::SparseTensor(sparse));
    assert_eq!(
        format_for_disp(&Value::Struct(fields.finish())),
        vec!["    values: <sparse 2×2 uint64 nnz=2>".to_string()]
    );
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn typed_complex_integer_display_uses_exact_components_and_class() {
    let storage = runmat_value::IntegerComplexStorage::new(
        IntegerStorage::U64(vec![u64::MAX, 1_u64 << 63]),
        IntegerStorage::U64(vec![7, 0]),
    )
    .expect("matching components");
    let tensor = ComplexTensor::new_integer(storage, vec![1, 2]).expect("typed complex");
    assert_eq!(
        format_for_disp(&Value::ComplexTensor(tensor.clone())),
        vec![format!("{}+7i  {}", u64::MAX, 1_u64 << 63)]
    );

    let mut fields = runmat_value::UnboundedStructValueBuilder::new();
    fields.insert("values", Value::ComplexTensor(tensor.clone()));
    assert_eq!(
        render_value(&Value::Struct(fields.finish()), RenderMode::TopLevel),
        vec!["    values: [1×2 complex uint64]".to_string()]
    );

    let cell = make_cell(vec![Value::ComplexTensor(tensor)], 1, 1).expect("cell");
    assert_eq!(format_for_disp(&cell), vec!["    {1×2 uint64}".to_string()]);
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn disp_accepts_gpu_tensor() {
    test_support::with_test_provider(|provider| {
        let tensor = Tensor::new(vec![1.0, 2.0], vec![1, 2]).expect("tensor");
        let view = runmat_accelerate_api::HostTensorView {
            data: &tensor.materialize_f64(),
            shape: tensor.shape(),
        };
        let handle = provider.upload(&view).expect("upload");
        let result = futures::executor::block_on(disp_builtin(
            Value::GpuTensor(handle),
            crate::builtins::common::test_support::builtin_arguments(Vec::new()),
        ))
        .expect("disp should succeed");
        assert_eq!(result, Value::Tensor(Tensor::zeros(vec![0, 0])));
    });
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
#[cfg(feature = "wgpu")]
fn disp_gathers_wgpu_integer_tensor_exactly() {
    let _ = runmat_accelerate::backend::wgpu::provider::register_wgpu_provider(
        runmat_accelerate::backend::wgpu::provider::WgpuProviderOptions::default(),
    )
    .expect("register wgpu provider");
    let provider = runmat_accelerate_api::provider().expect("wgpu provider");
    let values = [(1_u64 << 53) + 1, u64::MAX];
    let handle = provider
        .upload_integer(&runmat_accelerate_api::HostIntegerTensorView {
            data: runmat_accelerate_api::HostIntegerDataView::U64(&values),
            shape: &[1, 2],
        })
        .expect("upload integer");
    crate::console::reset_thread_buffer();
    futures::executor::block_on(disp_builtin(
        Value::GpuTensor(handle),
        crate::builtins::common::test_support::builtin_arguments(Vec::new()),
    ))
    .expect("disp");
    let text =
        crate::console::take_thread_buffer()
            .into_iter()
            .fold(String::new(), |mut text, entry| {
                text.push_str(entry.text.as_str());
                text
            });
    assert!(text.contains("9007199254740993"));
    assert!(text.contains("18446744073709551615"));
}

#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn disp_rejects_extra_arguments() {
    let err = futures::executor::block_on(disp_builtin(
        Value::Num(1.0),
        crate::builtins::common::test_support::builtin_arguments(vec![Value::Int(IntValue::I32(
            2,
        ))]),
    ))
    .expect_err("expected error");
    assert!(err.contains("too many input arguments"));
}

/// Field names are right-aligned so the colons line up. MATLAB documentation,
/// "Structure Arrays" (matlab_prog/create-a-structure-array), "Create Scalar
/// Structure" prints `       name: 'John Doe'`, `    billing: 127`,
/// `       test: [3×3 double]`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn struct_field_names_are_right_aligned() {
    let mut sv = runmat_value::UnboundedStructValueBuilder::new();
    sv.insert("name", Value::CharArray(CharArray::new_row("John Doe")));
    sv.insert("billing", Value::Num(127.0));
    sv.insert("ok", Value::Bool(true));
    let value = Value::Struct(sv.finish());
    let expected = vec![
        "       name: 'John Doe'".to_string(),
        "    billing: 127".to_string(),
        "         ok: 1".to_string(),
    ];
    assert_eq!(format_for_disp(&value), expected);
    assert_eq!(format_for_display(&value), expected);
}

/// A cell inside a struct field or a cell shows its size in braces. MATLAB
/// documentation, `cell` (ref/cell), "Create Cell Array": the row
/// `{'text'}    {5×10×2 double}    {3×1 cell}`.
#[cfg_attr(target_arch = "wasm32", wasm_bindgen_test::wasm_bindgen_test)]
#[test]
fn nested_cells_show_size_in_braces() {
    let empty = make_cell(Vec::new(), 0, 0).expect("empty cell");
    let column = make_cell(
        vec![Value::Num(11.0), Value::Num(22.0), Value::Num(33.0)],
        3,
        1,
    )
    .expect("column cell");
    let mut sv = runmat_value::UnboundedStructValueBuilder::new();
    sv.insert("c", empty.clone());
    sv.insert("items", column.clone());
    assert_eq!(
        format_for_disp(&Value::Struct(sv.finish())),
        vec![
            "        c: {0×0 cell}".to_string(),
            "    items: {3×1 cell}".to_string(),
        ]
    );
    let outer = make_cell(vec![Value::Num(1.0), empty, column], 1, 3).expect("outer cell");
    assert_eq!(
        format_for_disp(&outer),
        vec!["    {[1]}    {0×0 cell}    {3×1 cell}".to_string()]
    );
    assert_eq!(
        render_value(&make_cell(Vec::new(), 0, 0).unwrap(), RenderMode::Nested),
        vec!["{0×0 cell}".to_string()]
    );
}
