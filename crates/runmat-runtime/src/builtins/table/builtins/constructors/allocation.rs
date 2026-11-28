//! Explicit frontier for legacy tabular metadata/serialization scratch.
//! This is not a finite allocation grant or a substitute output owner.
use crate::context::{
    host_allocation::{
        host_allocation_runtime_error, HostAllocationError, HostAllocationPolicy,
        HostAllocationReceipt,
    },
    RuntimeContext,
};
use crate::BuiltinResult;
pub(in crate::builtins::table) struct UnboundedTabularWork<'a> {
    runtime: Option<&'a RuntimeContext>,
    builtin: &'static str,
}
impl<'a> UnboundedTabularWork<'a> {
    pub fn admit(
        runtime: Option<&'a RuntimeContext>,
        builtin: &'static str,
    ) -> BuiltinResult<Self> {
        let work = Self { runtime, builtin };
        work.check()?;
        Ok(work)
    }
    pub fn check(&self) -> BuiltinResult<()> {
        let source = match HostAllocationReceipt::policy(self.runtime) {
            Ok(HostAllocationPolicy::Unbounded) => return Ok(()),
            Ok(HostAllocationPolicy::Managed) => HostAllocationError::MissingManagedOwner,
            Err(source) => source,
        };
        let mut error=host_allocation_runtime_error(self.runtime,"RunMat:table:MetadataWorkspace",
            format!("{}: tabular metadata/serialization workspace requires unrestricted allocation; {source}",self.builtin),source);
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        Err(error)
    }
    pub fn finish<T>(&self, result: BuiltinResult<T>) -> BuiltinResult<T> {
        let output = result?;
        self.check()?;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::context::{
        host_effect::ManagedHostEffectLedger, ParallelCapability, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use crate::execution::RuntimeExecutionService;
    use std::{cell::Cell, rc::Rc};
    struct Policy {
        finite: Cell<bool>,
        ledger: ManagedHostEffectLedger,
    }
    impl RuntimeParallelService for Policy {
        fn supports(&self, _: ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let state = self.ledger.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: self.finite.get().then_some(state.free_bytes()),
                epoch: state.epoch,
                ..RuntimeParallelResources::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.ledger.clone())
        }
    }

    fn tail_fixture(
        timetable: bool,
        named: bool,
        cell_names: bool,
        empty_width: bool,
    ) -> runmat_value::Value {
        use runmat_value::{CellArray, IntegerStorage, StringArray, Tensor, Value};
        let columns = if empty_width {
            vec![]
        } else {
            vec![
                Value::Tensor(
                    Tensor::new_integer(
                        IntegerStorage::U64((0..12).map(|index| u64::MAX - index).collect()),
                        vec![3, 2, 2],
                    )
                    .unwrap(),
                ),
                Value::StringArray(
                    StringArray::new(vec!["one".into(), "two".into(), "three".into()], vec![3, 1])
                        .unwrap(),
                ),
                Value::Cell(
                    CellArray::new(
                        vec![Value::from(1.), Value::from(2.), Value::from(3.)],
                        3,
                        1,
                    )
                    .unwrap(),
                ),
                Value::SparseTensor(
                    runmat_value::SparseTensor::new(3, 1, vec![0, 1], vec![1], vec![7.]).unwrap(),
                ),
                futures::executor::block_on(super::super::categorical_builtin(
                    None,
                    crate::builtins::common::test_support::builtin_arguments(vec![
                        Value::StringArray(
                            StringArray::new(
                                vec!["red".into(), "blue".into(), "red".into()],
                                vec![3, 1],
                            )
                            .unwrap(),
                        ),
                        Value::from("Ordinal"),
                        Value::Bool(true),
                    ]),
                ))
                .unwrap(),
            ]
        };
        let names = if empty_width {
            vec![]
        } else {
            vec![
                "Exact".into(),
                "Text".into(),
                "Cells".into(),
                "Sparse".into(),
                "Category".into(),
            ]
        };
        let Value::Object(source) =
            crate::builtins::table::object::table_from_columns_with_class_and_height(
                if timetable {
                    crate::builtins::table::TIMETABLE_CLASS
                } else {
                    crate::builtins::table::TABLE_CLASS
                },
                names,
                columns,
                None,
                Some(3),
            )
            .unwrap()
        else {
            unreachable!()
        };
        let Some(Value::Struct(props)) = source.property("Properties") else {
            unreachable!()
        };
        let mut props = runmat_value::UnboundedStructValueBuilder::from_structure(props.clone());
        props.insert("Description", Value::from("keep original metadata"));
        if named {
            // Legacy row-vector storage must select names by ordinal, not
            // treat them as one table row. The result has a column axis.
            props.insert(
                "RowNames",
                if cell_names {
                    Value::Cell(
                        CellArray::new(
                            ["alpha", "beta", "gamma"]
                                .iter()
                                .map(|name| {
                                    Value::CharArray(runmat_value::CharArray::new_row(name))
                                })
                                .collect(),
                            1,
                            3,
                        )
                        .unwrap(),
                    )
                } else {
                    Value::StringArray(
                        StringArray::new(
                            vec!["alpha".into(), "beta".into(), "gamma".into()],
                            vec![1, 3],
                        )
                        .unwrap(),
                    )
                },
            );
        }
        if timetable {
            let mut times =
                runmat_value::UnboundedObjectBuilder::with_property_capacity("duration", 2);
            times.insert(
                runmat_builtins::DURATION_DAYS_PROPERTY.into(),
                Value::Tensor(Tensor::new(vec![0., 1., 3.], vec![3, 1]).unwrap()),
            );
            times.insert("Format".into(), Value::from("hh:mm:ss"));
            props.insert("RowTimes", Value::Object(times.finish()));
        }
        let props = Value::Struct(props.finish());
        let mut result = runmat_value::UnboundedObjectBuilder::with_property_capacity(
            source.class_name().clone(),
            source.property_count(),
        );
        for (name, value) in source.properties().iter() {
            result.insert(
                name.to_owned(),
                if matches!(name, "Properties" | "__table_properties") {
                    props.clone()
                } else {
                    value.clone()
                },
            );
        }
        Value::Object(result.finish())
    }

    #[test]
    fn finite_tail_selects_owned_columns_row_axes_and_original_metadata() {
        use runmat_value::{IntValue, Value};
        for (timetable, named, cell_names) in [
            (false, false, false),
            (false, true, false),
            (false, true, true),
            (true, false, false),
        ] {
            for empty_width in [false, true] {
                for count in [1, 2] {
                    let source = tail_fixture(timetable, named, cell_names, empty_width);
                    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
                    let policy = Rc::new(Policy {
                        finite: Cell::new(true),
                        ledger: ledger.clone(),
                    });
                    let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
                        .with_service_ports(RuntimeServicePorts::default().with_parallel(policy));
                    let rest = crate::call::BuiltinArguments::from_borrowed(
                        &[Value::from(count as f64)],
                        Some(&runtime),
                    )
                    .unwrap();
                    let result = futures::executor::block_on(
                        crate::builtins::table::builtins::tail_builtin(
                            Some(runtime.clone()),
                            source.clone(),
                            rest,
                        ),
                    )
                    .unwrap();
                    let Value::Object(output) = &result else {
                        panic!("tabular result")
                    };
                    assert_eq!(crate::builtins::table::table_height(output).unwrap(), count);
                    assert_eq!(
                        crate::builtins::table::table_width(output).unwrap(),
                        if empty_width { 0 } else { 5 }
                    );
                    assert_eq!(
                        output.property("Properties"),
                        output.property("__table_properties")
                    );
                    let Some(Value::Struct(props)) = output.property("Properties") else {
                        panic!("metadata")
                    };
                    let Value::Object(original) = &source else {
                        unreachable!()
                    };
                    let Some(Value::Struct(original_props)) = original.property("Properties")
                    else {
                        unreachable!()
                    };
                    for (name, value) in original_props.fields.iter() {
                        if !matches!(name, "RowNames" | "RowTimes") {
                            assert_eq!(props.fields.get(name), Some(value));
                        }
                    }
                    assert_eq!(
                        props.fields.get("Description"),
                        Some(&Value::from("keep original metadata"))
                    );
                    if named {
                        let Some(Value::Cell(stored)) = props.fields.get("RowNames") else {
                            panic!("row-name column")
                        };
                        let (names, shape) = crate::builtins::table::text_list_strings(
                            props.fields.get("RowNames").unwrap(),
                        );
                        assert_eq!(shape, [count, 1]);
                        assert_eq!(
                            names,
                            if count == 1 {
                                &["gamma"][..]
                            } else {
                                &["beta", "gamma"][..]
                            }
                        );
                        assert!(stored.shape.is_admitted());
                        assert!(stored.data_owner().is_exact());
                    }
                    if timetable {
                        let Some(Value::Object(times)) = props.fields.get("RowTimes") else {
                            panic!("row times")
                        };
                        assert_eq!(times.property("Format"), Some(&Value::from("hh:mm:ss")));
                        let times = times
                            .property(runmat_builtins::DURATION_DAYS_PROPERTY)
                            .unwrap();
                        assert_eq!(
                            crate::builtins::table::value_row_count(times).unwrap(),
                            count
                        );
                        match times {
                            Value::Num(value) => assert_eq!(*value, 3.),
                            Value::Tensor(values) => assert_eq!(
                                values.materialize_f64(),
                                if count == 1 { vec![3.] } else { vec![1., 3.] }
                            ),
                            _ => panic!("duration storage"),
                        }
                    }
                    if !empty_width {
                        let vars = crate::builtins::table::table_variables_ref(output)
                            .unwrap()
                            .unwrap();
                        let Some(Value::Tensor(exact)) = vars.fields.get("Exact") else {
                            panic!("native column")
                        };
                        assert_eq!(exact.shape(), &[count, 2, 2]);
                        for lane in 0..4 {
                            for row in 0..count {
                                assert_eq!(
                                    exact
                                        .numeric_value_at(row + lane * count)
                                        .unwrap()
                                        .into_int_value(),
                                    Some(IntValue::U64(
                                        u64::MAX - (3 - count + row + lane * 3) as u64
                                    ))
                                );
                            }
                        }
                        assert!(matches!(
                            vars.fields.get("Sparse"),
                            Some(Value::SparseTensor(_))
                        ));
                        let original_vars = crate::builtins::table::table_variables_ref(original)
                            .unwrap()
                            .unwrap();
                        let Some(Value::Object(original_category)) =
                            original_vars.fields.get("Category")
                        else {
                            panic!("categorical source")
                        };
                        let Some(Value::Object(category)) = vars.fields.get("Category") else {
                            panic!("categorical table result")
                        };
                        let (Some(Value::Tensor(original_codes)), Some(Value::Tensor(codes))) = (
                            original_category.property("Codes"),
                            category.property("Codes"),
                        ) else {
                            panic!("categorical codes must stay tensors, even for one row")
                        };
                        assert_eq!(codes.shape(), &[count, 1]);
                        assert_eq!(
                            codes.materialize_f64(),
                            original_codes.materialize_f64()[3 - count..]
                        );
                        for property in ["Categories", "Ordinal", "Protected"] {
                            assert_eq!(
                                category.property(property),
                                original_category.property(property)
                            );
                        }
                        let arguments = crate::call::BuiltinArguments::from_borrowed(
                            &[Value::from(count as f64)],
                            Some(&runtime),
                        )
                        .unwrap();
                        let Value::Object(standalone) = futures::executor::block_on(
                            crate::builtins::table::builtins::tail_builtin(
                                Some(runtime),
                                Value::Object(original_category.clone()),
                                arguments,
                            ),
                        )
                        .unwrap() else {
                            panic!("standalone categorical result")
                        };
                        for property in ["Codes", "Categories", "Ordinal", "Protected"] {
                            assert_eq!(standalone.property(property), category.property(property));
                        }
                    }
                    assert!(ledger.snapshot().live_reserved_bytes > 0);
                    drop(result);
                    // Selected strings and object metadata share their original
                    // physical owners; source aliases retain those claims.
                    drop(source);
                    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
                }
            }
        }
    }

    #[test]
    fn finite_tail_capacity_rejection_preserves_source_and_refunds_backing() {
        let source = tail_fixture(false, true, false, false);
        let original = source.clone();
        let ledger = ManagedHostEffectLedger::new(1);
        let policy = Rc::new(Policy {
            finite: Cell::new(true),
            ledger: ledger.clone(),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(policy));
        let rest =
            crate::call::BuiltinArguments::from_borrowed(&[runmat_value::Value::from(2.)], None)
                .unwrap();
        assert!(
            futures::executor::block_on(crate::builtins::table::builtins::tail_builtin(
                Some(runtime),
                source.clone(),
                rest
            ))
            .is_err()
        );
        assert_eq!(source, original);
        drop(source);
        drop(original);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

        let ledger = ManagedHostEffectLedger::new(1024 * 1024);
        let policy = Rc::new(Policy {
            finite: Cell::new(true),
            ledger: ledger.clone(),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(policy));
        let preview_table = crate::builtins::table::table_from_columns(
            vec!["Exact".into(), "Text".into()],
            vec![
                runmat_value::Value::Tensor(
                    runmat_value::Tensor::new_integer(
                        runmat_value::IntegerStorage::U64(vec![1, u64::MAX]),
                        vec![2, 1],
                    )
                    .unwrap(),
                ),
                runmat_value::Value::StringArray(
                    runmat_value::StringArray::new(
                        vec!["excluded".into(), "界\r\nx".into()],
                        vec![2, 1],
                    )
                    .unwrap(),
                ),
            ],
        )
        .unwrap();
        let dates = futures::executor::block_on(crate::call_builtin_async_in_context(
            &runtime,
            "datetime",
            &[
                runmat_value::Value::Tensor(
                    runmat_value::Tensor::new(vec![0., 1.5], vec![2, 1]).unwrap(),
                ),
                runmat_value::Value::from("ConvertFrom"),
                runmat_value::Value::from("posixtime"),
                runmat_value::Value::from("TimeZone"),
                runmat_value::Value::from("America/New_York"),
                runmat_value::Value::from("Format"),
                runmat_value::Value::from("yyyy-MM-dd HH:mm:ss.SSS ZZZZZ"),
            ],
        ))
        .unwrap();
        let preview_datetime = crate::builtins::table::table_from_columns(
            vec!["Time".into()],
            vec![dates.value().clone()],
        )
        .unwrap();
        drop(dates);
        let preview_civil = crate::builtins::datetime::datetime_object_from_serial_tensor(
            None,
            runmat_value::Tensor::new(
                vec![719_529., 719_530., f64::NAN, f64::NAN, f64::NAN, 719_531.],
                vec![3, 2],
            )
            .unwrap(),
            "yyyy-MM-dd",
        )
        .unwrap();
        let preview_duration = crate::builtins::duration::duration_object_from_days_tensor(
            None,
            runmat_value::Tensor::new(
                vec![2.0 / 86_400.0, -1.25 / 86_400.0, f64::INFINITY],
                vec![3, 1],
            )
            .unwrap(),
            "hh:mm:ss",
        )
        .unwrap();
        let preview_period = crate::builtins::datetime::calendar_duration_object_from_tensors(
            None,
            runmat_value::Tensor::new(vec![1., 2.], vec![2, 1]).unwrap(),
            runmat_value::Tensor::new(vec![4., 5.], vec![2, 1]).unwrap(),
        )
        .unwrap();
        let entries = {
            let _scope = runtime.enter();
            let request = crate::output_count::push_output_count(Some(0)).unwrap();
            let run_tail = |source, limit| {
                let control = [runmat_value::Value::Num(limit)];
                let rest =
                    crate::call::BuiltinArguments::from_borrowed(&control, Some(&runtime)).unwrap();
                let result =
                    futures::executor::block_on(crate::builtins::table::builtins::tail_builtin(
                        Some(runtime.clone()),
                        source,
                        rest,
                    ))
                    .unwrap();
                assert!(
                    matches!(result, runmat_value::Value::OutputList(ref items) if items.is_empty())
                );
            };
            run_tail(
                runmat_value::Value::Int(runmat_value::IntValue::U64(u64::MAX)),
                1.0,
            );
            run_tail(
                runmat_value::Value::Tensor(
                    runmat_value::Tensor::new(
                        vec![10.0, 20.0, 30.0, 101.0, 102.0, 103.0],
                        vec![3, 1, 2],
                    )
                    .unwrap(),
                ),
                2.0,
            );
            runmat_value::set_display_format(runmat_value::FormatMode::Plus);
            run_tail(
                runmat_value::Value::Tensor(
                    runmat_value::Tensor::new(vec![-1.0, 1.0, 0.0], vec![3, 1]).unwrap(),
                ),
                2.0,
            );
            run_tail(
                runmat_value::Value::CharArray(
                    runmat_value::CharArray::from_code_units(
                        [0xD83D, 0xDE42, 0xD800, 0x000A]
                            .into_iter()
                            .map(runmat_value::Utf16CodeUnit::from_raw)
                            .collect(),
                        1,
                        4,
                    )
                    .unwrap(),
                ),
                1.0,
            );
            run_tail(runmat_value::Value::string("hello\r\n\nthere\n"), 1.0);
            run_tail(
                runmat_value::Value::StringArray(
                    runmat_value::StringArray::from_elements_unbounded(
                        vec![
                            "a".into(),
                            "🙂".into(),
                            runmat_value::StringElement::Missing,
                            "q\"r".into(),
                        ],
                        vec![2, 2],
                    )
                    .unwrap(),
                ),
                2.0,
            );
            let sparse_integer = runmat_value::Value::SparseTensor(
                runmat_value::SparseTensor::new_integer(
                    3,
                    1,
                    vec![0, 2],
                    vec![0, 2],
                    runmat_value::IntegerStorage::U64(vec![7, u64::MAX]),
                )
                .unwrap(),
            );
            let control = [runmat_value::Value::Num(2.0)];
            let arguments =
                crate::call::BuiltinArguments::from_borrowed(&control, Some(&runtime)).unwrap();
            let error =
                futures::executor::block_on(crate::builtins::table::builtins::tail_builtin(
                    Some(runtime.clone()),
                    sparse_integer.clone(),
                    arguments,
                ))
                .unwrap_err();
            assert_eq!(
                error.identifier(),
                Some("RunMat:compatibility:SparseIntegerExtension")
            );
            {
                let _extensions = crate::compatibility::push_runmat_extensions_enabled(true);
                runtime.set_language_mode(crate::context::RuntimeLanguageMode::RunMat);
                run_tail(sparse_integer, 2.0);
                runtime.set_language_mode(crate::context::RuntimeLanguageMode::Matlab);
            }
            run_tail(
                runmat_value::Value::Cell(
                    runmat_value::CellArray::new(
                        vec![
                            runmat_value::Value::Bool(true),
                            runmat_value::Value::string("excluded"),
                            runmat_value::Value::Int(runmat_value::IntValue::U64(7)),
                            runmat_value::Value::CharArray(runmat_value::CharArray::new_row(
                                "O'Brien",
                            )),
                        ],
                        2,
                        2,
                    )
                    .unwrap(),
                ),
                1.0,
            );
            runmat_value::set_display_spacing(runmat_value::DisplaySpacing::Compact);
            run_tail(preview_table, 1.0);
            run_tail(preview_datetime, 1.0);
            run_tail(preview_civil, 2.0);
            run_tail(preview_duration, 2.0);
            run_tail(preview_period, 1.0);
            let struct_value = |payload| {
                let mut fields = runmat_value::UnboundedStructValueBuilder::new();
                fields.insert(
                    "Payload",
                    runmat_value::Value::Int(runmat_value::IntValue::U64(payload)),
                );
                fields.insert(
                    "Details",
                    runmat_value::Value::CharArray(
                        runmat_value::CharArray::from_code_units(
                            [b'\'', b'x', b'y', b'z']
                                .into_iter()
                                .map(|unit| runmat_value::Utf16CodeUnit::from_raw(u16::from(unit)))
                                .collect(),
                            2,
                            2,
                        )
                        .unwrap(),
                    ),
                );
                fields.finish()
            };
            let structs = runmat_value::Value::StructArray(
                runmat_value::StructArray::new(
                    vec![struct_value(1), struct_value(2), struct_value(u64::MAX)],
                    vec![3, 1],
                )
                .unwrap(),
            );
            run_tail(structs.clone(), 2.0);
            run_tail(structs, 1.0);
            let objects = runmat_value::Value::ObjectArray(
                runmat_value::ObjectArray::new(
                    "pkg.PreviewItem",
                    (0..3)
                        .map(|_| {
                            runmat_value::Value::Object(runmat_value::ObjectInstance::new(
                                "pkg.PreviewItem",
                            ))
                        })
                        .collect(),
                    vec![3, 1],
                )
                .unwrap(),
            );
            run_tail(objects.clone(), 2.0);
            run_tail(objects, 1.0);
            drop(request);
            let entries = crate::console::take_thread_buffer();
            // MATLAB disp layout: centered names over underlines as wide as
            // each column; the preview trims trailing alignment spaces.
            let mixed = format!(
                "{:>16}{:>17}\n    {}    {}\n    18446744073709551615    \"界\nx\"\n",
                "Exact",
                "Text",
                "_".repeat(20),
                "_".repeat(6),
            );
            let date = "1969-12-31 19:00:01.500 -05:00";
            let zoned = format!(
                "{:>21}\n    {}\n    {date}\n",
                "Time",
                "_".repeat(date.len())
            );
            assert_eq!(
                entries.iter().map(|entry| entry.text.as_str()).collect::<Vec<_>>(),
                [
                    "18446744073709551615\n",
                    "(:,:,1) =\n    20\n    30\n\n(:,:,2) =\n   102\n   103\n",
                    "     +\n",
                    "🙂\\uD800\n",
                    "hello\n\nthere\n",
                    "\"a\"  <missing>\n\"🙂\"  \"q\"r\"\n",
                    "2x1 uint64 sparse matrix with 1 nonzero entries\n  (2,1)  18446744073709551615\n",
                    "    [7]  'O''Brien'\n",
                    &mixed,
                    &zoned,
                    "1970-01-02  NaT       \nNaT         1970-01-03\n",
                    "-00:00:01.25\nInf         \n",
                    "2mo 5d\n",
                    "2x1 struct array with fields:\n    Payload\n    Details\n",
                    "    Payload: 18446744073709551615\n    Details: '''x'\n        'yz'\n",
                    "2x1 pkg.PreviewItem array\n",
                    "pkg.PreviewItem(props=0)\n",
                ]
            );
            assert!(entries.iter().all(|entry| entry.text.has_managed_backing()));
            entries
        };
        drop(entries);
        drop(runtime);
        assert_eq!(ledger.snapshot().live_reserved_bytes, 0);
    }
    #[test]
    fn finite_and_rotated_tabular_work_refuses_before_allocating_or_publishing() {
        let ledger = ManagedHostEffectLedger::new(65536);
        let policy = Rc::new(Policy {
            finite: Cell::new(false),
            ledger: ledger.clone(),
        });
        let runtime = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()))
            .with_service_ports(RuntimeServicePorts::default().with_parallel(policy.clone()));
        let work = UnboundedTabularWork::admit(Some(&runtime), "writetable").unwrap();
        assert_eq!(work.finish(Ok(7)).unwrap(), 7);
        let runmat_value::Value::Object(mut empty_width) =
            crate::builtins::table::object::table_from_columns_with_class_and_height(
                crate::builtins::table::TABLE_CLASS,
                vec![],
                vec![],
                None,
                Some(3),
            )
            .unwrap()
        else {
            panic!("empty-width table")
        };
        let original = empty_width.clone();
        let brace = runmat_value::Value::Cell(
            runmat_value::CellArray::new(
                vec![
                    runmat_value::Value::from(":"),
                    runmat_value::Value::from(":"),
                ],
                1,
                2,
            )
            .unwrap(),
        );
        let runmat_value::Value::Tensor(empty_array) =
            crate::builtins::table::object::table_brace_get(None, &empty_width, &brace).unwrap()
        else {
            panic!("ordinary empty brace result")
        };
        assert_eq!(empty_array.shape(), &[3, 0]);
        let free = ledger.snapshot().free_bytes();
        policy.finite.set(true);
        for error in [
            work.check().unwrap_err(),
            work.finish(Ok(7)).unwrap_err(),
            UnboundedTabularWork::admit(Some(&runtime), "categorical")
                .err()
                .expect("finite refuses"),
        ] {
            assert_eq!(error.gpu_gather_retry, crate::GpuGatherRetry::Never);
            assert!(error.message().contains(
                "tabular metadata/serialization workspace requires unrestricted allocation;"
            ));
        }
        assert_eq!(ledger.snapshot().free_bytes(), free);
        #[cfg(not(target_arch = "wasm32"))]
        {
            use crate::builtins::table::builtins::{parquetinfo_builtin, parquetread_builtin};
            use crate::call::BuiltinArguments;
            use futures::executor::block_on;
            use runmat_value::Value;

            let directory = tempfile::tempdir().unwrap();
            let absent = Value::from(
                directory
                    .path()
                    .join("missing.parquet")
                    .to_string_lossy()
                    .into_owned(),
            );
            let error = block_on(parquetread_builtin(
                Some(runtime.clone()),
                absent.clone(),
                BuiltinArguments::from_borrowed(&[], None).unwrap(),
            ))
            .unwrap_err();
            let info_error =
                block_on(parquetinfo_builtin(Some(runtime.clone()), absent)).unwrap_err();
            for refused in [error, info_error] {
                assert_eq!(
                    refused.identifier(),
                    Some("RunMat:Placement:InsufficientResourceEvidence")
                );
                assert!(refused
                    .message()
                    .contains("decoding requires an unrestricted Arrow workspace"));
                assert_eq!(refused.gpu_gather_retry, crate::GpuGatherRetry::Never);
            }
            assert_eq!(ledger.snapshot().free_bytes(), free);
        }
        assert!(crate::builtins::table::object::table_brace_get(
            Some(&runtime),
            &empty_width,
            &brace
        )
        .is_err());
        {
            use crate::builtins::table::object;
            use crate::builtins::table::TABLE_CLASS;
            use runmat_value::Value;
            let publish = object::table_from_retained_columns_with_class_and_height;
            // The canonical finished-column publisher can now fund the
            // default Properties and independent empty-width height.
            let empty = publish(
                Some(&runtime),
                TABLE_CLASS,
                vec![],
                std::iter::empty::<&Value>(),
                None,
                Some(3),
            )
            .unwrap();
            let Value::Object(empty) = empty else {
                panic!("admitted empty-width table");
            };
            assert_eq!(object::table_height(&empty).unwrap(), 3);
            assert_eq!(object::table_width(&empty).unwrap(), 0);
            assert!(ledger.snapshot().free_bytes() < free);
            drop(empty);
            assert_eq!(ledger.snapshot().free_bytes(), free);

            let source = Value::Int(runmat_value::IntValue::U64(u64::MAX));
            let named = object::table_from_retained_columns_with_class_and_height(
                Some(&runtime),
                TABLE_CLASS,
                vec!["wide".into()],
                std::iter::once(&source),
                Some(vec!["出力".into()]),
                Some(1),
            )
            .unwrap();
            let Value::Object(named) = named else {
                panic!("admitted named table");
            };
            let properties = object::table_public_properties(&named).unwrap();
            assert_eq!(
                named.property("Properties"),
                named.property("__table_properties")
            );
            for (key, expected) in [("VariableNames", "wide"), ("RowNames", "出力")] {
                let Some(Value::Cell(labels)) = properties.fields.get(key) else {
                    panic!("canonical exact property cell");
                };
                assert_eq!(
                    crate::builtins::table::text_list_strings(properties.fields.get(key).unwrap())
                        .0[0],
                    expected
                );
                assert!(labels.data_owner().is_exact() && labels.shape.is_admitted());
            }
            assert_eq!(
                object::table_variables_ref(&named)
                    .unwrap()
                    .unwrap()
                    .fields
                    .get("wide"),
                Some(&source)
            );
            drop(properties);
            drop(named);
            assert_eq!(ledger.snapshot().free_bytes(), free);

            // A tiny zero-width table still needs to admit its UTF-8 axis.
            let oversized = "x".repeat(usize::try_from(free).unwrap() + 1);
            assert!(publish(
                Some(&runtime),
                TABLE_CLASS,
                vec![],
                std::iter::empty::<&Value>(),
                Some(vec![oversized]),
                Some(1),
            )
            .is_err());
        }
        assert_eq!(ledger.snapshot().free_bytes(), free);
        let rhs = runmat_value::Value::Tensor(
            runmat_value::Tensor::new(vec![1., 2., 3.], vec![3, 1]).unwrap(),
        );
        assert!(crate::builtins::table::object::table_member_set(
            Some(&runtime),
            &mut empty_width,
            "X",
            rhs
        )
        .is_err());
        assert_eq!(
            empty_width, original,
            "metadata rejection does not publish an intermediate count removal"
        );
        assert_eq!(ledger.snapshot().free_bytes(), free);
    }
}
