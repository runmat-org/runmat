use super::*;
use arrow_array::{
    builder::StringDictionaryBuilder, types::Int32Type, Array, ArrayRef, Float32Array, RecordBatch,
    StringArray as ArrowStringArray, Time64MicrosecondArray, TimestampNanosecondArray, UInt64Array,
};
use futures::executor::block_on;
use parquet::arrow::ArrowWriter;
use runmat_filesystem::{
    pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
    CapturedReadScope, FsProvider, MemoryFsProvider,
};
use runmat_value::{IntValue, NumericScalar, StringArray};
use std::{path::Path, rc::Rc, sync::Arc};

const FIRST: u64 = (1u64 << 53) + 1;
const EPOCH: i64 = 1_700_000_000;
const ZONE: &str = "America/New_York";

fn encoded(groups: &[RecordBatch]) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut writer = ArrowWriter::try_new(&mut bytes, groups[0].schema(), None).unwrap();
    for group in groups {
        writer.write(group).unwrap();
        writer.flush().unwrap();
    }
    writer.close().unwrap();
    bytes
}

fn categorical_group(labels: &[Option<&str>]) -> RecordBatch {
    let mut dictionary = StringDictionaryBuilder::<Int32Type>::new();
    for label in labels {
        if let Some(label) = label {
            dictionary.append(label).unwrap();
        } else {
            dictionary.append_null();
        }
    }
    let array = dictionary.finish();
    let schema = arrow_schema::Schema::new(vec![
        arrow_schema::Field::new("kind", array.data_type().clone(), true),
        arrow_schema::Field::new("quality", arrow_schema::DataType::Float32, true),
    ]);
    let quality = Float32Array::from(
        labels
            .iter()
            .copied()
            .map(quality_value)
            .collect::<Vec<_>>(),
    );
    RecordBatch::try_new(Arc::new(schema), vec![Arc::new(array), Arc::new(quality)]).unwrap()
}

fn quality_value(label: Option<&str>) -> Option<f32> {
    label.map(|label| match label {
        "β" => -0.0,
        "blue" => f32::from_bits(1),
        "green" => -2.5,
        other => panic!("unexpected quality fixture label: {other}"),
    })
}

async fn verify_categorical_cursor(runtime: &RuntimeContext) {
    let call = crate::call_builtin_async_in_context;
    let ds = call(
        runtime,
        "parquetDatastore",
        &[
            names(&["categories-a.parquet", "categories-b.parquet"]),
            Value::from("ReadSize"),
            Value::from("rowgroup"),
        ],
    )
    .await
    .unwrap();
    let verify = |result: &RootedValue, labels: &[Option<&str>], levels: Option<&[&str]>| {
        let Value::Object(table) = result.value() else {
            panic!("categorical table")
        };
        let columns = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        let Some(Value::Object(column)) = columns.fields.get("kind") else {
            panic!("categorical dictionary column");
        };
        let view = crate::builtins::table::categorical_label_view(column).unwrap();
        let Some(Value::Tensor(codes)) = column.property("Codes") else {
            panic!("codes")
        };
        let Some(Value::Tensor(quality)) = columns.fields.get("quality") else {
            panic!("typed Parquet single column");
        };
        assert_eq!(codes.shape(), &[labels.len(), 1]);
        assert_eq!(quality.shape(), &[labels.len(), 1]);
        let quality = quality
            .as_f32_slice()
            .expect("Parquet FLOAT must stay single");
        for (row, label) in labels.iter().enumerate() {
            assert_eq!(view.observation_label_at(row).unwrap(), *label);
            if let Some(expected) = quality_value(*label) {
                assert_eq!(quality[row].to_bits(), expected.to_bits());
            } else {
                assert!(quality[row].is_nan(), "null FLOAT must become single NaN");
            }
        }
        if let Some(levels) = levels {
            let Some(Value::StringArray(dictionary)) = column.property("Categories") else {
                panic!("categorical dictionary");
            };
            assert_eq!(
                dictionary
                    .data()
                    .iter()
                    .map(|label| label.as_str())
                    .collect::<Vec<_>>(),
                levels.iter().copied().map(Some).collect::<Vec<_>>()
            );
        }
    };
    let first = cursor::methods::read_group(runtime, &ds, || {})
        .await
        .unwrap();
    verify(&first, &[Some("β"), None], None);
    let all = call(runtime, "readall", &[ds.value().clone()])
        .await
        .unwrap();
    verify(
        &all,
        &[
            Some("β"),
            None,
            Some("blue"),
            Some("blue"),
            Some("green"),
            Some("blue"),
            None,
        ],
        Some(&["β", "blue", "green"]),
    );
    let next = cursor::methods::read_group(runtime, &ds, || {})
        .await
        .unwrap();
    verify(&next, &[Some("blue")], None);
    let tall = call(runtime, "tall", &[ds.value().clone()]).await.unwrap();
    let suffix = call(runtime, "tail", &[tall.value().clone(), Value::Num(3.0)])
        .await
        .unwrap();
    let gathered = call(runtime, "gather", &[suffix.value().clone()])
        .await
        .unwrap();
    verify(
        &gathered,
        &[Some("green"), Some("blue"), None],
        Some(&["β", "blue", "green"]),
    );
}

fn group(ids: &[u64], notes: Vec<String>) -> RecordBatch {
    let offsets = ids.iter().map(|id| (*id - FIRST) as i64);
    let instants = offsets
        .clone()
        .map(|i| EPOCH * 1_000_000_000 + i)
        .collect::<Vec<_>>();
    let durations = offsets.map(|i| i * 1_000_000).collect::<Vec<_>>();
    let hidden = UInt64Array::from(
        ids.iter()
            .map(|id| match *id - FIRST {
                1 | 5 => None,
                2 => Some(1),
                _ => Some(0),
            })
            .collect::<Vec<_>>(),
    );
    let columns = [
        ("id", Arc::new(UInt64Array::from(ids.to_vec())) as ArrayRef),
        ("note", Arc::new(ArrowStringArray::from(notes)) as ArrayRef),
        (
            "event time",
            Arc::new(TimestampNanosecondArray::from(instants).with_timezone(ZONE)) as ArrayRef,
        ),
        (
            "clock",
            Arc::new(Time64MicrosecondArray::from(durations)) as ArrayRef,
        ),
        ("flag", Arc::new(hidden) as ArrayRef),
    ];
    let schema = arrow_schema::Schema::new(
        columns
            .iter()
            .map(|(name, array)| {
                arrow_schema::Field::new(*name, array.data_type().clone(), *name == "flag")
            })
            .collect::<Vec<_>>(),
    );
    RecordBatch::try_new(
        Arc::new(schema),
        columns.into_iter().map(|(_, array)| array).collect(),
    )
    .unwrap()
}

fn names(names: &[&str]) -> Value {
    Value::StringArray(
        StringArray::new(
            names.iter().map(|name| (*name).to_owned()).collect(),
            vec![1, names.len()],
        )
        .unwrap(),
    )
}

async fn verify_projection(runtime: &RuntimeContext, paths: &Value) {
    use crate::builtins::table::{table_variable_names_from_object, timetable_row_times};
    let call = crate::call_builtin_async_in_context;
    for (options, expected, time_axis) in [
        (
            vec![Value::from("SelectedVariableNames"), names(&["note", "id"])],
            ["note", "id"],
            None,
        ),
        (
            vec![
                Value::from("VariableNamingRule"),
                Value::from("preserve"),
                Value::from("SelectedVariableNames"),
                names(&["event time", "note", "id"]),
                Value::from("RowTimes"),
                Value::from("event time"),
            ],
            ["note", "id"],
            Some(true),
        ),
        (
            vec![
                Value::from("OutputType"),
                Value::from("timetable"),
                Value::from("SelectedVariableNames"),
                names(&["note", "id"]),
            ],
            ["note", "id"],
            Some(true),
        ),
        (
            vec![
                Value::from("VariableNames"),
                names(&["Id", "Note", "Event", "Elapsed", "Flag"]),
                Value::from("SelectedVariableNames"),
                names(&["Note", "Id"]),
                Value::from("RowTimes"),
                Value::Num(4.0),
            ],
            ["Note", "Id"],
            Some(false),
        ),
    ] {
        let verify_axis = options
            .iter()
            .any(|value| matches!(value, Value::String(text) if text.as_str() == Some("RowTimes")));
        let args = std::iter::once(paths.clone())
            .chain(options)
            .collect::<Vec<_>>();
        let ds = call(runtime, "parquetDatastore", &args).await.unwrap();
        let selected = inventory_property(runtime, &ds, "SelectedVariableNames")
            .await
            .unwrap();
        let option = args[1..].chunks_exact(2).find(|pair| {
            matches!(&pair[0], Value::String(name) if name.as_str() == Some("SelectedVariableNames"))
        }).unwrap();
        assert_eq!(
            crate::builtins::table::parsing::string_list(selected.value()).unwrap(),
            crate::builtins::table::parsing::string_list(&option[1]).unwrap(),
        );
        let tall = call(runtime, "tall", &[ds.value().clone()]).await.unwrap();
        let suffix = call(runtime, "tail", &[tall.value().clone(), Value::Num(4.0)])
            .await
            .unwrap();
        let gathered = call(runtime, "gather", &[suffix.value().clone()])
            .await
            .unwrap();
        let Value::Object(table) = gathered.value() else {
            panic!("projected Parquet suffix");
        };
        let all = call(
            runtime,
            "readall",
            &[
                ds.value().clone(),
                Value::from("UseParallel"),
                Value::Bool(false),
            ],
        )
        .await
        .unwrap();
        let Value::Object(all) = all.value() else {
            panic!("serial Parquet readall");
        };
        assert_eq!(crate::builtins::table::table_height(all).unwrap(), 7);
        assert_eq!(table_variable_names_from_object(all).unwrap(), expected);
        assert_eq!(table_variable_names_from_object(table).unwrap(), expected);
        match time_axis {
            None => {
                assert!(table.is_class(crate::builtins::table::TABLE_CLASS));
                assert!(timetable_row_times(table).unwrap().is_none());
            }
            Some(true) => {
                let Some(Value::Object(axis)) = timetable_row_times(table).unwrap() else {
                    panic!("retained datetime axis");
                };
                let zoned = runmat_value::zoned_datetime::ZonedArray::from_object(&axis)
                    .unwrap()
                    .unwrap();
                assert_eq!(zoned.zone(), ZONE);
                assert_eq!(zoned.shape(), [4, 1]);
                for index in 0..4 {
                    assert_eq!(
                        zoned.at(index).unwrap().unwrap().parts(),
                        (EPOCH, index as u32 + 3)
                    );
                }
                // The resident selector uses the same logical predicate
                // owner and can resolve the actual timetable row dimension.
                if verify_axis {
                    verify_resident_axis(runtime, table).await;
                }
            }
            Some(false) => {
                let Some(Value::Object(axis)) = timetable_row_times(table).unwrap() else {
                    panic!("retained duration axis");
                };
                assert!(axis.is_class(runmat_types::standard::DURATION));
                let Some(Value::Tensor(days)) =
                    axis.property(runmat_builtins::DURATION_DAYS_PROPERTY)
                else {
                    panic!("duration backing");
                };
                assert_eq!(days.shape(), [4, 1]);
                assert_eq!(
                    days.materialize_f64(),
                    [3., 4., 5., 6.].map(|seconds| seconds / 86_400.0)
                );
            }
        }
    }
}

async fn verify_resident_axis(runtime: &RuntimeContext, table: &ObjectInstance) {
    use crate::builtins::table::object::{
        table_paren_get_in_context, timetable_row_dimension_name,
    };
    use crate::object::{
        dispatch::call_object_operator_method_in_context,
        indexing::{ObjectSubscript, ObjectSubscriptPath},
        protocol::read_subscript_path_in_context,
    };
    let namespace =
        crate::call_builtin_async_in_context(runtime, "rowfilter", &[Value::Object(table.clone())])
            .await
            .unwrap();
    let name = timetable_row_dimension_name(table).unwrap();
    let axis = read_subscript_path_in_context(
        runtime,
        namespace.value().clone(),
        ObjectSubscriptPath::single(ObjectSubscript::member(name)),
        None,
    )
    .await
    .unwrap();
    let cutoff = crate::builtins::datetime::datetime_object_from_zoned_instants(
        Some(runtime),
        "UTC",
        &[runmat_value::zoned_datetime::PosixInstant::new(EPOCH, 4)],
    )
    .await
    .unwrap();
    let condition =
        call_object_operator_method_in_context(runtime, axis.value().clone(), "gt", cutoff)
            .await
            .unwrap();
    let selected = table_paren_get_in_context(
        Some(runtime),
        table,
        &Value::Cell(
            runmat_value::CellArray::new(vec![condition.value().clone(), Value::from("id")], 1, 2)
                .unwrap(),
        ),
    )
    .unwrap();
    let Value::Object(selected) = selected else {
        panic!("typed timetable subset")
    };
    assert!(selected.is_class(crate::builtins::table::TIMETABLE_CLASS));
    let Some(Value::Object(times)) =
        crate::builtins::table::timetable_row_times(&selected).unwrap()
    else {
        panic!("retained result row times");
    };
    let times = runmat_value::zoned_datetime::ZonedArray::from_object(&times)
        .unwrap()
        .unwrap();
    assert_eq!(times.shape(), [2, 1]);
    assert_eq!(times.at(0).unwrap().unwrap().parts(), (EPOCH, 5));
    assert_eq!(times.at(1).unwrap().unwrap().parts(), (EPOCH, 6));
}

async fn verify_filter(runtime: &RuntimeContext, paths: &Value) {
    use crate::object::{
        dispatch::call_object_operator_method_in_context as operate,
        indexing::{ObjectSubscript, ObjectSubscriptPath},
        protocol::read_subscript_path_in_context,
    };
    let call = crate::call_builtin_async_in_context;
    let ds = call(runtime, "parquetDatastore", std::slice::from_ref(paths))
        .await
        .unwrap();
    let filter = call(runtime, "rowfilter", &[ds.value().clone()])
        .await
        .unwrap();
    let mut selectors = Vec::new();
    for name in ["flag", "id", "event_time"] {
        let path = ObjectSubscriptPath::single(ObjectSubscript::member(name));
        selectors.push(
            read_subscript_path_in_context(runtime, filter.value().clone(), path, None)
                .await
                .unwrap(),
        );
    }
    let nonzero = operate(runtime, selectors[0].value().clone(), "ne", Value::Num(0.0))
        .await
        .unwrap();
    let zero = call(runtime, "not", &[nonzero.value().clone()])
        .await
        .unwrap();
    let exact = operate(
        runtime,
        selectors[1].value().clone(),
        "ne",
        Value::Int(IntValue::U64(FIRST + 3)),
    )
    .await
    .unwrap();
    let numeric = call(
        runtime,
        "and",
        &[zero.value().clone(), exact.value().clone()],
    )
    .await
    .unwrap();
    let cutoff = crate::builtins::datetime::datetime_object_from_zoned_instants(
        Some(runtime),
        "UTC",
        &[runmat_value::zoned_datetime::PosixInstant::new(EPOCH, 1)],
    )
    .await
    .unwrap();
    let later = operate(runtime, selectors[2].value().clone(), "gt", cutoff)
        .await
        .unwrap();
    let predicate = call(
        runtime,
        "and",
        &[numeric.value().clone(), later.value().clone()],
    )
    .await
    .unwrap();
    let filtered = call(
        runtime,
        "parquetDatastore",
        &[
            paths.clone(),
            Value::from("SelectedVariableNames"),
            names(&["note", "id"]),
            Value::from("RowFilter"),
            predicate.value().clone(),
        ],
    )
    .await
    .unwrap();
    let all = call(runtime, "readall", &[filtered.value().clone()])
        .await
        .unwrap();
    let preview = preview_table(runtime, &filtered).await;
    let tall = call(runtime, "tall", &[filtered.value().clone()])
        .await
        .unwrap();
    let suffix = call(runtime, "tail", &[tall.value().clone(), Value::Num(1.0)])
        .await
        .unwrap();
    let suffix = call(runtime, "gather", &[suffix.value().clone()])
        .await
        .unwrap();
    for (result, expected) in [
        (&all, &[4, 6][..]),
        (&preview, &[4, 6][..]),
        (&suffix, &[6][..]),
    ] {
        let Value::Object(table) = result.value() else {
            panic!("filtered table")
        };
        assert_eq!(
            crate::builtins::table::table_variable_names_from_object(table).unwrap(),
            ["note", "id"]
        );
        let data = crate::builtins::table::table_variables_ref(table)
            .unwrap()
            .unwrap();
        let Some(Value::Tensor(ids)) = data.fields.get("id") else {
            panic!("exact integer rows")
        };
        assert_eq!(ids.shape(), [expected.len(), 1]);
        for (i, expected) in expected.iter().enumerate() {
            assert_eq!(
                ids.numeric_value_at(i),
                Some(NumericScalar::U64(FIRST + *expected))
            );
        }
    }
    // Filtering does not merge physical boundaries. The first two row groups
    // or the first entire file have no matching rows but still advance.
    use crate::object::dispatch::call_method_or_member_index_with_fallback_in_context as method;
    for (mode, heights) in [("rowgroup", &[0, 0, 1, 1][..]), ("file", &[0, 2][..])] {
        let ds = call(
            runtime,
            "parquetDatastore",
            &[
                paths.clone(),
                Value::from("ReadSize"),
                Value::from(mode),
                Value::from("SelectedVariableNames"),
                names(&["note", "id"]),
                Value::from("RowFilter"),
                predicate.value().clone(),
            ],
        )
        .await
        .unwrap();
        let refused = method(
            runtime,
            ds.value().clone(),
            "read".into(),
            Vec::new(),
            2,
            None,
            None,
        )
        .await
        .unwrap_err();
        assert_eq!(
            refused.identifier(),
            Some("RunMat:parquetDatastore:ReadInfoUnavailable")
        );
        for &height in heights {
            let pending = method(
                runtime,
                ds.value().clone(),
                "hasdata".into(),
                Vec::new(),
                1,
                None,
                None,
            )
            .await
            .unwrap()
            .try_into_single()
            .unwrap();
            assert_eq!(pending.value(), &Value::Bool(true));
            let data = method(
                runtime,
                ds.value().clone(),
                "read".into(),
                Vec::new(),
                1,
                None,
                None,
            )
            .await
            .unwrap()
            .try_into_single()
            .unwrap();
            let Value::Object(data) = data.value() else {
                panic!("filtered read table")
            };
            assert_eq!(crate::builtins::table::table_height(data).unwrap(), height);
            assert_eq!(
                crate::builtins::table::table_variable_names_from_object(data).unwrap(),
                ["note", "id"]
            );
        }
        let pending = method(
            runtime,
            ds.value().clone(),
            "hasdata".into(),
            Vec::new(),
            1,
            None,
            None,
        )
        .await
        .unwrap()
        .try_into_single()
        .unwrap();
        assert_eq!(pending.value(), &Value::Bool(false));
    }
}

async fn verify_cursor(runtime: &RuntimeContext, paths: &Value) -> RootedValue {
    use crate::object::dispatch::call_method_or_member_index_with_fallback_in_context as method;
    use runmat_execution::{CancellationReason, CancellationSource};
    let owner = crate::call_builtin_async_in_context(
        runtime,
        "parquetDatastore",
        std::slice::from_ref(paths),
    )
    .await
    .unwrap();
    let alias = RootedValue::in_context(owner.value().clone(), runtime).unwrap();
    let hasdata = |value: Value| async move {
        let result = method(runtime, value, "hasdata".into(), Vec::new(), 1, None, None)
            .await
            .unwrap()
            .try_into_single()
            .unwrap();
        assert!(matches!(result.value(), Value::Bool(_)));
        matches!(result.value(), Value::Bool(true))
    };
    let first_id = |result: &RootedValue| {
        let Value::Object(rows) = result.value() else {
            panic!("Parquet rows")
        };
        let columns = crate::builtins::table::table_variables_ref(rows)
            .unwrap()
            .unwrap();
        let Some(Value::Tensor(ids)) = columns.fields.get("id") else {
            panic!("typed ids")
        };
        ids.numeric_value_at(0).unwrap()
    };
    assert!(hasdata(owner.value().clone()).await);
    let armed = CancellationSource::new();
    let cancelled = runtime.clone().with_cancellation_token(armed.token());
    let refused = cursor::methods::read_group(&cancelled, &alias, || {
        armed.cancel(CancellationReason::User);
    })
    .await
    .unwrap_err();
    assert!(crate::runtime_error::error_has_control_cancellation_origin(
        &refused
    ));
    let unverified_info =
        cursor::methods::read(Some(runtime.clone()), Some(2), alias.value().clone())
            .await
            .unwrap_err();
    assert_eq!(
        unverified_info.identifier(),
        Some("RunMat:parquetDatastore:ReadInfoUnavailable")
    );
    for expected in [0, 2, 4, 5] {
        let batch = cursor::methods::read_group(runtime, &alias, || {})
            .await
            .unwrap();
        assert_eq!(
            first_id(&batch),
            NumericScalar::from(IntValue::U64(FIRST + expected))
        );
        if expected == 0 {
            let selected = crate::class_registry::lookup_method(
                &PARQUET_DATASTORE_CLASS.owned(),
                &"readall".into(),
            )
            .expect("readall is a declared datastore method");
            assert_eq!(selected.0.function_name, "parquetDatastore.readall");
            let all = method(
                runtime,
                alias.value().clone(),
                "readall".into(),
                Vec::new(),
                1,
                None,
                None,
            )
            .await
            .unwrap()
            .try_into_single()
            .unwrap();
            assert_eq!(
                typed_ids(&all),
                (FIRST..FIRST + 7)
                    .map(NumericScalar::U64)
                    .collect::<Vec<_>>(),
            );
        }
    }
    assert!(!hasdata(owner.value().clone()).await);
    method(
        runtime,
        alias.value().clone(),
        "reset".into(),
        Vec::new(),
        0,
        None,
        None,
    )
    .await
    .unwrap();
    assert!(hasdata(owner.value().clone()).await);
    assert_eq!(
        first_id(
            &cursor::methods::read_group(runtime, &owner, || {})
                .await
                .unwrap()
        ),
        NumericScalar::from(IntValue::U64(FIRST))
    );
    let foreign = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    crate::call_builtin_async_in_context(&foreign, "parquetDatastore", std::slice::from_ref(paths))
        .await
        .unwrap();
    let refused = method(
        &foreign,
        alias.value().clone(),
        "hasdata".into(),
        Vec::new(),
        1,
        None,
        None,
    )
    .await
    .unwrap_err();
    assert_eq!(
        refused.identifier(),
        Some("RunMat:parquetDatastore:ForeignSession")
    );
    owner
}

async fn preview_table(runtime: &RuntimeContext, receiver: &RootedValue) -> RootedValue {
    crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
        runtime,
        receiver.value().clone(),
        "preview".into(),
        Vec::new(),
        1,
        None,
        None,
    )
    .await
    .unwrap()
    .try_into_single()
    .unwrap()
}

async fn verify_preview(runtime: &RuntimeContext) {
    let paths = names(&[
        "datasets/first.parquet",
        "datasets/second.parq",
        "preview-extra.parquet",
    ]);
    let ds = crate::call_builtin_async_in_context(runtime, "parquetDatastore", &[paths])
        .await
        .unwrap();
    let read = || cursor::methods::read_group(runtime, &ds, || {});
    let first = crate::call_builtin_async_in_context(runtime, "read", &[ds.value().clone()])
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&first),
        [FIRST, FIRST + 1].map(NumericScalar::U64)
    );
    let preview = preview_table(runtime, &ds).await;
    let function_preview =
        crate::call_builtin_async_in_context(runtime, "preview", &[ds.value().clone()])
            .await
            .unwrap();
    assert_eq!(typed_ids(&function_preview), typed_ids(&preview));
    assert_eq!(
        typed_ids(&preview),
        (FIRST..FIRST + 8)
            .map(NumericScalar::U64)
            .collect::<Vec<_>>()
    );
    let next = read().await.unwrap();
    assert_eq!(
        typed_ids(&next),
        [FIRST + 2, FIRST + 3].map(NumericScalar::U64)
    );
    for _ in 0..3 {
        read().await.unwrap();
    }
    assert_eq!(
        typed_ids(&preview_table(runtime, &ds).await),
        typed_ids(&preview)
    );
    assert_eq!(
        read().await.unwrap_err().identifier(),
        Some("RunMat:parquetDatastore:NoData")
    );
}

fn typed_ids(result: &RootedValue) -> Vec<NumericScalar> {
    let Value::Object(table) = result.value() else {
        panic!("Parquet table");
    };
    let variables = crate::builtins::table::table_variables_ref(table)
        .unwrap()
        .unwrap();
    let Some(Value::Tensor(ids)) = variables.fields.get("id") else {
        panic!("typed ids");
    };
    (0..ids.len())
        .map(|i| ids.numeric_value_at(i).unwrap())
        .collect()
}

async fn verify_numeric_cursor(runtime: &RuntimeContext, paths: &Value) {
    use crate::object::{
        dispatch::call_method_or_member_index_with_fallback_in_context as method,
        indexing::{ObjectSubscript, ObjectSubscriptPath},
        protocol::assign_subscript_path_in_context,
    };
    let ds = crate::call_builtin_async_in_context(
        runtime,
        "parquetDatastore",
        &[
            paths.clone(),
            Value::from("ReadSize"),
            Value::Num(3.0),
            Value::from("PartitionMethod"),
            Value::from("bytes"),
        ],
    )
    .await
    .unwrap();
    let call = |name: &'static str, outputs: usize| {
        method(
            runtime,
            ds.value().clone(),
            name.into(),
            Vec::new(),
            outputs,
            None,
            None,
        )
    };
    let assign_size = |value| {
        assign_subscript_path_in_context(
            runtime,
            ds.value().clone(),
            ObjectSubscriptPath::single(ObjectSubscript::member("ReadSize")),
            vec![value],
            None,
        )
    };
    for ids in [0..3, 3..6, 6..7] {
        let more = call("hasdata", 1).await.unwrap().try_into_single().unwrap();
        assert_eq!(more.value(), &Value::Bool(true));
        let result = call("read", 1).await.unwrap().try_into_single().unwrap();
        assert_eq!(
            typed_ids(&result),
            ids.map(|offset| NumericScalar::U64(FIRST + offset))
                .collect::<Vec<_>>()
        );
    }
    let more = call("hasdata", 1).await.unwrap().try_into_single().unwrap();
    assert_eq!(more.value(), &Value::Bool(false));
    let snapshot = cursor::snapshot(ds.value(), "test").unwrap();
    let pending = snapshot
        .parquet_datastore_cursor()
        .unwrap()
        .begin(&runtime.session_lease())
        .unwrap();
    let refused = assign_size(Value::from("rowgroup")).await.unwrap_err();
    assert_eq!(refused.identifier(), Some("RunMat:parquetDatastore:Busy"));
    drop(pending);
    assert_eq!(
        call("hasdata", 1)
            .await
            .unwrap()
            .try_into_single()
            .unwrap()
            .value(),
        &Value::Bool(false)
    );

    assign_size(Value::from("rowgroup")).await.unwrap();
    let first = call("read", 1).await.unwrap().try_into_single().unwrap();
    assert_eq!(
        typed_ids(&first),
        [FIRST, FIRST + 1].map(NumericScalar::U64)
    );
    assign_size(Value::Num(3.0)).await.unwrap();
    let first = call("read", 1).await.unwrap().try_into_single().unwrap();
    assert_eq!(
        typed_ids(&first),
        [FIRST, FIRST + 1, FIRST + 2].map(NumericScalar::U64)
    );
    assert!(assign_size(Value::Num(0.0)).await.is_err());
    assign_size(Value::Num(2.0)).await.unwrap();
    let next = call("read", 1).await.unwrap().try_into_single().unwrap();
    assert_eq!(
        typed_ids(&next),
        [FIRST + 3, FIRST + 4].map(NumericScalar::U64)
    );
}

async fn verify_empty_file(runtime: &RuntimeContext) {
    use crate::object::dispatch::call_method_or_member_index_with_fallback_in_context as method;
    let paths = names(&["empty.parquet", "datasets/first.parquet"]);
    for mode in ["file", "rowgroup"] {
        let ds = crate::call_builtin_async_in_context(
            runtime,
            "parquetDatastore",
            &[paths.clone(), Value::from("ReadSize"), Value::from(mode)],
        )
        .await
        .unwrap();
        let available = method(
            runtime,
            ds.value().clone(),
            "hasdata".into(),
            Vec::new(),
            1,
            None,
            None,
        )
        .await
        .unwrap()
        .try_into_single()
        .unwrap();
        assert_eq!(available.value(), &Value::Bool(true));
        let next = || cursor::methods::read_group(runtime, &ds, || {});
        let first = next().await.unwrap();
        if mode == "file" {
            let Value::Object(table) = first.value() else {
                panic!("typed empty Parquet table");
            };
            assert_eq!(crate::builtins::table::table_height(table).unwrap(), 0);
            assert!(typed_ids(&first).is_empty());
            assert_eq!(
                typed_ids(&next().await.unwrap()),
                [FIRST, FIRST + 1, FIRST + 2, FIRST + 3].map(NumericScalar::U64)
            );
        } else {
            // The valid empty file contains no physical row-group units.
            assert_eq!(
                typed_ids(&first),
                [FIRST, FIRST + 1].map(NumericScalar::U64)
            );
        }
    }
}

async fn verify_files_store(runtime: &RuntimeContext, base: &MemoryFsProvider) {
    use crate::object::{
        indexing::{ObjectSubscript, ObjectSubscriptPath},
        protocol::assign_subscript_path_in_context,
    };
    let call = crate::call_builtin_async_in_context;
    let ds = call(
        runtime,
        "parquetDatastore",
        &[Value::CharArray(runmat_value::CharArray::new_row(
            "datasets/first.parquet",
        ))],
    )
    .await
    .unwrap();
    let files = inventory_property(runtime, &ds, "Files").await.unwrap();
    assert_eq!(
        crate::builtins::table::parsing::string_list(files.value()).unwrap(),
        ["/data/datasets/first.parquet"]
    );
    let folders = inventory_property(runtime, &ds, "Folders").await.unwrap();
    assert_eq!(
        crate::builtins::table::parsing::string_list(folders.value()).unwrap(),
        ["/data/datasets"]
    );
    let variables = inventory_property(runtime, &ds, "VariableNames")
        .await
        .unwrap();
    let Value::Cell(cells) = variables.value() else {
        panic!("VariableNames must be a cell array of character vectors");
    };
    assert_eq!((cells.rows, cells.cols), (1, 5));
    assert_eq!(
        crate::builtins::table::parsing::string_list(variables.value()).unwrap(),
        ["id", "note", "event_time", "clock", "flag"]
    );
    let default_selected = inventory_property(runtime, &ds, "SelectedVariableNames")
        .await
        .unwrap();
    assert_eq!(variables.value(), default_selected.value());
    let original_plan = call(runtime, "tall", &[ds.value().clone()]).await.unwrap();
    let alias = RootedValue::in_context(ds.value().clone(), runtime).unwrap();
    let store = |field: &'static str, value| {
        assign_subscript_path_in_context(
            runtime,
            alias.value().clone(),
            ObjectSubscriptPath::single(ObjectSubscript::member(field)),
            vec![value],
            None,
        )
    };
    let read = || cursor::methods::read_group(runtime, &ds, || {});
    assert_eq!(
        typed_ids(&read().await.unwrap()),
        [FIRST, FIRST + 1].map(NumericScalar::U64)
    );
    store("VariableNamingRule", Value::from("preserve"))
        .await
        .unwrap();
    let preserved = inventory_property(runtime, &ds, "VariableNames")
        .await
        .unwrap();
    assert_eq!(preserved.value(), variables.value());
    assert!(store("VariableNames", names(&["not_enough"]))
        .await
        .is_err());
    assert!(store("SelectedVariableNames", names(&["unknown_column"]))
        .await
        .is_err());
    store(
        "VariableNames",
        names(&["id", "note", "When", "clock", "flag"]),
    )
    .await
    .unwrap();
    store("SelectedVariableNames", names(&["flag", "id"]))
        .await
        .unwrap();
    let selection = inventory_property(runtime, &ds, "SelectedVariableNames")
        .await
        .unwrap();
    assert_eq!(
        crate::builtins::table::parsing::string_list(selection.value()).unwrap(),
        ["flag", "id"]
    );

    let original = cursor::snapshot(ds.value(), "test").unwrap();
    let active = original
        .parquet_datastore_cursor()
        .unwrap()
        .begin(&runtime.session_lease())
        .unwrap();
    let error = store("Files", names(&["/data/preview-extra.parquet"]))
        .await
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:parquetDatastore:Busy"));
    drop(active);

    base.write(
        Path::new("/data/live-parquet-only.parquet"),
        b"not a pinned file",
    )
    .await
    .unwrap();
    assert!(store("Files", names(&["/data/live-parquet-only.parquet"]))
        .await
        .is_err());
    assert!(store(
        "Files",
        names(&["/data/preview-extra.parquet", "/data/mismatched.parquet"])
    )
    .await
    .is_err());
    assert_eq!(
        typed_ids(&read().await.unwrap()),
        [FIRST + 2, FIRST + 3].map(NumericScalar::U64)
    );

    let paths = ["/data/preview-extra.parquet", "/data/datasets/second.parq"];
    store("Files", names(&paths)).await.unwrap();
    assert_eq!(
        typed_ids(&read().await.unwrap()),
        [FIRST + 7, FIRST + 8, FIRST + 9].map(NumericScalar::U64)
    );

    let files = inventory_property(runtime, &ds, "Files").await.unwrap();
    assert_eq!(
        crate::builtins::table::parsing::string_list(files.value()).unwrap(),
        paths
    );
    let folders = inventory_property(runtime, &ds, "Folders").await.unwrap();
    let Value::Cell(cell) = folders.value() else {
        panic!("Folders must be a column of character vectors");
    };
    assert_eq!((cell.rows, cell.cols), (2, 1));
    assert_eq!(
        crate::builtins::table::parsing::string_list(folders.value()).unwrap(),
        ["/data", "/data/datasets"]
    );
    assert!(store("Folders", names(&["/data/datasets"])).await.is_err());
    let output = call(runtime, "gather", &[original_plan.value().clone()])
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&output),
        [FIRST, FIRST + 1, FIRST + 2, FIRST + 3].map(NumericScalar::U64)
    );
}

async fn inventory_property(
    runtime: &RuntimeContext,
    datastore: &RootedValue,
    name: &'static str,
) -> BuiltinResult<RootedValue> {
    use crate::object::{
        indexing::{ObjectSubscript, ObjectSubscriptPath},
        protocol::read_subscript_path_in_context,
    };
    read_subscript_path_in_context(
        runtime,
        datastore.value().clone(),
        ObjectSubscriptPath::single(ObjectSubscript::member(name)),
        None,
    )
    .await
}

#[test]
fn pinned_parquet_tail_crosses_files_and_row_groups_without_losing_integer_types() {
    let _lock = runmat_filesystem::provider_override_lock();
    let base = Arc::new(MemoryFsProvider::with_current_dir("/data"));
    let _base = runmat_filesystem::replace_provider(base.clone());
    let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let first = encoded(&[
        group(
            &[FIRST, FIRST + 1],
            vec!["x".repeat(300_000), "early".to_owned()],
        ),
        group(
            &[FIRST + 2, FIRST + 3],
            vec!["three".to_owned(), "four".to_owned()],
        ),
    ]);
    let second = encoded(&[
        group(&[FIRST + 4], vec!["five".to_owned()]),
        group(
            &[FIRST + 5, FIRST + 6],
            vec!["six".to_owned(), "seven".to_owned()],
        ),
    ]);
    let extents = [first.len() as u64, second.len() as u64];
    let mismatched = encoded(&[group(&[FIRST + 7], vec!["eight".to_owned()])
        .project(&[0])
        .unwrap()]);
    let archive = encoded(&[group(&[FIRST + 8], vec!["archive".to_owned()])]);
    let extra = encoded(&[group(
        &[FIRST + 7, FIRST + 8, FIRST + 9],
        vec!["extra".to_owned(); 3],
    )]);
    let empty = encoded(&[group(&[], Vec::new())]);
    let categories_a = encoded(&[
        categorical_group(&[Some("β"), None]),
        categorical_group(&[Some("blue")]),
    ]);
    let categories_b = encoded(&[
        categorical_group(&[Some("blue"), Some("green")]),
        categorical_group(&[Some("blue"), None]),
    ]);
    block_on(async {
        let mut entries = Vec::new();
        for (path, bytes) in [
            ("/data/datasets/first.parquet", first),
            ("/data/datasets/second.parq", second),
            ("/data/datasets/ignore.txt", b"not a dataset".to_vec()),
            ("/data/datasets/sub/archive.rmparq", archive),
            ("/data/mismatched.parquet", mismatched),
            ("/data/preview-extra.parquet", extra),
            ("/data/empty.parquet", empty),
            ("/data/categories-a.parquet", categories_a),
            ("/data/categories-b.parquet", categories_b),
        ] {
            let version = base
                .publish_output(Path::new(path), &bytes, None)
                .await
                .unwrap();
            entries.push(PinnedEntry {
                path: path.to_owned(),
                content: PinnedContent::File {
                    version_id: version,
                    size: bytes.len() as u64,
                },
            });
        }
        let first_version = match &entries[0].content {
            PinnedContent::File { version_id, .. } => version_id.clone(),
            _ => unreachable!(),
        };
        let manifest = InputManifest {
            snapshot_id: "parquet-fixture".into(),
            entries,
        };
        let provider = Arc::new(PinnedFsProvider::new(base.clone(), manifest.clone()).unwrap());
        let selected = scope.pinned(provider).unwrap();
        let (cursor, file_set) = selected
            .run(async {
                verify_categorical_cursor(&runtime).await;
                let paths = Value::StringArray(
                    StringArray::new(
                        vec![
                            "datasets/first.parquet".to_owned(),
                            "datasets/second.parq".to_owned(),
                        ],
                        vec![2, 1],
                    )
                    .unwrap(),
                );
                let call = crate::call_builtin_async_in_context;
                for size in [
                    Value::from("rowgroup"),
                    Value::from("file"),
                    Value::Num(1.0),
                ] {
                    let ds = call(
                        &runtime,
                        "parquetDatastore",
                        &[paths.clone(), Value::from("ReadSize"), size],
                    )
                    .await
                    .unwrap();
                    let tall = call(&runtime, "tall", &[ds.value().clone()]).await.unwrap();
                    let suffix = call(&runtime, "tail", &[tall.value().clone(), Value::Num(4.0)])
                        .await
                        .unwrap();
                    let result = call(&runtime, "gather", &[suffix.value().clone()])
                        .await
                        .unwrap();
                    let Value::Object(table) = result.value() else {
                        panic!("Parquet suffix table");
                    };
                    let variables = crate::builtins::table::table_variables_ref(table)
                        .unwrap()
                        .unwrap();
                    let Some(Value::Tensor(ids)) = variables.fields.get("id") else {
                        panic!("typed ids");
                    };
                    assert_eq!(ids.shape(), [4, 1]);
                    for (index, id) in (FIRST + 3..=FIRST + 6).enumerate() {
                        assert_eq!(
                            ids.numeric_value_at(index),
                            Some(NumericScalar::from(IntValue::U64(id)))
                        );
                    }
                }
                verify_projection(&runtime, &paths).await;
                verify_filter(&runtime, &paths).await;
                verify_preview(&runtime).await;
                verify_numeric_cursor(&runtime, &paths).await;
                verify_empty_file(&runtime).await;
                verify_files_store(&runtime, &base).await;
                verify_file_set_input(&runtime).await;
                let cell_paths = Value::Cell(
                    runmat_value::CellArray::new(
                        ["datasets/first.parquet", "datasets/second.parq"]
                            .into_iter()
                            .map(runmat_value::CharArray::new_row)
                            .map(Value::CharArray)
                            .collect(),
                        2,
                        1,
                    )
                    .unwrap(),
                );
                let cursor = verify_cursor(&runtime, &cell_paths).await;
                let folder = call(&runtime, "parquetDatastore", &[Value::from("datasets")])
                    .await
                    .unwrap();
                let result = call(&runtime, "readall", &[folder.value().clone()])
                    .await
                    .unwrap();
                let Value::Object(result) = result.value() else {
                    panic!("selected Parquet folder");
                };
                assert_eq!(crate::builtins::table::table_height(result).unwrap(), 7);
                let variables = crate::builtins::table::table_variables_ref(result)
                    .unwrap()
                    .unwrap();
                let Some(Value::Tensor(ids)) = variables.fields.get("id") else {
                    panic!("selected Parquet folder preserves physical integer storage");
                };
                for (row, expected) in (FIRST..=FIRST + 6).enumerate() {
                    assert_eq!(
                        ids.numeric_value_at(row),
                        Some(NumericScalar::from(IntValue::U64(expected))),
                        "readall retains selected file and physical row-group order"
                    );
                }
                let recursive = call(
                    &runtime,
                    "parquetDatastore",
                    &[
                        Value::from("datasets"),
                        Value::from("IncludeSubfolders"),
                        Value::Bool(true),
                        Value::from("FileExtensions"),
                        Value::from(".rmparq"),
                        Value::from("SelectedVariableNames"),
                        names(&["id"]),
                    ],
                )
                .await
                .unwrap();
                let archive =
                    crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                        &runtime,
                        recursive.value().clone(),
                        "read".into(),
                        Vec::new(),
                        1,
                        None,
                        None,
                    )
                    .await
                    .unwrap()
                    .try_into_single()
                    .unwrap();
                let Value::Object(archive) = archive.value() else {
                    panic!("selected custom file extension")
                };
                let archive = crate::builtins::table::table_variables_ref(archive)
                    .unwrap()
                    .unwrap();
                let Some(Value::Tensor(ids)) = archive.fields.get("id") else {
                    panic!("archive id column")
                };
                assert_eq!(ids.shape(), &[1, 1]);
                assert_eq!(ids.numeric_value_at(0), Some(NumericScalar::U64(FIRST + 8)));
                base.write(
                    Path::new("/data/datasets/sub/archive-not-pinned.rmparq"),
                    b"not in the selected directory inventory",
                )
                .await
                .unwrap();
                let wildcard = call(
                    &runtime,
                    "parquetDatastore",
                    &[
                        Value::from("data*/s*/arch*.rmparq"),
                        Value::from("FileExtensions"),
                        Value::from(".rmparq"),
                        Value::from("SelectedVariableNames"),
                        names(&["id"]),
                    ],
                )
                .await
                .unwrap();
                let files = inventory_property(&runtime, &wildcard, "Files")
                    .await
                    .unwrap();
                assert_eq!(
                    crate::builtins::table::parsing::string_list(files.value()).unwrap(),
                    ["/data/datasets/sub/archive.rmparq"]
                );
                let wildcard = call(&runtime, "readall", &[wildcard.value().clone()])
                    .await
                    .unwrap();
                assert_eq!(typed_ids(&wildcard), [NumericScalar::U64(FIRST + 8)]);
                let different = names(&["datasets/first.parquet", "mismatched.parquet"]);
                let ds = call(&runtime, "parquetDatastore", &[different])
                    .await
                    .unwrap();
                let tall = call(&runtime, "tall", &[ds.value().clone()]).await.unwrap();
                let error = call(&runtime, "gather", &[tall.value().clone()])
                    .await
                    .unwrap_err();
                assert!(error.message().contains("first pinned input"));
                // A selected input disappearing before replay must fail even if
                // the only requested result row resides in the other file.
                let ds = call(&runtime, "parquetDatastore", &[paths]).await.unwrap();
                let rejected = call(
                    &runtime,
                    "readall",
                    &[
                        ds.value().clone(),
                        Value::from("UseParallel"),
                        Value::Bool(true),
                    ],
                )
                .await
                .unwrap_err();
                assert_eq!(
                    rejected.identifier(),
                    Some("RunMat:readall:ParallelUnavailable")
                );
                assert!(rejected
                    .message()
                    .contains("selected bounded Parquet worker pool"));
                assert!(matches!(
                    std::error::Error::source(&rejected).and_then(
                        |source| source.downcast_ref::<crate::execution::ExecutionServiceError>()
                    ),
                    Some(crate::execution::ExecutionServiceError::Infrastructure(message))
                        if message.contains("no bounded local Parquet workers")
                ));
                let tall = call(&runtime, "tall", &[ds.value().clone()]).await.unwrap();
                let suffix = call(&runtime, "tail", &[tall.value().clone(), Value::Num(1.0)])
                    .await
                    .unwrap();
                base.remove_output(Path::new("/data/datasets/first.parquet"), &first_version)
                    .await
                    .unwrap();
                base.write(
                    Path::new("/data/datasets/first.parquet"),
                    b"not the pinned version",
                )
                .await
                .unwrap();
                assert!(call(&runtime, "gather", &[suffix.value().clone()])
                    .await
                    .is_err());
                assert!(call(&runtime, "readall", &[ds.value().clone()])
                    .await
                    .is_err());
                // Inventory readback does not open the removed Parquet blob.
                let files = inventory_property(&runtime, &ds, "Files").await.unwrap();
                assert_eq!(
                    crate::builtins::table::parsing::string_list(files.value()).unwrap(),
                    ["/data/datasets/first.parquet", "/data/datasets/second.parq"]
                );
                // The first selected blob has been removed and its live path
                // replaced. FileSet reads inventory metadata, never blob data.
                let file_set = verify_file_set(&runtime, extents).await;
                (cursor, file_set)
            })
            .await
            .unwrap();
        let error = inventory_property(&runtime, &cursor, "Files")
            .await
            .unwrap_err();
        assert_eq!(
            error.identifier(),
            Some("RunMat:parquetDatastore:InventoryUnavailable")
        );
        let replacement = scope
            .pinned(Arc::new(
                PinnedFsProvider::new(base.clone(), manifest).unwrap(),
            ))
            .unwrap();
        replacement
            .run(async {
                let error =
                    crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                        &runtime,
                        cursor.value().clone(),
                        "readall".into(),
                        Vec::new(),
                        1,
                        None,
                        None,
                    )
                    .await
                    .unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
                let error =
                    crate::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                        &runtime,
                        cursor.value().clone(),
                        "reset".into(),
                        Vec::new(),
                        0,
                        None,
                        None,
                    )
                    .await
                    .unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
                let error = inventory_property(&runtime, &cursor, "Folders")
                    .await
                    .unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
                let error = super::super::file_set::reset(&runtime, file_set.value()).unwrap_err();
                assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
            })
            .await
            .unwrap();
    });
}

async fn verify_file_set_input(runtime: &RuntimeContext) {
    use super::super::file_set;
    let call = crate::call_builtin_async_in_context;
    let scalar = call(
        runtime,
        "matlab.io.datastore.FileSet",
        &[Value::from("datasets/second.parq")],
    )
    .await
    .unwrap();
    let scalar_ds = call(runtime, "parquetDatastore", &[scalar.value().clone()])
        .await
        .unwrap();
    drop(scalar);
    let scalar_rows = call(runtime, "readall", &[scalar_ds.value().clone()])
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&scalar_rows),
        [FIRST + 4, FIRST + 5, FIRST + 6].map(NumericScalar::U64)
    );
    let files = call(
        runtime,
        "matlab.io.datastore.FileSet",
        &[names(&["datasets/first.parquet", "datasets/second.parq"])],
    )
    .await
    .unwrap();
    let refused = call(
        runtime,
        "parquetDatastore",
        &[
            files.value().clone(),
            Value::from("IncludeSubfolders"),
            Value::Bool(true),
        ],
    )
    .await
    .unwrap_err();
    assert_eq!(
        refused.identifier(),
        Some("RunMat:parquetDatastore:FileSetLocationOptionsUnavailable")
    );
    let ds = call(runtime, "parquetDatastore", &[files.value().clone()])
        .await
        .unwrap();
    let tall = call(runtime, "tall", &[ds.value().clone()]).await.unwrap();
    let suffix = call(runtime, "tail", &[tall.value().clone(), Value::Num(2.0)])
        .await
        .unwrap();
    let gathered = call(runtime, "gather", &[suffix.value().clone()])
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&gathered),
        [FIRST + 5, FIRST + 6].map(NumericScalar::U64)
    );
    let first = cursor::methods::read_group(runtime, &ds, || {})
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&first),
        [FIRST, FIRST + 1].map(NumericScalar::U64)
    );
    assert_eq!(file_set::progress(runtime, files.value()).unwrap().read, 0);
    let first = file_set::next_file(runtime, files.value()).unwrap();
    assert_eq!(first.filename, Path::new("/data/datasets/first.parquet"));
    let next = cursor::methods::read_group(runtime, &ds, || {})
        .await
        .unwrap();
    assert_eq!(
        typed_ids(&next),
        [FIRST + 2, FIRST + 3].map(NumericScalar::U64)
    );
    let err = call(runtime, "parquetDatastore", &[files.value().clone()])
        .await
        .unwrap_err();
    assert_eq!(
        err.identifier(),
        Some("RunMat:parquetDatastore:AdvancedFileSetUnavailable")
    );
    assert_eq!(file_set::progress(runtime, files.value()).unwrap().read, 1);
}

async fn verify_file_set(runtime: &RuntimeContext, extents: [u64; 2]) -> RootedValue {
    use super::super::file_set;
    let set = crate::call_builtin_async_in_context(
        runtime,
        "matlab.io.datastore.FileSet",
        &[names(&["datasets/first.parquet", "datasets/second.parq"])],
    )
    .await
    .unwrap();
    let alias = set.value().clone();
    let progress = file_set::progress(runtime, set.value()).unwrap();
    assert_eq!(
        (progress.total, progress.read, progress.fraction()),
        (2, 0, 0.0)
    );
    assert!(progress.has_next());

    let first = file_set::next_file(runtime, &alias).unwrap();
    assert_eq!(first.filename, Path::new("/data/datasets/first.parquet"));
    assert_eq!(first.file_size, extents[0]);
    assert_eq!(
        file_set::progress(runtime, set.value()).unwrap().fraction(),
        0.5
    );

    let foreign = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let err = file_set::next_file(&foreign, &alias).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:FileSet:ForeignSession"));

    let second = file_set::next_file(runtime, set.value()).unwrap();
    assert_eq!(second.filename, Path::new("/data/datasets/second.parq"));
    assert_eq!(second.file_size, extents[1]);
    let finished = file_set::progress(runtime, &alias).unwrap();
    assert_eq!(
        (finished.total, finished.read, finished.fraction()),
        (2, 2, 1.0)
    );
    assert!(!finished.has_next());
    let err = file_set::next_file(runtime, set.value()).unwrap_err();
    assert_eq!(err.identifier(), Some("RunMat:FileSet:EndOfInput"));
    file_set::reset(runtime, &alias).unwrap();
    assert_eq!(file_set::next_file(runtime, set.value()).unwrap(), first);
    set
}
