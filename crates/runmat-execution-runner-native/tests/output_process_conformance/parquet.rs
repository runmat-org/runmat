use super::*;

#[path = "parquet_ranges.rs"]
mod ranges;

const FILE_A: &str = "/parquet/a.parquet";
const FILE_B: &str = "/parquet/b.parquet";
const FILE_WAVE: [&str; 2] = [FILE_A, FILE_B];
const FIRST_FILE_WAVE: [&str; 2] = [FILE_B, FILE_B];

#[allow(clippy::await_holding_lock)]
pub(super) async fn witness() {
    if !cfg!(any(target_os = "linux", windows)) {
        let root = tempfile::tempdir().unwrap();
        let mut config = NativeExecutionConfig::for_current_executable().unwrap();
        config.store_root = root.path().join("driver");
        let service = NativeExecutionService::new(config)
            .unwrap()
            .with_selected_parquet_worker();
        assert!(service.selected_parquet_pool().is_err());
        return;
    }
    use runmat_filesystem::{
        pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
        CapturedReadScope, FsProvider, MemoryFsProvider,
    };
    use runmat_runtime::{call_builtin_async_in_context, context::RuntimeContext};
    use std::{path::Path, sync::Arc};

    let root = tempfile::tempdir().unwrap();
    let mut config = NativeExecutionConfig::for_current_executable().unwrap();
    config.store_root = root.path().join("driver");
    config.max_workers = 2;
    config.local_cpu_capacity_millicores = None;
    config.local_memory_capacity_bytes = None;
    let execution = Rc::new(
        NativeExecutionService::new(config)
            .unwrap()
            .with_selected_parquet_worker(),
    );
    let pool = execution
        .ensure_pool(PoolRequest {
            num_threads: None,
            backend: Some(runmat_execution::PoolBackend::LocalProcesses),
            workers: Some(2),
        })
        .unwrap();
    assert_eq!(execution.selected_parquet_pool().unwrap(), pool);
    let runtime = RuntimeContext::new(execution.clone());
    let _lock = runmat_filesystem::provider_override_lock();
    let base = Arc::new(MemoryFsProvider::with_current_dir("/parquet"));
    base.create_dir_all(Path::new("/parquet")).await.unwrap();
    let _selected_provider = runmat_filesystem::replace_provider(base.clone());
    let call = call_builtin_async_in_context;
    let mut selected = Vec::new();
    let mut largest_file = 0_usize;
    for (file, data, days) in [
        ("a", vec![1.0, 2.0, 3.0], vec![0.375, 0.125, 0.375]),
        ("b", vec![101.0, 102.0], vec![0.625, 0.25]),
    ] {
        // Each file-mode partition has multiple physical batches. The real
        // parent must consume them in order and still settle both workers.
        let row_groups = Value::Tensor(
            runmat_value::Tensor::new(vec![1.0, (data.len() - 1) as f64], vec![1, 2]).unwrap(),
        );
        let shape = vec![data.len(), 1];
        let mut category = runmat_value::UnboundedObjectBuilder::with_property_capacity(
            runmat_types::standard::CATEGORICAL,
            4,
        );
        category.insert(
            "Codes".into(),
            Value::Tensor(
                runmat_value::Tensor::new(
                    (0..data.len()).map(|row| (1 + row % 2) as f64).collect(),
                    shape.clone(),
                )
                .unwrap(),
            ),
        );
        category.insert(
            "Categories".into(),
            Value::StringArray(
                runmat_value::StringArray::new(vec!["low".into(), "high".into()], vec![1, 2])
                    .unwrap(),
            ),
        );
        category.insert("Ordinal".into(), Value::Bool(true));
        category.insert("Protected".into(), Value::Bool(true));
        let axis = Value::Tensor(runmat_value::Tensor::new(days, shape.clone()).unwrap());
        let axis = call(&runtime, "days", &[axis]).await.unwrap();
        let single = data
            .iter()
            .map(|&number| {
                if number == 1.0 {
                    -0.0
                } else if number == 101.0 {
                    f32::from_bits(1)
                } else {
                    number as f32 / 8.0
                }
            })
            .collect();
        let single = Value::Tensor(runmat_value::Tensor::from_f32(single, shape.clone()).unwrap());
        let column = Value::Tensor(runmat_value::Tensor::new(data, shape).unwrap());
        let table = call(
            &runtime,
            "table",
            &[
                column,
                Value::Object(category.finish()),
                axis.value().clone(),
                single,
            ],
        )
        .await
        .unwrap();
        let temp = format!("/parquet/stage-{file}.parquet");
        call(
            &runtime,
            "parquetwrite",
            &[
                Value::from(temp.as_str()),
                table.value().clone(),
                Value::from("RowGroupHeights"),
                row_groups,
            ],
        )
        .await
        .unwrap();
        let info = call(&runtime, "parquetinfo", &[Value::from(temp.as_str())])
            .await
            .unwrap();
        let Value::Struct(info) = info.value() else {
            panic!("expected Parquet metadata");
        };
        assert_eq!(info.fields.get("NumRowGroups"), Some(&Value::Num(2.0)));
        let bytes = base.read(Path::new(&temp)).await.unwrap();
        largest_file = largest_file.max(bytes.len());
        let path = format!("/parquet/{file}.parquet");
        let version_id = base
            .publish_output(Path::new(&path), &bytes, None)
            .await
            .unwrap();
        selected.push(PinnedEntry {
            path,
            content: PinnedContent::File {
                version_id,
                size: bytes.len() as u64,
            },
        });
    }
    let ranges = Arc::new(ranges::RangeProvider {
        base: base.clone(),
        pause: Default::default(),
    });
    let _range_only_provider = runmat_filesystem::replace_provider(ranges.clone());
    let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let input = Arc::new(
        PinnedFsProvider::new(
            ranges.clone(),
            InputManifest {
                snapshot_id: "parquet-native-conformance".into(),
                entries: selected,
            },
        )
        .unwrap(),
    );
    let pinned = scope.pinned(input).unwrap();
    let (datastore, serial_table) = pinned
        .run(async {
            let ordered = Value::StringArray(
                runmat_value::StringArray::new(
                    vec!["b.parquet".into(), "a.parquet".into()],
                    vec![2, 1],
                )
                .unwrap(),
            );
            let file_set = call(&runtime, "matlab.io.datastore.FileSet", &[ordered])
                .await
                .unwrap();
            let datastore = call(
                &runtime,
                "parquetDatastore",
                &[
                    file_set.value().clone(),
                    Value::from("PartitionMethod"),
                    Value::from("file"),
                    Value::from("ReadSize"),
                    Value::from("file"),
                ],
            )
            .await
            .unwrap();
            let serial_table = call(
                &runtime,
                "readall",
                &[
                    datastore.value().clone(),
                    Value::from("UseParallel"),
                    Value::Bool(false),
                ],
            )
            .await
            .unwrap();
            let parallel = call(
                &runtime,
                "readall",
                &[
                    datastore.value().clone(),
                    Value::from("UseParallel"),
                    Value::Bool(true),
                ],
            )
            .await
            .unwrap();
            assert_eq!(parallel.value(), serial_table.value());
            let method =
                runmat_runtime::object::dispatch::call_method_or_member_index_with_fallback_in_context(
                    &runtime,
                    datastore.value().clone(),
                    "readall".into(),
                    vec![Value::from("UseParallel"), Value::Bool(true)],
                    1,
                    None,
                    None,
                )
                .await
                .unwrap()
                .try_into_single()
                .unwrap();
            assert_eq!(method.value(), serial_table.value());
            let Value::Object(table) = parallel.value() else {
                panic!("typed table")
            };
            let Some(Value::Struct(columns)) = table.property("__table_variables") else {
                panic!("table columns");
            };
            let Some(Value::Tensor(numbers)) = columns.fields.get("Var1") else {
                panic!("numeric worker column");
            };
            assert_eq!(numbers.shape(), &[5, 1]);
            for (row, expected) in [101.0, 102.0, 1.0, 2.0, 3.0].into_iter().enumerate() {
                assert_eq!(
                    numbers.numeric_value_at(row),
                    Some(runmat_value::NumericScalar::F64(expected))
                );
            }
            let Some(Value::Tensor(single)) = columns.fields.get("Var4") else {
                panic!("single worker column");
            };
            assert_eq!(single.shape(), &[5, 1]);
            let single = single.as_f32_slice().expect("Parquet FLOAT must stay single");
            let expected = [f32::from_bits(1), 12.75, -0.0, 0.25, 0.375];
            for (&actual, expected) in single.iter().zip(expected) {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
            let Some(Value::Object(category)) = columns.fields.get("Var2") else {
                panic!("ordered categorical worker column");
            };
            assert!(category.is_class(runmat_types::standard::CATEGORICAL));
            assert_eq!(category.property("Ordinal"), Some(&Value::Bool(true)));
            assert_eq!(category.property("Protected"), Some(&Value::Bool(true)));
            let Some(Value::Tensor(codes)) = category.property("Codes") else {
                panic!("ordered categorical worker codes");
            };
            assert_eq!(codes.shape(), &[5, 1]);
            for (row, expected) in [1.0, 2.0, 1.0, 2.0, 1.0].into_iter().enumerate() {
                assert_eq!(
                    codes.numeric_value_at(row),
                    Some(runmat_value::NumericScalar::F64(expected))
                );
            }
            let selected_variables = Value::StringArray(
                runmat_value::StringArray::new(vec!["Var2".into(), "Var1".into()], vec![1, 2])
                    .unwrap(),
            );
            let timed = call(
                &runtime,
                "parquetDatastore",
                &[
                    file_set.value().clone(),
                    Value::from("OutputType"),
                    Value::from("timetable"),
                    Value::from("RowTimes"),
                    Value::from("Var3"),
                    Value::from("SelectedVariableNames"),
                    selected_variables,
                ],
            )
            .await
            .unwrap();
            let read_timed = |parallel| {
                let runtime = &runtime;
                let args = [
                    timed.value().clone(),
                    Value::from("UseParallel"),
                    Value::Bool(parallel),
                ];
                async move { call(runtime, "readall", &args).await.unwrap() }
            };
            let serial = read_timed(false).await;
            let parallel = read_timed(true).await;
            assert_eq!(parallel.value(), serial.value());
            let Value::Object(timetable) = parallel.value() else {
                panic!("typed timetable");
            };
            assert!(timetable.is_class(runmat_types::standard::TIMETABLE));
            let Some(Value::Struct(properties)) = timetable.property("Properties") else {
                panic!("timetable properties");
            };
            let Some(Value::StringArray(names)) = properties.fields.get("VariableNames") else {
                panic!("selected variables");
            };
            assert_eq!(names.data().iter().map(|name| name.as_str()).collect::<Vec<_>>(), [Some("Var2"), Some("Var1")]);
            let axis = call(&runtime, "days", &[properties.fields["RowTimes"].clone()])
                .await
                .unwrap();
            let Value::Tensor(days) = axis.value() else {
                panic!("typed duration row times");
            };
            assert_eq!(days.shape(), &[5, 1]);
            assert_eq!(days.as_f64_slice().unwrap(), &[0.625, 0.25, 0.375, 0.125, 0.375]);
            for (label, method, read_size, block, first_wave) in [
                (
                    "byte partition coalesces both groups of each file",
                    "bytes",
                    Value::from("rowgroup"),
                    largest_file as f64,
                    FILE_WAVE,
                ),
                (
                    "byte partition keeps the groups separate under a small BlockSize",
                    "bytes",
                    Value::from("rowgroup"),
                    1.0,
                    FIRST_FILE_WAVE,
                ),
                (
                    "explicit row-group partition admits numeric ReadSize",
                    "rowgroup",
                    Value::Num(1.0),
                    largest_file as f64,
                    FIRST_FILE_WAVE,
                ),
            ] {
                let ds = call(
                    &runtime,
                    "parquetDatastore",
                    &[
                        file_set.value().clone(),
                        Value::from("PartitionMethod"),
                        Value::from(method),
                        Value::from("ReadSize"),
                        read_size,
                        Value::from("BlockSize"),
                        Value::Num(block),
                    ],
                )
                .await
                .unwrap_or_else(|error| panic!("{label}: {error}"));
                let args = [
                    ds.value().clone(),
                    Value::from("UseParallel"),
                    Value::Bool(true),
                ];
                let (result, ()) = ranges::during_worker_reads(
                    &ranges,
                    label,
                    first_wave,
                    call(&runtime, "readall", &args),
                    std::future::ready(()),
                )
                .await;
                let table = result.unwrap_or_else(|error| panic!("{label}: {error}"));
                assert_eq!(table.value(), serial_table.value(), "{label}: serial result");
            }
            (datastore, serial_table)
        })
        .await
        .unwrap();
    let parallel_args = [
        datastore.value().clone(),
        Value::from("UseParallel"),
        Value::Bool(true),
    ];
    let (retired, smaller) = ranges::during_worker_reads(
        &ranges,
        "resize selected pool during reads",
        FILE_WAVE,
        pinned.run(call(&runtime, "readall", &parallel_args)),
        async {
            // Resize retires the handle generation without cancelling the
            // entire scheduler scope. An old read must not join the new pool.
            execution
                .ensure_pool(PoolRequest {
                    num_threads: None,
                    backend: Some(runmat_execution::PoolBackend::LocalProcesses),
                    workers: Some(1),
                })
                .unwrap()
        },
    )
    .await;
    assert_eq!(smaller.workers, 1);
    assert_ne!(smaller.handle, pool.handle);
    let error = retired.unwrap().unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:parallel:UnknownHandle"));
    // A new invocation may use the replacement once the original attempts
    // have settled. It receives the same exact inputs, not a partial result.
    let replacement = execution
        .ensure_pool(PoolRequest {
            num_threads: None,
            backend: Some(runmat_execution::PoolBackend::LocalProcesses),
            workers: Some(2),
        })
        .unwrap_or_else(|error| panic!("restore two local Parquet workers after shrink: {error}"));
    assert_ne!(replacement.handle, pool.handle);
    assert_ne!(replacement.handle, smaller.handle);
    assert_eq!(replacement.workers, 2);
    assert_eq!(execution.current_pool().unwrap(), Some(replacement.clone()));
    for retired in [&pool.handle, &smaller.handle] {
        assert!(matches!(
            execution.check_selected_parquet_pool(retired),
            Err(ExecutionServiceError::UnknownHandle)
        ));
    }
    let replacement_table = pinned
        .run(call(&runtime, "readall", &parallel_args))
        .await
        .unwrap()
        .unwrap_or_else(|error| panic!("read Parquet on the replacement pool generation: {error}"));
    assert_eq!(replacement_table.value(), serial_table.value());
    // MemoryFs exposes only the current revision. Retire b's exact captured
    // version after both reads succeed. The live replacement is valid
    // Parquet with the same schema, so a live fallback would succeed wrongly.
    let new_bytes = base
        .read(Path::new("/parquet/stage-a.parquet"))
        .await
        .unwrap();
    let (failed_range, ()) = ranges::during_worker_reads(
        &ranges,
        "retire a selected revision during reads",
        FILE_WAVE,
        pinned.run(call(&runtime, "readall", &parallel_args)),
        async {
            base.write(Path::new("/parquet/b.parquet"), &new_bytes)
                .await
                .unwrap()
        },
    )
    .await;
    let error = failed_range.unwrap().unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:readall:ParquetInput"));
    assert!(std::error::Error::source(&error)
        .and_then(|source| source.downcast_ref::<std::io::Error>())
        .is_some_and(|source| source.kind() == std::io::ErrorKind::NotFound));
    pinned
        .run(async {
            for parallel in [false, true] {
                let refused = call(
                    &runtime,
                    "readall",
                    &[
                        datastore.value().clone(),
                        Value::from("UseParallel"),
                        Value::Bool(parallel),
                    ],
                )
                .await
                .unwrap_err();
                assert!(
                    std::error::Error::source(&refused)
                        .and_then(|source| source.downcast_ref::<std::io::Error>())
                        .is_some_and(|source| source.kind() == std::io::ErrorKind::NotFound),
                    "UseParallel={parallel}: {refused}",
                );
            }
        })
        .await
        .unwrap();
    execution.close_pool(&replacement.handle).unwrap();
}
