use super::*;

pub(super) async fn witness() {
    if !cfg!(any(target_os = "linux", windows)) {
        let root = tempfile::tempdir().unwrap();
        let mut config = NativeExecutionConfig::for_current_executable().unwrap();
        config.store_root = root.path().join("driver");
        let service = NativeExecutionService::new(config)
            .unwrap()
            .with_selected_parquet_worker();
        assert!(service.selected_parquet_worker_count().is_err());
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
            backend: Some(runmat_execution::PoolBackend::LocalProcesses),
            workers: Some(2),
        })
        .unwrap();
    assert_eq!(execution.selected_parquet_worker_count().unwrap(), 2);
    let runtime = RuntimeContext::new(execution.clone());
    let _lock = runmat_filesystem::provider_override_lock();
    let base = Arc::new(MemoryFsProvider::with_current_dir("/parquet"));
    base.create_dir_all(Path::new("/parquet")).await.unwrap();
    let _selected_provider = runmat_filesystem::replace_provider(base.clone());
    let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
    let call = call_builtin_async_in_context;
    let mut selected = Vec::new();
    for (file, data) in [("a", vec![1.0, 2.0, 3.0]), ("b", vec![101.0, 102.0])] {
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
        let column = Value::Tensor(runmat_value::Tensor::new(data, shape).unwrap());
        let table = call(
            &runtime,
            "table",
            &[column, Value::Object(category.finish())],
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
    let input = Arc::new(
        PinnedFsProvider::new(
            base.clone(),
            InputManifest {
                snapshot_id: "parquet-native-conformance".into(),
                entries: selected,
            },
        )
        .unwrap(),
    );
    let pinned = scope.pinned(input).unwrap();
    let datastore = pinned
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
            let serial = call(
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
            assert_eq!(parallel.value(), serial.value());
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
            assert_eq!(method.value(), serial.value());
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
            datastore
        })
        .await
        .unwrap();
    // MemoryFs exposes only the current revision. Retire b's exact captured
    // version after both reads succeed. The live replacement is valid
    // Parquet with the same schema, so a live fallback would succeed wrongly.
    let replacement = base
        .read(Path::new("/parquet/stage-a.parquet"))
        .await
        .unwrap();
    base.write(Path::new("/parquet/b.parquet"), &replacement)
        .await
        .unwrap();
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
    execution.close_pool(&pool.handle).unwrap();
}
