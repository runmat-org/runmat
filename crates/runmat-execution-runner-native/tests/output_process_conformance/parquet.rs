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
        base.write(
            Path::new(&path),
            b"live changes must never enter selected reads",
        )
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
            base,
            InputManifest {
                snapshot_id: "parquet-native-conformance".into(),
                entries: selected,
            },
        )
        .unwrap(),
    );
    scope
        .pinned(input)
        .unwrap()
        .run(async {
            let ordered = Value::StringArray(
                runmat_value::StringArray::new(
                    vec!["b.parquet".into(), "a.parquet".into()],
                    vec![2, 1],
                )
                .unwrap(),
            );
            let datastore = call(
                &runtime,
                "parquetDatastore",
                &[
                    ordered,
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
            let Value::Object(table) = parallel.value() else {
                panic!("typed table")
            };
            let Some(Value::Struct(columns)) = table.property("__table_variables") else {
                panic!("table columns");
            };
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
        })
        .await
        .unwrap();
    execution.close_pool(&pool.handle).unwrap();
}
