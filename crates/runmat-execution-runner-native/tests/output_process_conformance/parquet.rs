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
        let shape = vec![data.len(), 1];
        let column = Value::Tensor(runmat_value::Tensor::new(data, shape).unwrap());
        let table = call(&runtime, "table", &[column]).await.unwrap();
        let temp = format!("/parquet/stage-{file}.parquet");
        call(
            &runtime,
            "parquetwrite",
            &[Value::from(temp.as_str()), table.value().clone()],
        )
        .await
        .unwrap();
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
        })
        .await
        .unwrap();
    execution.close_pool(&pool.handle).unwrap();
}
