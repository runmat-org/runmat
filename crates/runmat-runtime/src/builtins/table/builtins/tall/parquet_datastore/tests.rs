use super::*;
use arrow_array::{ArrayRef, RecordBatch, StringArray as ArrowStringArray, UInt64Array};
use futures::executor::block_on;
use parquet::arrow::ArrowWriter;
use runmat_filesystem::{
    pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
    CapturedReadScope, FsProvider, MemoryFsProvider,
};
use runmat_value::{IntValue, NumericScalar, StringArray};
use std::{path::Path, rc::Rc, sync::Arc};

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

fn group(ids: &[u64], notes: Vec<String>) -> RecordBatch {
    RecordBatch::try_from_iter([
        ("id", Arc::new(UInt64Array::from(ids.to_vec())) as ArrayRef),
        ("note", Arc::new(ArrowStringArray::from(notes)) as ArrayRef),
    ])
    .unwrap()
}

#[test]
fn pinned_parquet_tail_crosses_files_and_row_groups_without_losing_integer_types() {
    const FIRST: u64 = (1u64 << 53) + 1;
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
    block_on(async {
        let mut entries = Vec::new();
        for (path, bytes) in [
            ("/data/first.parquet", first),
            ("/data/second.parquet", second),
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
        let provider = Arc::new(
            PinnedFsProvider::new(
                base.clone(),
                InputManifest {
                    snapshot_id: "parquet-fixture".into(),
                    entries,
                },
            )
            .unwrap(),
        );
        let selected = scope.pinned(provider).unwrap();
        selected
            .run(async {
                let paths = Value::StringArray(
                    StringArray::new(
                        vec!["first.parquet".to_owned(), "second.parquet".to_owned()],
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
                // A selected input disappearing before replay must fail even if
                // the only requested result row resides in the other file.
                let ds = call(&runtime, "parquetDatastore", &[paths]).await.unwrap();
                let tall = call(&runtime, "tall", &[ds.value().clone()]).await.unwrap();
                let suffix = call(&runtime, "tail", &[tall.value().clone(), Value::Num(1.0)])
                    .await
                    .unwrap();
                base.remove_output(Path::new("/data/first.parquet"), &first_version)
                    .await
                    .unwrap();
                base.write(Path::new("/data/first.parquet"), b"not the pinned version")
                    .await
                    .unwrap();
                assert!(call(&runtime, "gather", &[suffix.value().clone()])
                    .await
                    .is_err());
            })
            .await
            .unwrap();
    });
}
