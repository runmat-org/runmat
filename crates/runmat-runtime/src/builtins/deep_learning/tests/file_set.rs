//! imageDatastore over a matlab.io.datastore.FileSet, read by
//! minibatchqueue. FileSet binds files of the selected pinned input, so the
//! test publishes the images and runs inside a pinned input scope.

use std::{path::Path, rc::Rc, sync::Arc};

use futures::executor::block_on;
use runmat_filesystem::{
    pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
    CapturedReadScope, FsProvider, MemoryFsProvider,
};
use runmat_value::{StringArray, Tensor, Value};

use crate::context::RuntimeContext;

fn image(value: f64, rows: usize, cols: usize) -> Value {
    let tensor = Tensor::new(vec![value; rows * cols * 3], vec![rows, cols, 3]).unwrap();
    Value::Tensor(tensor)
}

#[test]
fn image_datastore_of_a_file_set_feeds_minibatchqueue() {
    let _lock = runmat_filesystem::provider_override_lock();
    let base = Arc::new(MemoryFsProvider::with_current_dir("/data"));
    let _base = runmat_filesystem::replace_provider(base.clone());
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
    let call = crate::call_builtin_async_in_context;
    block_on(async {
        let mut entries = Vec::new();
        for (name, value) in [
            ("street1.png", 80.0),
            ("street2.png", 90.0),
            ("corn.png", 100.0),
        ] {
            let path = format!("/data/{name}");
            // imwrite encodes to a scratch file; the pinned input publishes
            // its bytes under the file name.
            let scratch = format!("/data/encoded-{name}");
            let pixels = call(&runtime, "uint8", &[image(value, 4, 5)])
                .await
                .unwrap();
            call(
                &runtime,
                "imwrite",
                &[pixels.value().clone(), Value::from(scratch.as_str())],
            )
            .await
            .unwrap();
            let bytes = base.read(Path::new(&scratch)).await.unwrap();
            let version = base
                .publish_output(Path::new(&path), &bytes, None)
                .await
                .unwrap();
            entries.push(PinnedEntry {
                path,
                content: PinnedContent::File {
                    version_id: version,
                    size: bytes.len() as u64,
                },
            });
        }
        let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
        let provider = Arc::new(
            PinnedFsProvider::new(
                base.clone(),
                InputManifest {
                    snapshot_id: "image-file-set".into(),
                    entries,
                },
            )
            .unwrap(),
        );
        let selected = scope.pinned(provider).unwrap();
        selected
            .run(async {
                let files = Value::StringArray(
                    StringArray::new(
                        vec![
                            "corn.png".into(),
                            "street1.png".into(),
                            "street2.png".into(),
                        ],
                        vec![1, 3],
                    )
                    .unwrap(),
                );
                let fs = call(&runtime, "matlab.io.datastore.FileSet", &[files])
                    .await
                    .unwrap();
                let imds = call(&runtime, "imageDatastore", &[fs.value().clone()])
                    .await
                    .unwrap();
                let first = call(
                    &runtime,
                    "readimage",
                    &[imds.value().clone(), Value::Num(1.0)],
                )
                .await
                .unwrap();
                let first = call(&runtime, "double", &[first.value().clone()])
                    .await
                    .unwrap();
                let Value::Tensor(first) = first.value() else {
                    panic!("image tensor");
                };
                assert_eq!(first.shape(), &[4, 5, 3]);
                assert_eq!(
                    first.materialize_f64()[0],
                    100.0,
                    "FileSet order is the authored order"
                );
                let queue = call(
                    &runtime,
                    "minibatchqueue",
                    &[
                        imds.value().clone(),
                        Value::from("MiniBatchSize"),
                        Value::Num(2.0),
                        Value::from("OutputAsDlarray"),
                        Value::Bool(false),
                        Value::from("OutputCast"),
                        Value::from("double"),
                    ],
                )
                .await
                .unwrap();
                let batch = call(&runtime, "next", &[queue.value().clone()])
                    .await
                    .unwrap();
                let Value::Tensor(batch) = batch.value() else {
                    panic!("mini-batch tensor");
                };
                assert_eq!(batch.shape(), &[4, 5, 3, 2]);
                assert_eq!(batch.materialize_f64()[0], 100.0);
                assert_eq!(batch.materialize_f64()[4 * 5 * 3], 80.0);
            })
            .await
            .unwrap();
    });
}
