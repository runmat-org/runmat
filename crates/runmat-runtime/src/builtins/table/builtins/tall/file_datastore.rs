//! Selected immutable inputs and one authored callback observation per file.

use super::{allocation_error, error};
use crate::call::descriptor::{CallableTarget, RepeatableCallable};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::{RootedValue, RootedValues};
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::FILE_DATASTORE_CLASS;
use runmat_filesystem::SelectedPinnedInputView;
use runmat_types::{BuiltinId, EffectKind};
use runmat_value::{CellArray, CharArray, DeferredTallPlan, ObjectInstance, Value};
use std::collections::VecDeque;
use std::future::{poll_fn, Future};
use std::path::{Path, PathBuf};
use std::sync::Weak;

mod uniform;

pub(super) fn capture(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: ObjectInstance,
) -> BuiltinResult<DeferredTallPlan> {
    let _scope = runtime.enter();
    let input = SelectedPinnedInputView::capture().map_err(|source| filesystem("tall", source))?;
    let generation = input
        .input_generation()
        .map_err(|source| filesystem("tall", source))?;
    let (reader, uniform) = descriptor_reader(runtime, &descriptor, "tall")?;
    let selected = select_reader(runtime, allocation, reader)?;
    let builtin_reader = selected
        .selected_target()
        .selected_builtin_name()
        .map(|name| BuiltinId(name.to_owned()));

    let authored_paths = super::super::super::parsing::string_list(
        descriptor
            .property("Files")
            .ok_or_else(|| unsupported("tall"))?,
    )?;
    if authored_paths.is_empty() {
        return Err(unsupported("tall"));
    }
    let mut paths = Vec::with_capacity(authored_paths.len());
    for path in authored_paths {
        if path.trim().is_empty() || path.contains('*') || path.contains("://") {
            return Err(unsupported("tall"));
        }
        let path = input
            .resolve_path(Path::new(&path))
            .map_err(|source| filesystem("tall", source))?;
        if path.to_str().is_none() {
            return Err(unsupported("tall"));
        }
        paths.push(path);
    }
    allocation
        .check(runtime)
        .map_err(|source| allocation_error(runtime, "tall", source))?;
    let descriptor = Value::Object(descriptor);
    runmat_value::validate_no_transient_sequence(&descriptor).map_err(|source| {
        crate::runtime_error::semantic_error_with_source(
            "RunMat:tall:InvalidSource",
            "tall: cannot retain a transient datastore source",
            source,
        )
    })?;
    Ok(DeferredTallPlan::file_datastore(
        runtime.session_lease(),
        descriptor,
        generation,
        paths,
        builtin_reader,
        uniform,
    ))
}

fn descriptor_reader<'a>(
    runtime: &RuntimeContext,
    descriptor: &'a ObjectInstance,
    caller: &'static str,
) -> BuiltinResult<(&'a Value, bool)> {
    let issuance = crate::class_registry::issue_builtin_class_in_context(
        runtime,
        &FILE_DATASTORE_CLASS.owned(),
    )
    .ok_or_else(|| unsupported(caller))?;
    if !descriptor.is_class(FILE_DATASTORE_CLASS)
        || descriptor.selected_class().is_some()
        || descriptor.has_native_payload()
        || descriptor.dynamic_property_count() != 0
        || !matches!(descriptor.property_count(), 5 | 6)
        || !matches!(descriptor.property("ReadMode"), Some(Value::String(mode)) if mode.as_str().is_some_and(|mode| mode.eq_ignore_ascii_case("file")))
        || !matches!(
            descriptor.property("IncludeSubfolders"),
            Some(Value::Bool(false))
        )
        || !matches!(descriptor.property("FileExtensions"), Some(Value::StringArray(extensions)) if extensions.data().is_empty())
        || !issuance.is_current_in_context(runtime)
    {
        return Err(unsupported(caller));
    }
    let uniform = match descriptor.property("UniformRead") {
        Some(Value::Bool(uniform)) if descriptor.property_count() == 6 => *uniform,
        None if descriptor.property_count() == 5 => false,
        _ => return Err(unsupported(caller)),
    };
    let reader = descriptor
        .property("ReadFcn")
        .filter(|reader| reader.is_function_handle())
        .ok_or_else(|| unsupported(caller))?;
    Ok((reader, uniform))
}

fn select_reader(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: &Value,
) -> BuiltinResult<RepeatableCallable> {
    let root = RootedValue::in_captured_context(value.clone(), runtime, allocation)?;
    let selected = match runtime.selected_graph_program() {
        Some(program) => program.select_repeatable_callable(runtime, root)?,
        None => RepeatableCallable::select_deferred_rooted(Some(runtime), root)?,
    };
    if selected.selected_target().selected_builtin_name().is_some()
        || matches!(
            (value, selected.selected_target()),
            (Value::BoundFunctionHandle(_), CallableTarget::Bound(_))
                | (Value::Closure(_), CallableTarget::BoundLexical { .. })
                | (Value::ScopedFunctionHandle(_), CallableTarget::Scoped(_))
        )
    {
        Ok(selected)
    } else {
        Err(error(
            "tall",
            "RunMat:tall:UnboundReader",
            "the file reader is not an exact selected callable",
        ))
    }
}

/// Shared invocation cursor: each request validates and evaluates exactly one
/// immutable input. Retaining or reducing its observations belongs to callers.
struct SelectedFileBatches<'a> {
    runtime: &'a RuntimeContext,
    allocation: &'a CapturedHostAllocation,
    input: SelectedPinnedInputView,
    original_generation: &'a Weak<()>,
    workspace: Option<std::rc::Rc<dyn crate::context::RuntimeWorkspaceService>>,
    reader: RepeatableCallable,
    paths: std::slice::Iter<'a, PathBuf>,
    interrupted: bool,
}

impl SelectedFileBatches<'_> {
    fn check(&self) -> BuiltinResult<()> {
        self.allocation
            .check(self.runtime)
            .map_err(|source| allocation_error(self.runtime, "gather", source))?;
        if let Some(workspace) = self.workspace.as_ref() {
            workspace.ensure_effect_authority_with_context(self.runtime)?;
        }
        let current = self
            .input
            .input_generation()
            .map_err(|source| filesystem("gather", source))?;
        if !current.ptr_eq(self.original_generation) {
            return Err(error(
                "gather",
                "RunMat:tall:StaleInput",
                "the immutable datastore input selection has changed",
            ));
        }
        Ok(())
    }

    async fn guard<T>(&self, future: impl Future<Output = BuiltinResult<T>>) -> BuiltinResult<T> {
        let mut future = std::pin::pin!(future);
        poll_fn(|cx| {
            self.check()?;
            let result = future.as_mut().poll(cx);
            self.check()?;
            result
        })
        .await
    }

    async fn next(&mut self) -> BuiltinResult<Option<RootedValue>> {
        self.check()?;
        if self.interrupted {
            return Err(error(
                "gather",
                "RunMat:tall:InterruptedReader",
                "the previous datastore read did not complete",
            ));
        }
        let Some(path) = self.paths.next() else {
            return Ok(None);
        };
        self.interrupted = true;
        self.guard(async {
            self.input
                .require_explicit_file(path)
                .await
                .map_err(|source| filesystem("gather", source))
        })
        .await?;
        let filename = path.to_str().ok_or_else(|| unsupported("gather"))?;
        let arguments = RootedValues::in_context(
            vec![Value::CharArray(CharArray::new_row(filename))],
            self.runtime,
        )?;
        let result = self
            .guard(async {
                self.input
                    .run_readonly(self.reader.invoke_rooted(self.runtime, arguments, 1))
                    .await
                    .map_err(|source| filesystem("gather", source))?
            })
            .await?;
        let result = result.try_into_single()?;
        self.interrupted = false;
        Ok(Some(result))
    }
}

pub(super) async fn evaluate(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: &Value,
    generation: &Weak<()>,
    paths: &[PathBuf],
    builtin_reader: Option<&BuiltinId>,
    suffix_rows: Option<usize>,
) -> BuiltinResult<RootedValue> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let Value::Object(descriptor) = descriptor else {
        return Err(unsupported("gather"));
    };
    let (reader, uniform) = descriptor_reader(runtime, descriptor, "gather")?;
    let input =
        SelectedPinnedInputView::capture().map_err(|source| filesystem("gather", source))?;
    let current = input
        .input_generation()
        .map_err(|source| filesystem("gather", source))?;
    if !generation.ptr_eq(&current) {
        return Err(error(
            "gather",
            "RunMat:tall:StaleInput",
            "the immutable datastore input selection has changed",
        ));
    }
    let reader = match builtin_reader {
        Some(builtin) => RepeatableCallable::from_compiled_builtin(runtime, builtin.clone())?,
        None => {
            let selected = select_reader(runtime, allocation, reader)?;
            if selected.selected_target().selected_builtin_name().is_some() {
                return Err(unsupported("gather"));
            }
            selected
        }
    };
    let mut batches = SelectedFileBatches {
        runtime,
        allocation,
        input,
        original_generation: generation,
        workspace: runtime.service_ports().workspace().cloned(),
        reader,
        paths: paths.iter(),
        interrupted: false,
    };
    let mut budget = runtime.cpu_cooperation();
    let mut rows = if uniform {
        CollectedRows::Uniform(uniform::Suffix::new(suffix_rows))
    } else {
        CollectedRows::Cells(VecDeque::new())
    };
    while let Some(observation) = batches.next().await? {
        match &mut rows {
            CollectedRows::Uniform(rows) => rows.append(runtime, allocation, observation)?,
            CollectedRows::Cells(rows) => {
                if suffix_rows.is_some_and(|count| rows.len() == count) {
                    rows.pop_front();
                }
                rows.push_back(observation);
            }
        }
        batches
            .guard(async {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
            })
            .await?;
    }
    batches.check()?;
    let rooted = match rows {
        CollectedRows::Uniform(rows) => rows.finish(runtime, allocation)?,
        CollectedRows::Cells(rows) => {
            let result = Value::Cell(
                CellArray::new(
                    rows.iter().map(|row| row.value().clone()).collect(),
                    rows.len(),
                    1,
                )
                .map_err(|source| {
                    crate::build_runtime_error(source)
                        .with_builtin("gather")
                        .build()
                })?,
            );
            RootedValue::in_captured_context(result, runtime, allocation)?
        }
    };
    batches.check()?;
    Ok(rooted)
}

enum CollectedRows {
    Cells(VecDeque<RootedValue>),
    Uniform(uniform::Suffix),
}

fn unsupported(caller: &'static str) -> RuntimeError {
    error(caller, "RunMat:tall:UnsupportedFileDatastore", "expected a file-mode datastore with an explicit immutable file list and an exact selected ReadFcn")
}

fn filesystem(caller: &'static str, source: std::io::Error) -> RuntimeError {
    crate::build_runtime_error(format!(
        "{caller}: datastore requires its original immutable input scope"
    ))
    .with_builtin(caller)
    .with_identifier("RunMat:tall:FileDatastoreInput")
    .with_source(source)
    .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
    .build()
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use futures::executor::block_on;
    use runmat_filesystem::{
        pinned::{InputManifest, PinnedContent, PinnedEntry, PinnedFsProvider},
        CapturedReadScope, FsProvider, MemoryFsProvider,
    };
    use runmat_value::StringArray;
    use std::{rc::Rc, sync::Arc};

    async fn call(
        runtime: &RuntimeContext,
        name: &str,
        args: &[Value],
    ) -> BuiltinResult<RootedValue> {
        crate::call_builtin_async_in_context(runtime, name, args).await
    }

    #[test]
    fn pinned_file_datastore_tail_defers_reads_and_retains_only_trailing_cells() {
        let _lock = runmat_filesystem::provider_override_lock();
        let base = Arc::new(MemoryFsProvider::with_current_dir("/data"));
        let _provider = runmat_filesystem::replace_provider(base.clone());
        let (scope, _) = CapturedReadScope::capture(&[Path::new(".")], None).unwrap();
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let tail = block_on(async {
            let mut entries = Vec::new();
            for (path, content) in [
                ("/data/first.txt", "first"),
                ("/data/second.txt", "second"),
                ("/data/last.txt", "last"),
                ("/data/rows-a.txt", "1 11\n2 12\n3 13\n"),
                ("/data/rows-b.txt", "4 14\n5 15\n"),
            ] {
                let version = base
                    .publish_output(Path::new(path), content.as_bytes(), None)
                    .await
                    .unwrap();
                entries.push(PinnedEntry {
                    path: path.to_owned(),
                    content: PinnedContent::File {
                        version_id: version,
                        size: content.len() as u64,
                    },
                });
            }
            let first_version = match &entries[0].content {
                PinnedContent::File { version_id, .. } => version_id.clone(),
                PinnedContent::Directory {} => unreachable!(),
            };
            let manifest = InputManifest {
                snapshot_id: "fixture".into(),
                entries,
            };
            let pinned = Arc::new(PinnedFsProvider::new(base.clone(), manifest.clone()).unwrap());
            let selected = scope.pinned(pinned).unwrap();
            let tail = selected
                .run(async {
                    let paths = Value::StringArray(
                        StringArray::new(
                            vec!["first.txt".into(), "second.txt".into(), "last.txt".into()],
                            vec![3, 1],
                        )
                        .unwrap(),
                    );
                    let store = call(
                        &runtime,
                        "fileDatastore",
                        &[
                            paths,
                            Value::from("ReadFcn"),
                            Value::function_handle("fileread".into()),
                        ],
                    )
                    .await
                    .unwrap();
                    let source = call(&runtime, "tall", &[store.value().clone()])
                        .await
                        .unwrap();
                    let tail = call(&runtime, "tail", &[source.value().clone(), Value::Num(2.0)])
                        .await
                        .unwrap();
                    let result = call(&runtime, "gather", &[tail.value().clone()])
                        .await
                        .unwrap();
                    let Value::Cell(result) = result.value() else {
                        panic!("tall cell result")
                    };
                    assert_eq!(result.shape(), [2, 1]);
                    for (index, text) in ["second", "last"].into_iter().enumerate() {
                        assert_eq!(
                            result.get_column_major(index),
                            Some(&Value::CharArray(CharArray::new_row(text)))
                        );
                    }
                    let capture = {
                        let _scope = runtime.enter();
                        crate::console::begin_capture().unwrap()
                    };
                    let preview = crate::call_builtin_async_with_outputs_in_context(
                        &runtime,
                        "tail",
                        &[source.value().clone(), Value::Num(1.0)],
                        0,
                    )
                    .await
                    .unwrap();
                    assert!(
                        matches!(preview.value(), Value::OutputList(values) if values.is_empty())
                    );
                    let text = capture.finish().unwrap();
                    assert!(text.contains("last") && !text.contains("second"));
                    let paths = Value::StringArray(
                        StringArray::new(
                            vec!["rows-a.txt".into(), "rows-b.txt".into()],
                            vec![2, 1],
                        )
                        .unwrap(),
                    );
                    let store = call(
                        &runtime,
                        "fileDatastore",
                        &[
                            paths,
                            Value::from("ReadFcn"),
                            Value::function_handle("readmatrix".into()),
                            Value::from("UniformRead"),
                            Value::Bool(true),
                        ],
                    )
                    .await
                    .unwrap();
                    let source = call(&runtime, "tall", &[store.value().clone()])
                        .await
                        .unwrap();
                    let Value::Object(object) = source.value() else {
                        panic!("expected deferred uniform plan")
                    };
                    assert_eq!(object.deferred_tall().unwrap().underlying_class(), None);
                    let suffix = call(&runtime, "tail", &[source.value().clone(), Value::Num(4.0)])
                        .await
                        .unwrap();
                    let grouped = call(&runtime, "gather", &[suffix.value().clone()])
                        .await
                        .unwrap();
                    let Value::Tensor(grouped) = grouped.value() else {
                        panic!("expected numeric batches in one array")
                    };
                    assert_eq!(grouped.shape(), [4, 2]);
                    assert_eq!(
                        grouped.materialize_f64(),
                        [2., 3., 4., 5., 12., 13., 14., 15.]
                    );
                    tail
                })
                .await
                .unwrap();

            let replacement = scope
                .pinned(Arc::new(
                    PinnedFsProvider::new(base.clone(), manifest).unwrap(),
                ))
                .unwrap();
            replacement
                .run(async {
                    let error = call(&runtime, "gather", &[tail.value().clone()])
                        .await
                        .unwrap_err();
                    assert_eq!(error.identifier(), Some("RunMat:tall:StaleInput"));
                })
                .await
                .unwrap();

            // This version is still selected by the manifest but can no
            // longer be read. Planning succeeds without inspecting bytes.
            // Gathering must read the first file despite requesting the last.
            base.remove_output(Path::new("/data/first.txt"), &first_version)
                .await
                .unwrap();
            selected
                .run(async {
                    let tail = call(&runtime, "tail", &[tail.value().clone(), Value::Num(1.0)])
                        .await
                        .unwrap();
                    assert!(call(&runtime, "gather", &[tail.value().clone()])
                        .await
                        .is_err());
                    tail
                })
                .await
                .unwrap()
        });
        let error = block_on(crate::call_builtin_async_in_context(
            &runtime,
            "gather",
            &[tail.value().clone()],
        ))
        .unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:tall:FileDatastoreInput"));
    }
}
