//! Selected immutable inputs and one authored callback observation per file.

use super::{allocation_error, error};
use crate::call::descriptor::{CallableTarget, RepeatableCallable};
use crate::context::{
    host_allocation::{CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::execution::{RootedValue, RootedValueSequence, RootedValues};
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::{FileDatastoreReadMode, FILE_DATASTORE_CLASS};
use runmat_filesystem::SelectedPinnedInputView;
use runmat_types::{BuiltinId, EffectKind};
use runmat_value::{CellArray, CharArray, DeferredTallPlan, ObjectInstance, Tensor, Value};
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
    let descriptor_read = descriptor_reader(runtime, &descriptor, "tall")?;
    let uniform = descriptor_read.uniform;
    let selected = select_reader(runtime, allocation, descriptor_read.reader)?;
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
) -> BuiltinResult<DescriptorRead<'a>> {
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
    let mode = match descriptor.property("ReadMode") {
        Some(Value::String(mode)) => mode.as_str().and_then(FileDatastoreReadMode::parse),
        _ => None,
    }
    .ok_or_else(|| unsupported(caller))?;
    if mode == FileDatastoreReadMode::PartialFile && !uniform {
        return Err(error(
            caller,
            "RunMat:tall:UnsupportedFileDatastore",
            "nonuniform partial-file datastore output is unavailable",
        ));
    }
    let reader = descriptor
        .property("ReadFcn")
        .filter(|reader| reader.is_function_handle())
        .ok_or_else(|| unsupported(caller))?;
    Ok(DescriptorRead {
        reader,
        mode,
        uniform,
    })
}

struct DescriptorRead<'a> {
    reader: &'a Value,
    mode: FileDatastoreReadMode,
    uniform: bool,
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
    mode: FileDatastoreReadMode,
    paths: std::slice::Iter<'a, PathBuf>,
    partial: Option<PartialFile<'a>>,
    interrupted: bool,
}

struct PartialFile<'a> {
    path: &'a Path,
    userdata: RootedValue,
}

impl<'a> SelectedFileBatches<'a> {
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
        let work = std::pin::pin!(poll_fn(|cx| {
            self.check()?;
            let result = future.as_mut().poll(cx);
            self.check()?;
            result
        }));
        let original = self.allocation.cancellation_token();
        let cancelled = std::pin::pin!(original.cancelled());
        match futures::future::select(work, cancelled).await {
            futures::future::Either::Left((result, _)) => result,
            futures::future::Either::Right((_, _)) => Err(allocation_error(
                self.runtime,
                "gather",
                HostAllocationError::Cancelled,
            )),
        }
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
        self.interrupted = true;
        let result = self.read_batch().await?;
        self.interrupted = false;
        Ok(result)
    }

    async fn read_batch(&mut self) -> BuiltinResult<Option<RootedValue>> {
        let (path, userdata) = if let Some(partial) = self.partial.take() {
            (partial.path, Some(partial.userdata))
        } else {
            let Some(path) = self.paths.next().map(PathBuf::as_path) else {
                return Ok(None);
            };
            self.guard(async {
                self.input
                    .require_explicit_file(path)
                    .await
                    .map_err(|source| filesystem("gather", source))
            })
            .await?;
            let userdata = if self.mode == FileDatastoreReadMode::PartialFile {
                let empty = Tensor::new(Vec::new(), vec![0, 0])
                    .map_err(|source| crate::build_runtime_error(source).build())?;
                Some(RootedValue::in_captured_context(
                    Value::Tensor(empty),
                    self.runtime,
                    self.allocation,
                )?)
            } else {
                None
            };
            (path, userdata)
        };
        let filename = path.to_str().ok_or_else(|| unsupported("gather"))?;
        let mut arguments = vec![Value::CharArray(CharArray::new_row(filename))];
        if let Some(userdata) = userdata.as_ref() {
            arguments.push(userdata.value().clone());
        }
        let requested_outputs = if userdata.is_some() { 3 } else { 1 };
        let arguments = RootedValues::in_context(arguments, self.runtime)?;
        let result = self
            .guard(async {
                self.input
                    .run_readonly(self.reader.invoke_rooted(
                        self.runtime,
                        arguments,
                        requested_outputs,
                    ))
                    .await
                    .map_err(|source| filesystem("gather", source))?
            })
            .await?;
        if self.mode == FileDatastoreReadMode::File {
            return result.try_into_single().map(Some);
        }
        let (data, next) = self.partial_result(path, result)?;
        self.partial = next;
        Ok(Some(data))
    }

    fn partial_result(
        &self,
        path: &'a Path,
        result: RootedValueSequence,
    ) -> BuiltinResult<(RootedValue, Option<PartialFile<'a>>)> {
        let invalid = || {
            error(
                "gather",
                "RunMat:tall:PartialFileReader",
                "partialfile ReadFcn must return data, userdata, and a scalar logical done flag",
            )
        };
        let [data, userdata, done] = result.value().as_slice() else {
            return Err(invalid());
        };
        let done = match done {
            Value::Bool(done) => *done,
            Value::LogicalArray(done) if done.len() == 1 => done.data[0] != 0,
            _ => return Err(invalid()),
        };
        let data = RootedValue::in_captured_context(data.clone(), self.runtime, self.allocation)?;
        let next = if done {
            None
        } else {
            // Root the continuation on its own graph. Retaining the output
            // sequence lease would also pin discarded observations.
            let userdata =
                RootedValue::in_captured_context(userdata.clone(), self.runtime, self.allocation)?;
            Some(PartialFile { path, userdata })
        };
        Ok((data, next))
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
    let selected_read = descriptor_reader(runtime, descriptor, "gather")?;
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
            let selected = select_reader(runtime, allocation, selected_read.reader)?;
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
        mode: selected_read.mode,
        paths: paths.iter(),
        partial: None,
        interrupted: false,
    };
    let mut budget = runtime.cpu_cooperation();
    let mut rows = if selected_read.uniform {
        CollectedRows::Uniform(uniform::Suffix::new(suffix_rows))
    } else {
        CollectedRows::Cells(VecDeque::new())
    };
    while let Some(observation) = batches.next().await? {
        match &mut rows {
            CollectedRows::Uniform(rows) => {
                batches
                    .guard(rows.append(runtime, allocation, observation))
                    .await?
            }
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
        CollectedRows::Uniform(rows) => batches.guard(rows.finish(runtime, allocation)).await?,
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
    error(
        caller,
        "RunMat:tall:UnsupportedFileDatastore",
        "expected an explicit immutable file list and an exact selected ReadFcn",
    )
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
    use std::{cell::Cell, ops::ControlFlow, rc::Rc, sync::Arc};

    async fn call(
        runtime: &RuntimeContext,
        name: &str,
        args: &[Value],
    ) -> BuiltinResult<RootedValue> {
        crate::call_builtin_async_in_context(runtime, name, args).await
    }

    #[derive(Clone, Copy)]
    enum ReaderRows {
        Numeric,
        Table,
        Timetable,
        Categorical,
    }

    async fn verify_partial_readers(runtime: &RuntimeContext) {
        for rows in [
            ReaderRows::Numeric,
            ReaderRows::Table,
            ReaderRows::Timetable,
            ReaderRows::Categorical,
        ] {
            verify_partial_reader(runtime, rows).await;
        }
    }

    async fn verify_partial_reader(runtime: &RuntimeContext, rows: ReaderRows) {
        use crate::builtins::table::{
            categorical_categories, categorical_observation_labels,
            object::{replace_struct_fields, sync_table_properties, table_public_properties},
            prelude::{
                CATEGORICAL_CLASS, DESCRIPTION, TABLE_CLASS, TIMETABLE_CLASS, VARIABLE_UNITS,
            },
            table_variable_names_from_object, table_variables_ref, timetable_row_times,
        };
        let original = runtime.cancellation();
        let mut reader =
            crate::execution::scoped_callable::Scope::new(Some(runtime), Some(&original)).unwrap();
        let visits = Cell::new(0usize);
        let observed = &visits;
        let result = reader
            .run(
                |handle, child| {
                    Ok(async move {
                        let runtime = child.as_ref().unwrap();
                        let paths = Value::StringArray(
                            StringArray::new(
                                vec!["rows-a.txt".into(), "rows-b.txt".into()],
                                vec![2, 1],
                            )
                            .unwrap(),
                        );
                        let store = call(
                            runtime,
                            "fileDatastore",
                            &[
                                paths,
                                Value::from("ReadFcn"),
                                Value::ScopedFunctionHandle(handle),
                                Value::from("UniformRead"),
                                Value::Bool(true),
                                Value::from("ReadMode"),
                                Value::from("partialfile"),
                            ],
                        )
                        .await?;
                        let source = call(runtime, "tall", &[store.value().clone()]).await?;
                        let computed =
                            call(runtime, "tail", &[source.value().clone(), Value::Num(4.0)])
                                .await?;
                        assert_eq!(observed.get(), 0);
                        call(runtime, "gather", &[computed.value().clone()]).await
                    })
                },
                async |request| {
                    assert_eq!(request.requested_outputs, 3);
                    let args = request.arguments.view();
                    let Some(Value::CharArray(path)) = args.get(0) else {
                        panic!("selected path argument")
                    };
                    let path = runmat_value::decode_utf16_code_units(path.data()).unwrap();
                    let index = match args.get(1) {
                        Some(Value::Tensor(empty)) if empty.shape() == [0, 0] => None,
                        Some(Value::Int(runmat_value::IntValue::U32(index))) => {
                            Some(*index as usize)
                        }
                        _ => panic!("exact partial reader state"),
                    };
                    let (data, next, done) = if let Some(index) = index {
                        let content = runmat_filesystem::read_async(&path).await.unwrap();
                        let content = std::str::from_utf8(&content).unwrap();
                        let line = content.lines().nth(index).expect("partial record");
                        let mut numbers: Vec<f64> = line
                            .split_whitespace()
                            .map(|number| number.parse::<f64>().unwrap())
                            .collect();
                        let data = match rows {
                            ReaderRows::Numeric => {
                                Value::Tensor(Tensor::new(numbers, vec![1, 2]).unwrap())
                            }
                            ReaderRows::Categorical => {
                                let (label, categories) = match numbers[0] {
                                    1.0 => (Value::string("first"), ["first", "shared"]),
                                    2.0 => (
                                        Value::String(runmat_value::StringElement::Missing),
                                        ["shared", "first"],
                                    ),
                                    3.0 => (Value::string("shared"), ["shared", "first"]),
                                    _ => (Value::string("last"), ["last", "shared"]),
                                };
                                let categories = Value::StringArray(
                                    StringArray::new(
                                        categories.into_iter().map(str::to_owned).collect(),
                                        vec![1, 2],
                                    )
                                    .unwrap(),
                                );
                                call(runtime, "categorical", &[label, categories]).await?.value().clone()
                            }
                            ReaderRows::Table | ReaderRows::Timetable => {
                                let observation = numbers[0];
                                let names = if observation != 1.0 {
                                    numbers.reverse();
                                    ["B", "A"]
                                } else {
                                    ["A", "B"]
                                };
                                let names = Value::StringArray(
                                    StringArray::new(
                                        names.into_iter().map(str::to_owned).collect(),
                                        vec![1, 2],
                                    )
                                    .unwrap(),
                                );
                                let mut args = numbers.into_iter().map(Value::Num).collect::<Vec<_>>();
                                args.extend([Value::from("VariableNames"), names]);
                                let name = if matches!(rows, ReaderRows::Timetable) {
                                    let times = crate::builtins::duration::duration_object_from_days_tensor(
                                        Some(runtime),
                                        Tensor::new(vec![observation], vec![1, 1]).unwrap(),
                                        "d",
                                    )?;
                                    args.extend([Value::from("RowTimes"), times]);
                                    "timetable"
                                } else {
                                    "table"
                                };
                                let value = call(runtime, name, &args).await?;
                                if observation == 1.0 || observation == 4.0 {
                                    let Value::Object(mut table) = value.value().clone() else {
                                        panic!("tabular callback output");
                                    };
                                    let updates = if observation == 1.0 {
                                        vec![(DESCRIPTION, Value::string("first batch"))]
                                    } else {
                                        let units = StringArray::new(
                                            vec!["s".to_owned(), "m".to_owned()],
                                            vec![1, 2],
                                        )
                                        .unwrap();
                                        vec![
                                            (DESCRIPTION, Value::string("later batch")),
                                            (VARIABLE_UNITS, Value::StringArray(units)),
                                        ]
                                    };
                                    let properties = table_public_properties(&table)?;
                                    let (properties, _lease) = replace_struct_fields(
                                        Some(runtime),
                                        &properties,
                                        &updates,
                                    )?;
                                    sync_table_properties(Some(runtime), &mut table, properties)?;
                                    Value::Object(table)
                                } else {
                                    value.value().clone()
                                }
                            }
                        };
                        (
                            data,
                            index + 1,
                            index + 1 == content.lines().count(),
                        )
                    } else {
                        // Explicit initialization can advance the reader
                        // without yielding a row or ending the file.
                        (Value::Tensor(Tensor::zeros(vec![0, 0])), 0, false)
                    };
                    observed.set(observed.get() + 1);
                    let outputs = runmat_value::ValueSequence::comma_separated(vec![
                        data,
                        Value::Int(runmat_value::IntValue::U32(next as u32)),
                        Value::Bool(done),
                    ])
                    .unwrap();
                    Ok(ControlFlow::<(), _>::Continue(
                        RootedValueSequence::in_context(outputs, runtime)?,
                    ))
                },
            )
            .await
            .unwrap();
        let ControlFlow::Continue(result) = result else {
            panic!("partial reader completes normally")
        };
        assert_eq!(visits.get(), 7);
        match rows {
            ReaderRows::Numeric => {
                let Value::Tensor(result) = result.value() else {
                    panic!("partial rows are concatenated")
                };
                assert_eq!(result.shape(), [4, 2]);
                assert_eq!(
                    result.materialize_f64(),
                    [2., 3., 4., 5., 12., 13., 14., 15.]
                );
            }
            ReaderRows::Categorical => {
                let Value::Object(result) = result.value() else {
                    panic!("categorical callback classes are retained");
                };
                assert!(result.is_class(CATEGORICAL_CLASS));
                assert_eq!(
                    categorical_categories(result).unwrap(),
                    ["first", "shared", "last"]
                );
                assert_eq!(
                    categorical_observation_labels(result).unwrap(),
                    [
                        None,
                        Some("shared".to_owned()),
                        Some("last".to_owned()),
                        Some("last".to_owned())
                    ],
                );
            }
            ReaderRows::Table | ReaderRows::Timetable => {
                let Value::Object(result) = result.value() else {
                    panic!("partial tabular rows retain their class")
                };
                assert!(result.is_class(if matches!(rows, ReaderRows::Timetable) {
                    TIMETABLE_CLASS
                } else {
                    TABLE_CLASS
                }));
                assert_eq!(
                    table_variable_names_from_object(result).unwrap(),
                    ["A", "B"]
                );
                let columns = table_variables_ref(result).unwrap().unwrap();
                for (name, expected) in [("A", [2., 3., 4., 5.]), ("B", [12., 13., 14., 15.])] {
                    let Some(Value::Tensor(values)) = columns.fields.get(name) else {
                        panic!("tabular numeric column")
                    };
                    assert_eq!(values.shape(), [4, 1]);
                    assert_eq!(values.materialize_f64(), expected);
                }
                let metadata = table_public_properties(result).unwrap();
                assert_eq!(
                    metadata.fields.get(DESCRIPTION),
                    Some(&Value::string("first batch"))
                );
                let Some(Value::StringArray(units)) = metadata.fields.get(VARIABLE_UNITS) else {
                    panic!("tabular variable units")
                };
                assert_eq!(units.data()[0].as_str(), Some("m"));
                assert_eq!(units.data()[1].as_str(), Some("s"));
                if matches!(rows, ReaderRows::Timetable) {
                    let Some(Value::Object(times)) = timetable_row_times(result).unwrap() else {
                        panic!("timetable retains its typed row axis")
                    };
                    assert!(times.is_class(runmat_types::standard::DURATION));
                    let Some(Value::Tensor(times)) =
                        times.property(runmat_builtins::DURATION_DAYS_PROPERTY)
                    else {
                        panic!("duration payload")
                    };
                    assert_eq!(times.materialize_f64(), [2., 3., 4., 5.]);
                }
            }
        }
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
                    verify_partial_readers(&runtime).await;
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
