//! Selected datastore inputs and rooted file or partial-file observations.

use super::input::{FileInput, InputOwner};
use super::{
    allocation_error, error,
    input::{filesystem, locations, resolve_file_locations, BatchAuthority},
    suffix::Suffix,
};
use crate::builtins::strings::transform::extract::FileCellExtraction;
use crate::builtins::table::prelude::FILE_DATASTORE_CLASS;
use crate::call::descriptor::{CallableTarget, RepeatableCallable};
use crate::context::{host_allocation::CapturedHostAllocation, RuntimeContext};
use crate::execution::{RootedValue, RootedValueSequence, RootedValues};
use crate::{BuiltinResult, RuntimeError};
use runmat_builtins::FileDatastoreReadMode;
use runmat_types::{BuiltinId, EffectKind};
use runmat_value::{
    CellArray, CharArray, DeferredFileDatastoreLocation, DeferredFileDatastoreOperation,
    DeferredTallPlan, ObjectInstance, Tensor, Value,
};
use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::Weak;

pub(super) fn capture(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    descriptor: ObjectInstance,
) -> BuiltinResult<DeferredTallPlan> {
    let _scope = runtime.enter();
    let input = FileInput::capture().map_err(|source| filesystem("tall", source))?;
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

    let locations = if let Some(cursor) = descriptor.observation_cursor() {
        let transaction = cursor
            .begin(&runtime.session_lease())
            .map_err(|_| unsupported("tall"))?;
        let source = selected_source(&input, &descriptor, transaction.source(), &generation)?;
        let locations = source.locations.clone();
        transaction
            .observe(source)
            .map_err(|_| unsupported("tall"))?;
        locations
    } else {
        resolve_file_locations(&input, &descriptor)?
    };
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
        locations,
        builtin_reader,
        uniform,
    ))
}

fn selected_source(
    input: &FileInput,
    descriptor: &ObjectInstance,
    original: Option<&std::sync::Arc<runmat_value::ObservationSource>>,
    generation: &Weak<()>,
) -> BuiltinResult<std::sync::Arc<runmat_value::ObservationSource>> {
    if let Some(source) = original {
        if !source.generation.ptr_eq(generation) {
            return Err(error(
                "read",
                "RunMat:tall:StaleInput",
                "the immutable datastore input selection has changed",
            ));
        }
        return Ok(source.clone());
    }
    Ok(std::sync::Arc::new(runmat_value::ObservationSource {
        generation: generation.clone(),
        locations: resolve_file_locations(input, descriptor)?,
    }))
}

pub(in crate::builtins::table::builtins) async fn access(
    runtime: Option<&RuntimeContext>,
    descriptor: &ObjectInstance,
    caller: &'static str,
    outputs: usize,
) -> BuiltinResult<Value> {
    let (runtime, allocation) = super::require_unbounded_session(runtime, caller)?;
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let input = {
        let _scope = runtime.enter();
        FileInput::capture().map_err(|cause| filesystem(caller, cause))?
    };
    let generation = input
        .input_generation()
        .map_err(|cause| filesystem(caller, cause))?;
    let read = descriptor_reader(runtime, descriptor, caller)?;
    if read.mode != FileDatastoreReadMode::File {
        return Err(unsupported(caller));
    }
    let cursor = descriptor
        .observation_cursor()
        .ok_or_else(|| unsupported(caller))?;
    let transaction = cursor
        .begin(&runtime.session_lease())
        .map_err(|_| unsupported(caller))?;
    let source = selected_source(&input, descriptor, transaction.source(), &generation)?;
    if caller == "reset" {
        transaction.reset(source).map_err(|_| unsupported(caller))?;
        return Ok(Value::output_list(Vec::new()));
    }
    let (position, row) = if caller == "preview" {
        (0, 0)
    } else {
        transaction.position()
    };
    let mut next_position = (position.saturating_add(1), 0);
    let result = {
        let authority = BatchAuthority::<FileInput>::capture(runtime, &allocation, &generation)?;
        let mut paths = locations::Cursor::file_datastore(&source.locations, read.sources);
        // Traverse metadata only. Earlier ReadFcn calls must never be replayed.
        for _ in 0..position {
            if authority
                .guard(paths.next((&authority.input).into(), runtime))
                .await?
                .is_none()
            {
                return Err(unsupported(caller));
            }
        }
        let next = authority
            .guard(paths.next((&authority.input).into(), runtime))
            .await?;
        if caller == "hasdata" {
            Value::Bool(next.is_some())
        } else {
            let path = next.ok_or_else(super::super::datastores::no_more_data)?;
            let reader = select_reader(runtime, &allocation, read.reader)?;
            let mut batches = SelectedFileBatches {
                authority,
                reader,
                mode: read.mode,
                paths,
                partial: None,
                interrupted: false,
            };
            let mut value = batches
                .invoke(path.clone(), None)
                .await?
                .ok_or_else(|| unsupported(caller))?
                .into_value_and_lease()
                .0;
            if let Some(size) = read.rows {
                let height = crate::builtins::table::object::value_row_count(&value)?;
                if row > height {
                    return Err(unsupported(caller));
                }
                let limit = if caller == "preview" { 8 } else { size };
                let end = row.saturating_add(limit).min(height);
                if end < height {
                    next_position = (position, end);
                }
                if row > 0 || end < height {
                    let table = crate::builtins::table::object::table_object(&value)
                        .ok_or_else(|| unsupported(caller))?;
                    let selected = (row..end).collect::<Vec<_>>();
                    value = super::super::selectors::select_tabular_preview(
                        Some(runtime),
                        table,
                        &selected,
                        caller,
                    )?;
                }
            }
            if outputs == 2 {
                let filename = path.to_str().ok_or_else(|| unsupported(caller))?;
                let info = super::super::datastores::call(
                    Some(runtime),
                    "struct",
                    &[
                        Value::from("Filename"),
                        Value::CharArray(CharArray::new_row(filename)),
                    ],
                )
                .await?;
                Value::output_list(vec![value, info])
            } else {
                value
            }
        }
    };
    if caller == "read" {
        transaction.advance(source, next_position)
    } else {
        transaction.observe(source)
    }
    .map_err(|_| unsupported(caller))?;
    Ok(result)
}

fn descriptor_reader<'a>(
    runtime: &RuntimeContext,
    descriptor: &'a ObjectInstance,
    caller: &'static str,
) -> BuiltinResult<DescriptorRead<'a>> {
    let text = descriptor.is_class(runmat_builtins::TEXT_DATASTORE_CLASS);
    let class = if text {
        runmat_builtins::TEXT_DATASTORE_CLASS
    } else {
        FILE_DATASTORE_CLASS
    };
    let issuance = crate::class_registry::issue_builtin_class_in_context(runtime, &class.owned())
        .ok_or_else(|| unsupported(caller))?;
    if !descriptor.is_class(class)
        || descriptor.selected_class().is_some()
        || (descriptor.has_native_payload() && descriptor.observation_cursor().is_none())
        || descriptor.dynamic_property_count() != 0
        || !(if text {
            descriptor.property_count() == 3
        } else {
            matches!(descriptor.property_count(), 5 | 6)
        })
        || !issuance.is_current_in_context(runtime)
    {
        return Err(unsupported(caller));
    }
    if text {
        let size = descriptor
            .property("ReadSize")
            .ok_or_else(|| unsupported(caller))?;
        let limit = if crate::builtins::table::parsing::scalar_text(size, "ReadSize")
            .is_ok_and(|s| s.eq_ignore_ascii_case("file"))
        {
            usize::MAX
        } else {
            super::super::constructors::array_datastore_positive_double_integer(size, "ReadSize")?
        };
        return Ok(DescriptorRead {
            reader: None,
            rows: Some(limit),
            mode: FileDatastoreReadMode::File,
            uniform: true,
            sources: locations::Options::from_descriptor(descriptor, caller)?,
        });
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
        reader: Some(reader),
        rows: None,
        mode,
        uniform,
        sources: locations::Options::from_descriptor(descriptor, caller)?,
    })
}

struct DescriptorRead<'a> {
    reader: Option<&'a Value>,
    rows: Option<usize>,
    mode: FileDatastoreReadMode,
    uniform: bool,
    sources: locations::Options,
}

fn select_reader(
    runtime: &RuntimeContext,
    allocation: &CapturedHostAllocation,
    value: Option<&Value>,
) -> BuiltinResult<RepeatableCallable> {
    let Some(value) = value else {
        return RepeatableCallable::from_compiled_builtin(runtime, BuiltinId("readtable".into()));
    };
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
/// selected file. Retaining or reducing its observations belongs to callers.
struct SelectedFileBatches<'a> {
    authority: BatchAuthority<'a, FileInput>,
    reader: RepeatableCallable,
    mode: FileDatastoreReadMode,
    paths: locations::Cursor<'a>,
    partial: Option<PartialFile>,
    interrupted: bool,
}

struct PartialFile {
    path: PathBuf,
    userdata: RootedValue,
}

impl SelectedFileBatches<'_> {
    async fn next(&mut self) -> BuiltinResult<Option<RootedValue>> {
        self.authority.check()?;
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
            let Some(path) = self
                .authority
                .guard(
                    self.paths
                        .next((&self.authority.input).into(), self.authority.runtime),
                )
                .await?
            else {
                return Ok(None);
            };
            let userdata = if self.mode == FileDatastoreReadMode::PartialFile {
                let empty = Tensor::new(Vec::new(), vec![0, 0])
                    .map_err(|source| crate::build_runtime_error(source).build())?;
                Some(RootedValue::in_captured_context(
                    Value::Tensor(empty),
                    self.authority.runtime,
                    self.authority.allocation,
                )?)
            } else {
                None
            };
            (path, userdata)
        };
        self.invoke(path, userdata).await
    }

    async fn invoke(
        &mut self,
        path: PathBuf,
        userdata: Option<RootedValue>,
    ) -> BuiltinResult<Option<RootedValue>> {
        let filename = path.to_str().ok_or_else(|| unsupported("gather"))?;
        let mut arguments = vec![Value::CharArray(CharArray::new_row(filename))];
        if let Some(userdata) = userdata.as_ref() {
            arguments.push(userdata.value().clone());
        }
        let requested_outputs = if userdata.is_some() { 3 } else { 1 };
        let arguments = RootedValues::in_context(arguments, self.authority.runtime)?;
        let result = self
            .authority
            .guard(async {
                self.authority
                    .input
                    .run_readonly(self.reader.invoke_rooted(
                        self.authority.runtime,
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
        path: PathBuf,
        result: RootedValueSequence,
    ) -> BuiltinResult<(RootedValue, Option<PartialFile>)> {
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
        let data = RootedValue::in_captured_context(
            data.clone(),
            self.authority.runtime,
            self.authority.allocation,
        )?;
        let next = if done {
            None
        } else {
            // Root the continuation on its own graph. Retaining the output
            // sequence lease would also pin discarded observations.
            let userdata = RootedValue::in_captured_context(
                userdata.clone(),
                self.authority.runtime,
                self.authority.allocation,
            )?;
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
    locations: &[DeferredFileDatastoreLocation],
    builtin_reader: Option<&BuiltinId>,
    operation: DeferredFileDatastoreOperation<'_>,
) -> BuiltinResult<RootedValue> {
    runtime
        .service_ports()
        .require_selected_local_effect(EffectKind::FilesystemRead)?;
    let Value::Object(descriptor) = descriptor else {
        return Err(unsupported("gather"));
    };
    let selected_read = descriptor_reader(runtime, descriptor, "gather")?;
    let authority = BatchAuthority::<FileInput>::capture(runtime, allocation, generation)?;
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
        authority,
        reader,
        mode: selected_read.mode,
        paths: locations::Cursor::file_datastore(locations, selected_read.sources),
        partial: None,
        interrupted: false,
    };
    let suffix_rows = match operation {
        DeferredFileDatastoreOperation::Rows { suffix_rows } => suffix_rows,
        DeferredFileDatastoreOperation::ExtractText(selector) if selected_read.uniform => {
            // UniformRead=true: the reads concatenate vertically into one
            // text column, and extract applies to that column as it does to
            // in-memory text (one result row per text row).
            let mut rows = Suffix::new(None);
            while let Some(observation) = batches.next().await? {
                batches
                    .authority
                    .guard(rows.append(runtime, allocation, observation))
                    .await?;
            }
            batches.authority.check()?;
            let text = batches
                .authority
                .guard(rows.finish(runtime, allocation))
                .await?;
            batches.authority.check()?;
            let extracted = batches
                .authority
                .guard(
                    crate::builtins::strings::transform::extract::extract_retained_rows(
                        runtime,
                        text.value(),
                        selector,
                        None,
                    ),
                )
                .await?;
            let result = RootedValue::in_captured_context(extracted, runtime, allocation)?;
            batches.authority.check()?;
            return Ok(result);
        }
        DeferredFileDatastoreOperation::ExtractText(selector) => {
            let mut extraction = batches
                .authority
                .guard(FileCellExtraction::new(runtime, selector))
                .await?;
            while let Some(observation) = batches.next().await? {
                batches
                    .authority
                    .guard(extraction.append(observation.value()))
                    .await?;
            }
            batches.authority.check()?;
            let value = extraction.finish()?;
            let result = RootedValue::in_captured_context(value, runtime, allocation)?;
            batches.authority.check()?;
            return Ok(result);
        }
    };
    let mut budget = runtime.cpu_cooperation();
    let mut rows = if selected_read.uniform {
        CollectedRows::Uniform(Suffix::new(suffix_rows))
    } else {
        CollectedRows::Cells(VecDeque::new())
    };
    while let Some(observation) = batches.next().await? {
        match &mut rows {
            CollectedRows::Uniform(rows) => {
                batches
                    .authority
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
            .authority
            .guard(async {
                budget
                    .checkpoint(1)
                    .await
                    .map_err(|cause| cause.into_runtime_error_in_context(Some(runtime)))
            })
            .await?;
    }
    batches.authority.check()?;
    let rooted = match rows {
        CollectedRows::Uniform(rows) => {
            batches
                .authority
                .guard(rows.finish(runtime, allocation))
                .await?
        }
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
    batches.authority.check()?;
    Ok(rooted)
}

#[allow(clippy::large_enum_variant)]
enum CollectedRows {
    Cells(VecDeque<RootedValue>),
    Uniform(Suffix),
}

pub(super) fn unsupported(caller: &'static str) -> RuntimeError {
    error(
        caller,
        "RunMat:tall:UnsupportedFileDatastore",
        "expected immutable file or folder locations and an exact selected ReadFcn",
    )
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
