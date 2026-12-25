use runmat_execution::cancellation::CancellationToken;
use runmat_mex::{
    MexCallOutput, MexCancellationScope, MexDiagnostic, MexEngineCompletion, MexHostServices,
};
use runmat_value::Value;

use crate::context::RuntimeContext;
use crate::execution::{RootedValue, RootedValueLease, RootedValueSequence};
mod origin;
pub(super) use origin::{
    OriginMexBoundaryAdapter, OriginMexBoundaryServices, OriginMexCompletionFuture,
    OriginMexOperation,
};

/// Runtime-owned callback authority for one active MEX invocation.
///
/// The exact invocation context is retained so native execution sees its
/// scoped workspace service instead of falling back to a process-global
/// interpreter workspace.
pub struct RuntimeMexHostServices {
    runtime: RuntimeContext,
}

impl RuntimeMexHostServices {
    pub fn new(runtime: RuntimeContext) -> Self {
        Self { runtime }
    }

    pub(crate) async fn call_rooted(
        &self,
        function: &str,
        arguments: Vec<Value>,
        requested_outputs: usize,
    ) -> Result<RootedValueSequence, crate::RuntimeError> {
        let input_roots = RootedValueLease::for_values(arguments.iter())
            .map_err(|error| error.into_runtime_error())?;
        let result = crate::call_feval_sequence_async_with_outputs_in_context(
            &self.runtime,
            Value::from(function),
            &arguments,
            requested_outputs,
        )
        .await;
        drop(input_roots);
        result
    }

    pub(crate) fn with_request_cancellation(&self, cancellation: CancellationToken) -> Self {
        let combined = self.runtime.cancellation().or(&cancellation);
        Self::new(self.runtime.clone().with_cancellation_token(combined))
    }

    pub(crate) async fn eval_rooted(&self, command: String) -> Result<(), crate::RuntimeError> {
        crate::call_builtin_async_with_outputs_in_context(
            &self.runtime,
            "eval",
            &[Value::string(command)],
            0,
        )
        .await
        .map(|_| ())
    }

    pub(crate) async fn get_object_property_rooted(
        &self,
        object: Value,
        index: usize,
        name: String,
    ) -> Result<RootedValue, MexDiagnostic> {
        let object = RootedValue::new(object)
            .map_err(|error| runtime_diagnostic(error.into_runtime_error()))?
            .try_map_owned(select_object_element_at(index), |error| {
                runtime_diagnostic(error.into_runtime_error())
            })?;
        object
            .with_owned_async(|object| {
                self.runtime
                    .scope(crate::object::resolve::load_member_with_context(
                        Some(&self.runtime),
                        object,
                        name,
                        false,
                        None,
                    ))
            })
            .await
            .map_err(runtime_diagnostic)
    }

    pub(crate) async fn set_object_property_rooted(
        &self,
        object: Value,
        index: usize,
        name: String,
        value: Value,
    ) -> Result<RootedValue, MexDiagnostic> {
        let object = RootedValue::new(object)
            .map_err(|error| runtime_diagnostic(error.into_runtime_error()))?;
        let value = RootedValue::new(value)
            .map_err(|error| runtime_diagnostic(error.into_runtime_error()))?;
        object
            .with_owned_async(|object| async {
                match object {
                    Value::ObjectArray(array) => {
                        let selected = array
                            .data()
                            .get(index)
                            .cloned()
                            .ok_or_else(|| object_index_diagnostic(index, array.len()))?;
                        let selected = RootedValue::new(selected)
                            .map_err(|error| runtime_diagnostic(error.into_runtime_error()))?;
                        let updated = selected
                            .with_owned_async(|selected| {
                                value.with_owned_async(|value| {
                                    self.runtime.scope(
                                        crate::object::resolve::store_member_in_context(
                                            &self.runtime,
                                            selected,
                                            name,
                                            value,
                                            None,
                                            |_, _| {},
                                        ),
                                    )
                                })
                            })
                            .await
                            .map_err(runtime_diagnostic)?;
                        updated.with_owned(|updated| {
                            let mut output =
                                crate::execution::object_array::ObjectArrayConstruction::new_retaining_shape(
                                    Some(&self.runtime),
                                    crate::execution::object_array::Class::Owner(
                                        array.class_name_owner(),
                                    ),
                                    array.len(),
                                    array.shape_owner(),
                                    array.selected_provenance().iter(),
                                    array.has_unselected_provenance(),
                                )
                                .map_err(runtime_diagnostic)?;
                            for (ordinal, child) in array.data().iter().enumerate() {
                                output
                                    .push(if ordinal == index {
                                        updated.clone()
                                    } else {
                                        child.clone()
                                    })
                                    .map_err(runtime_diagnostic)?;
                            }
                            output.finish().map_err(runtime_diagnostic)
                        })
                    }
                    object if index == 0 => value
                        .with_owned_async(|value| {
                            self.runtime
                                .scope(crate::object::resolve::store_member_in_context(
                                    &self.runtime,
                                    object,
                                    name,
                                    value,
                                    None,
                                    |_, _| {},
                                ))
                        })
                        .await
                        .map_err(runtime_diagnostic),
                    _ => Err(object_index_diagnostic(index, 1)),
                }
            })
            .await
    }
}

fn select_object_element_at(index: usize) -> impl FnOnce(Value) -> Result<Value, MexDiagnostic> {
    move |object| select_object_element(object, index)
}

struct RuntimeMexCallOutput {
    sequence: RootedValueSequence,
    requested_outputs: usize,
}

struct RuntimeMexValueOutput(RootedValue);

impl MexCallOutput for RuntimeMexValueOutput {
    fn publish(
        self: Box<Self>,
        sink: &mut dyn FnMut(Value) -> Result<(), MexDiagnostic>,
    ) -> Result<(), MexDiagnostic> {
        self.0.with_owned(sink)
    }
}

fn rooted_output(value: Value) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
    Ok(Box::new(RuntimeMexValueOutput(
        RootedValue::new(value).map_err(|error| runtime_diagnostic(error.into_runtime_error()))?,
    )))
}

impl MexCallOutput for RuntimeMexCallOutput {
    fn publish(
        self: Box<Self>,
        sink: &mut dyn FnMut(Value) -> Result<(), MexDiagnostic>,
    ) -> Result<(), MexDiagnostic> {
        let Self {
            sequence,
            requested_outputs,
        } = *self;
        sequence.with_owned_sequence(|sequence| {
            let values = crate::sequence::ResolveValueSequence::resolve(
                sequence,
                runmat_types::SequenceUse::SelectPrefix {
                    count: requested_outputs,
                },
                crate::sequence::SequenceResolutionContext::default(),
            )
            .map_err(runtime_diagnostic)?;
            let values = values.try_into_owned().map_err(|_| {
                runtime_diagnostic(crate::sequence::sequence_error_to_runtime(
                    runmat_value::ValueSequenceError::SharedOutputStorage,
                ))
            })?;
            for value in values {
                sink(value)?;
            }
            Ok(())
        })
    }
}

impl MexHostServices for RuntimeMexHostServices {
    fn cancellation_scope(&self, cancellation: CancellationToken) -> Box<dyn MexCancellationScope> {
        let combined = self.runtime.cancellation().or(&cancellation);
        let previous = self.runtime.replace_cancellation_token(combined);
        Box::new(RuntimeMexCancellationScope {
            runtime: self.runtime.clone(),
            previous: Some(previous),
        })
    }

    fn eval(&self, command: &str) -> Result<(), MexDiagnostic> {
        pollster::block_on(self.eval_rooted(command.to_string())).map_err(runtime_diagnostic)
    }

    fn eval_captured(&self, command: &str) -> MexEngineCompletion<()> {
        captured_completion(&self.runtime, || self.eval(command))
    }

    fn call(
        &self,
        function: &str,
        arguments: Vec<Value>,
        requested_outputs: usize,
    ) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
        let sequence = pollster::block_on(self.call_rooted(function, arguments, requested_outputs))
            .map_err(runtime_diagnostic)?;
        Ok(Box::new(RuntimeMexCallOutput {
            sequence,
            requested_outputs,
        }))
    }

    fn call_captured(
        &self,
        function: &str,
        arguments: Vec<Value>,
        requested_outputs: usize,
    ) -> MexEngineCompletion<Box<dyn MexCallOutput>> {
        captured_completion(&self.runtime, || {
            self.call(function, arguments, requested_outputs)
        })
    }

    fn get_variable(
        &self,
        workspace: &str,
        name: &str,
    ) -> Result<Option<Box<dyn MexCallOutput>>, MexDiagnostic> {
        let workspace = MexWorkspace::parse(workspace)?;
        let _scope = self.runtime.enter();
        let value = match workspace {
            MexWorkspace::Caller => self
                .runtime
                .service_ports()
                .require_workspace("read the MEX caller workspace")
                .map_err(capability_diagnostic)?
                .try_lookup_with_context(&self.runtime, name)
                .map_err(runtime_diagnostic),
            MexWorkspace::Base => {
                let owner = self
                    .runtime
                    .service_ports()
                    .require_base_workspace("read the MEX base workspace")
                    .map_err(capability_diagnostic)?
                    .owner();
                crate::workspace::lookup_logical_base_value(
                    &owner,
                    &self.runtime.session_variable_authority(),
                    name,
                )
                .map_err(runtime_diagnostic)
            }
            MexWorkspace::Global => self
                .runtime
                .session_variable_authority()
                .global_value(name)
                .map_err(runtime_diagnostic),
        }?;
        value.map(rooted_output).transpose()
    }

    fn put_variable(&self, workspace: &str, name: &str, value: Value) -> Result<(), MexDiagnostic> {
        let workspace = MexWorkspace::parse(workspace)?;
        let _scope = self.runtime.enter();
        match workspace {
            MexWorkspace::Caller => self
                .runtime
                .service_ports()
                .require_workspace("write the MEX caller workspace")
                .map_err(capability_diagnostic)?
                .assign_with_context(&self.runtime, name, value)
                .map_err(runtime_diagnostic),
            MexWorkspace::Base => {
                let base = self
                    .runtime
                    .service_ports()
                    .require_base_workspace("write the MEX base workspace")
                    .map_err(capability_diagnostic)?;
                base.assign_logical_ref_with_context(
                    &self.runtime.session_variable_authority(),
                    &self.runtime,
                    name,
                    &value,
                )
                .map_err(runtime_diagnostic)
            }
            MexWorkspace::Global => {
                crate::execution::validate_storable_value(&value).map_err(runtime_diagnostic)?;
                self.runtime
                    .session_variable_authority()
                    .store_global_with_context(&self.runtime, name, value)
                    .map_err(runtime_diagnostic)
            }
        }
    }

    fn get_object_property(
        &self,
        object: Value,
        name: &str,
    ) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
        let value = pollster::block_on(self.get_object_property_rooted(object, 0, name.into()))?;
        Ok(Box::new(RuntimeMexValueOutput(value)))
    }

    fn get_object_property_at(
        &self,
        object: Value,
        index: usize,
        name: &str,
    ) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
        let value =
            pollster::block_on(self.get_object_property_rooted(object, index, name.into()))?;
        Ok(Box::new(RuntimeMexValueOutput(value)))
    }

    fn set_object_property(
        &self,
        object: Value,
        name: &str,
        value: Value,
    ) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
        let value =
            pollster::block_on(self.set_object_property_rooted(object, 0, name.into(), value))?;
        Ok(Box::new(RuntimeMexValueOutput(value)))
    }

    fn set_object_property_at(
        &self,
        object: Value,
        index: usize,
        name: &str,
        value: Value,
    ) -> Result<Box<dyn MexCallOutput>, MexDiagnostic> {
        let object =
            pollster::block_on(self.set_object_property_rooted(object, index, name.into(), value))?;
        Ok(Box::new(RuntimeMexValueOutput(object)))
    }
}

fn captured_completion<T>(
    runtime: &RuntimeContext,
    operation: impl FnOnce() -> Result<T, MexDiagnostic>,
) -> MexEngineCompletion<T> {
    if let Err(error) = prepare_legacy_capture_materialization(runtime) {
        return MexEngineCompletion::from_result(Err(runtime_diagnostic(error)));
    }
    let capture = match crate::console::begin_capture() {
        Ok(capture) => capture,
        Err(error) => return MexEngineCompletion::from_result(Err(runtime_diagnostic(error))),
    };
    let result = operation();
    let entries = capture.finish_entries();
    let mut stdout = String::new();
    let mut stderr = String::new();
    for entry in entries {
        match entry.stream {
            crate::console::ConsoleStream::Stdout => stdout.push_str(&entry.text),
            crate::console::ConsoleStream::Stderr => stderr.push_str(&entry.text),
            crate::console::ConsoleStream::ClearScreen => {}
        }
    }
    MexEngineCompletion {
        result,
        stdout,
        stderr,
    }
}

fn prepare_legacy_capture_materialization(
    runtime: &RuntimeContext,
) -> Result<(), crate::RuntimeError> {
    use crate::context::host_allocation::{
        host_allocation_runtime_error, HostAllocationPolicy, HostAllocationReceipt,
    };
    let policy = HostAllocationReceipt::policy(Some(runtime)).map_err(|error| {
        host_allocation_runtime_error(
            Some(runtime),
            "RunMat:mex:CaptureUnavailable",
            "MEX captured text policy could not be established",
            error,
        )
    })?;
    if policy == HostAllocationPolicy::Managed {
        return Err(crate::runtime_error::semantic_error(
            "RunMat:mex:ManagedCaptureUnavailable",
            "MEX captured text requires an admitted language-string owner",
        ));
    }
    Ok(())
}

struct RuntimeMexCancellationScope {
    runtime: RuntimeContext,
    previous: Option<CancellationToken>,
}

impl MexCancellationScope for RuntimeMexCancellationScope {}

impl Drop for RuntimeMexCancellationScope {
    fn drop(&mut self) {
        if let Some(previous) = self.previous.take() {
            self.runtime.replace_cancellation_token(previous);
        }
    }
}

fn select_object_element(object: Value, index: usize) -> Result<Value, MexDiagnostic> {
    match object {
        Value::ObjectArray(array) => array
            .get_linear(index)
            .cloned()
            .ok_or_else(|| object_index_diagnostic(index, array.len())),
        object if index == 0 => Ok(object),
        _ => Err(object_index_diagnostic(index, 1)),
    }
}

fn object_index_diagnostic(index: usize, length: usize) -> MexDiagnostic {
    MexDiagnostic {
        identifier: Some("RunMat:MEX:ObjectIndex".into()),
        message: format!(
            "zero-based object index {index} is outside an object array with {length} elements"
        ),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MexWorkspace {
    Base,
    Caller,
    Global,
}

impl MexWorkspace {
    fn parse(workspace: &str) -> Result<Self, MexDiagnostic> {
        match workspace {
            "base" => Ok(Self::Base),
            "caller" => Ok(Self::Caller),
            "global" => Ok(Self::Global),
            _ => Err(MexDiagnostic {
                identifier: Some("RunMat:MEX:Workspace".into()),
                message: format!("unknown MEX workspace '{workspace}'"),
            }),
        }
    }
}

fn capability_diagnostic(error: crate::context::RuntimeCapabilityError) -> MexDiagnostic {
    runtime_diagnostic(error.into_runtime_error())
}

pub(crate) fn runtime_diagnostic(error: crate::RuntimeError) -> MexDiagnostic {
    MexDiagnostic {
        identifier: error.identifier().map(str::to_string),
        message: error.message().to_string(),
    }
}

#[cfg(test)]
mod tests;
