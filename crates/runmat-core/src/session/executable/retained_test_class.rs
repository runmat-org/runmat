//! One local class-test lifecycle retains its selected source graph.

use std::sync::Arc;

use runmat_runtime::call::descriptor::CallableTarget;
use runmat_runtime::call::BuiltinArguments;
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::execution::RootedValue;
use runmat_runtime::object::protocol::{
    resolve_declared_object_method, ObjectAccessContext, ResolvedObjectMethodTarget,
};
use runmat_runtime::testing::SelectedTestClassInstance;
use runmat_test::context::TestExecutionContext;
use runmat_test::descriptor::{
    FixtureDescriptor, ParameterDescriptor, ProcedureDescriptor, ProcedureKind,
};
use runmat_types::{ClassIdentity, ClassMethodOwner, ClassMethodRole, FunctionId, MethodName};
use runmat_value::{BoundFunctionBinding, LexicalEnvironment};

use super::{
    ensure_invocation_allowed, runtime_error, DirectInvocation, InvocationResult,
    PreparedDirectExecutable, RunError, RunMatSession,
};
use crate::{ExecutableUnit, InvocationControl};

pub(crate) struct RetainedTestClassExecution {
    unit: ExecutableUnit,
    prepared: PreparedDirectExecutable,
    class: SelectedTestClassInstance,
    method: Option<(TestExecutionContext, SelectedTestClassInstance)>,
}

impl RunMatSession {
    pub(crate) async fn construct_retained_test_class(
        &mut self,
        unit: ExecutableUnit,
        class: ClassIdentity,
        control: &InvocationControl,
    ) -> Result<RetainedTestClassExecution, RunError> {
        let source = unit.primary_source_id().map_err(case_error)?;
        let function = unit
            .source_constructor_function_id(&class, source)
            .ok_or_else(|| {
                case_error("the frozen test class source does not own this constructor")
            })?;
        let prepared = self.prepare_direct_executable(&unit)?;
        let runtime = prepared.runtime.clone();
        let binding = prepared
            .bytecode
            .function_registry
            .exact_bound_binding(function)
            .ok_or_else(|| case_error("the selected test class constructor has no live binding"))?;
        let arguments = BuiltinArguments::from_borrowed(&[], Some(&runtime))?;
        let output = self
            .invoke_retained_test_binding(
                &unit,
                &prepared,
                &runtime,
                binding.clone(),
                arguments,
                1,
                control,
                None,
            )
            .await?
            .try_into_single()?;
        let class = SelectedTestClassInstance::admit(&runtime, class, binding, output)?;
        Ok(RetainedTestClassExecution {
            unit,
            prepared,
            class,
            method: None,
        })
    }

    #[allow(clippy::too_many_arguments)]
    async fn invoke_retained_test_binding(
        &mut self,
        unit: &ExecutableUnit,
        prepared: &PreparedDirectExecutable,
        runtime: &RuntimeContext,
        binding: BoundFunctionBinding,
        arguments: BuiltinArguments,
        requested_outputs: usize,
        control: &InvocationControl,
        lexical_environment: Option<LexicalEnvironment>,
    ) -> InvocationResult {
        ensure_invocation_allowed(control, runtime)?;
        let _input = self.install_lifecycle_input();
        let mut result = runtime
            .scope(self.invoke_executable_in_context(
                unit,
                DirectInvocation::Bound {
                    binding,
                    arguments,
                    requested_outputs,
                    lexical_environment,
                },
                control,
                runtime,
                &prepared.bytecode,
                None,
            ))
            .await;
        if let Some(host) = runtime.service_ports().host() {
            if let Err(failure) = host.check_execution() {
                result = Err(failure.into());
            }
        }
        self.settle_executable_lifecycle(result).await
    }
}

impl RetainedTestClassExecution {
    pub(crate) fn unit(&self) -> &ExecutableUnit {
        &self.unit
    }

    fn fixture_definition(
        &self,
        procedure: &ProcedureDescriptor,
    ) -> Result<(FunctionId, &ClassMethodOwner), RunError> {
        let (declaring_class, method) = procedure
            .semantic_path
            .rsplit_once("/fixture/")
            .filter(|(_, method)| *method == procedure.display_name.as_str())
            .ok_or_else(|| case_error("a fixture has no declaring method identity"))?;
        let class = ClassIdentity::new(declaring_class)
            .map_err(|_| case_error("a fixture has an invalid declaring class"))?;
        let method = MethodName::from(method);
        let source = &procedure.source;
        self.unit
            .mir()
            .functions
            .iter()
            .find_map(|(id, function)| {
                let owner = function.class_method_owner.as_ref()?;
                if owner.declaring_class != class
                    || owner.method != method
                    || owner.role != ClassMethodRole::Ordinary
                    || owner.is_static
                    || function.span.start != source.span.start_byte as usize
                    || function.span.end != source.span.end_byte as usize
                {
                    return None;
                }
                let selected = self
                    .unit
                    .source_map()
                    .entries()
                    .iter()
                    .find(|entry| entry.source_id == function.source)?;
                (selected.owner_identity == source.owner_identity
                    && selected.relative_path == source.relative_path)
                    .then_some((*id, owner))
            })
            .ok_or_else(|| case_error("a fixture method differs from its frozen definition"))
    }

    pub(crate) fn order_fixture_methods(
        &self,
        fixtures: &mut [&FixtureDescriptor],
    ) -> Result<(), RunError> {
        let ancestry = self.class.fixture_ancestry(&self.prepared.runtime)?;
        let mut ranked = Vec::with_capacity(fixtures.len());
        for &fixture in fixtures.iter() {
            let (setup, procedure) = match (&fixture.setup, &fixture.teardown) {
                (Some(setup), None) => (true, setup),
                (None, Some(teardown)) => (false, teardown),
                (None, None) => {
                    ranked.push(((2, 0, 0), fixture));
                    continue;
                }
                _ => {
                    return Err(case_error(
                        "a declared TestCase fixture owns exactly one method",
                    ))
                }
            };
            let source = &procedure.source;
            let (_, owner) = self.fixture_definition(procedure)?;
            let level = ancestry
                .iter()
                .position(|class| &owner.declaring_class == class)
                .ok_or_else(|| {
                    case_error("a fixture method is outside the selected TestCase hierarchy")
                })?;
            // The plan remains canonical by ID. Both executors enter the
            // selected hierarchy base-first and unwind declared cleanup;
            // dynamic cleanups keep the scheduler's LIFO order.
            let direction = if setup {
                (0, ancestry.len() - 1 - level)
            } else {
                (1, level)
            };
            ranked.push(((direction.0, direction.1, source.span.start_byte), fixture));
        }
        ranked.sort_by_key(|(key, _)| *key);
        for (slot, (_, fixture)) in fixtures.iter_mut().zip(ranked) {
            *slot = fixture;
        }
        Ok(())
    }

    pub(crate) fn receiver(
        &mut self,
        class_level: bool,
        attempt: &TestExecutionContext,
    ) -> Result<RootedValue, RunError> {
        if class_level {
            return Ok(self.class.receiver().clone());
        }
        if self
            .method
            .as_ref()
            .is_none_or(|(owner, _)| owner != attempt)
        {
            self.method = Some((
                attempt.clone(),
                self.class.copy_for_method(&self.prepared.runtime)?,
            ));
        }
        Ok(self
            .method
            .as_ref()
            .expect("selected method instance")
            .1
            .receiver()
            .clone())
    }

    pub(crate) async fn invoke(
        &self,
        session: &mut RunMatSession,
        procedure: &ProcedureDescriptor,
        receiver: &RootedValue,
        parameters: &[ParameterDescriptor],
        control: &InvocationControl,
    ) -> InvocationResult {
        let runtime = &self.prepared.runtime;
        let (runtime, id, binding) = if matches!(
            procedure.kind,
            ProcedureKind::Fixture | ProcedureKind::Teardown
        ) {
            let (id, owner) = self.fixture_definition(procedure)?;
            let (runtime, binding) = self
                .class
                .prepare_declared_fixture(runtime, receiver, owner)?;
            if binding.function != id.0 {
                return Err(case_error(
                    "the fixture body does not match the discovered declaration",
                ));
            }
            (runtime, id, binding)
        } else {
            if procedure.kind != ProcedureKind::Method {
                return Err(case_error(
                    "the selected test procedure is not an instance method",
                ));
            }
            let name = procedure
                .semantic_path
                .rsplit('/')
                .next()
                .ok_or_else(|| case_error("the selected test method has no name"))?;
            let method = {
                let _selected = runtime.enter();
                resolve_declared_object_method(
                    receiver.value(),
                    &MethodName::from(name),
                    &ObjectAccessContext::default(),
                )?
            }
            .ok_or_else(|| case_error("the selected test instance has no matching method"))?;
            let ResolvedObjectMethodTarget::Selected(facts, owner, binding) = method.target else {
                return Err(case_error(
                    "the test method does not belong to the frozen class product",
                ));
            };
            let id = FunctionId(binding.function);
            let function = self
                .unit
                .mir()
                .functions
                .get(&id)
                .filter(|code| code.class_method_owner.as_ref() == Some(&owner))
                .ok_or_else(|| {
                    case_error("the selected test method has no original compiler definition")
                })?;
            self.unit
                .source_map()
                .entries()
                .iter()
                .find(|source| source.source_id == function.source)
                .filter(|source| {
                    source.owner_identity == procedure.source.owner_identity
                        && source.relative_path == procedure.source.relative_path
                })
                .ok_or_else(|| {
                    case_error(
                        "the selected method source differs from the frozen discovery result",
                    )
                })?;
            if function.span.start != procedure.source.span.start_byte as usize
                || function.span.end != procedure.source.span.end_byte as usize
            {
                return Err(case_error(
                    "the selected method span differs from the frozen discovery result",
                ));
            }
            let declaration = facts
                .method_by_owner(&owner)
                .filter(|method| method.binding.as_ref() == Some(&binding))
                .map(|method| Arc::clone(&method.declaration))
                .ok_or_else(|| case_error("the selected method has no exact class declaration"))?;
            let runtime = runtime
                .clone()
                .with_selected_object_class(facts.clone())
                .with_selected_method_body(facts, declaration);
            (runtime, id, binding)
        };
        let code = self
            .prepared
            .bytecode
            .function_registry
            .get_owned(
                id,
                binding.authority.local_lease(id.0).ok_or_else(|| {
                    case_error("the selected test method has no definition lease")
                })?,
            )
            .ok_or_else(|| {
                case_error("the selected method's original definition is unavailable")
            })?;
        // The lexical slots omit discarded arguments. Use the positional
        // layout for methods such as testCase(~, data) so data stays second.
        let mut args = vec![receiver.value().clone()];
        let mut append_parameter = |slot: usize| -> Result<(), RunError> {
            let name = code
                .var_names
                .get(&slot)
                .ok_or_else(|| case_error("the selected test parameter has no name"))?;
            let value = parameters
                .iter()
                .find(|parameter| &parameter.name == name)
                .ok_or_else(|| {
                    case_error("the selected test method parameter was not discovered")
                })?;
            args.push(crate::testing::test_parameter_from_json(&value.value).map_err(case_error)?);
            Ok(())
        };
        if let Some(layout) = &code.ordered_inputs {
            let [_, inputs @ ..] = layout.targets().fixed() else {
                return Err(case_error(
                    "the selected test method has no receiver parameter",
                ));
            };
            for input in inputs {
                match input {
                    runmat_types::FunctionInputTarget::Bind(slot) => append_parameter(slot.0)?,
                    runmat_types::FunctionInputTarget::Ignore => {
                        return Err(case_error("a discarded test parameter has no name"))
                    }
                }
            }
        } else {
            let [_, inputs @ ..] = code.input_slots.as_slice() else {
                return Err(case_error(
                    "the selected test method has no receiver parameter",
                ));
            };
            for slot in inputs {
                append_parameter(*slot)?;
            }
        }
        let arguments = BuiltinArguments::from_borrowed(&args, Some(&runtime))?;
        session
            .invoke_retained_test_binding(
                &self.unit,
                &self.prepared,
                &runtime,
                binding,
                arguments,
                0,
                control,
                None,
            )
            .await
    }

    pub(crate) async fn invoke_callback(
        &self,
        session: &mut RunMatSession,
        callback: RootedValue,
        arguments: BuiltinArguments,
        control: &InvocationControl,
    ) -> InvocationResult {
        let runtime = &self.prepared.runtime;
        let callable = crate::callable_selection::select(
            runtime,
            &self.prepared.bytecode.function_registry,
            callback,
        )?;
        let (binding, environment) = match callable.selected_target() {
            CallableTarget::Bound(binding) => (binding.clone(), None),
            CallableTarget::BoundLexical { binding, closure } => (
                binding.clone(),
                closure.as_closure().lexical_environment.clone(),
            ),
            _ => {
                ensure_invocation_allowed(control, runtime)?;
                return runtime
                    .scope(callable.invoke_retained(Some(runtime), arguments, 0))
                    .await
                    .map_err(RunError::Runtime);
            }
        };
        let arguments =
            BuiltinArguments::new(callable.prepare_arguments(Some(runtime), arguments)?);
        session
            .invoke_retained_test_binding(
                &self.unit,
                &self.prepared,
                runtime,
                binding,
                arguments,
                0,
                control,
                environment,
            )
            .await
    }
}

fn case_error(message: impl Into<String>) -> RunError {
    runtime_error("RunMat:Testing:SelectedTestCase", message)
}
