//! Named setting validators retain the canonical selected callable, never code
//! authority in the persisted recipe. Callbacks run before host transactions.
use super::*;
use crate::call::descriptor::{
    FunctionNameResolver, NameResolutionCompleteness, RepeatableCallable,
};
use crate::call::BuiltinArguments;
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::value::ValuePayload;
use runmat_value::{BoundFunctionAuthority, BoundFunctionBinding, Value};

pub(crate) struct SettingsValidator {
    name: String,
    callable: RepeatableCallable,
}
pub(super) struct ValidationEntry {
    pub(super) host: Weak<dyn RuntimePreferenceService>,
    pub(super) identity: SettingsReceiverIdentity,
    pub(super) validator: Rc<SettingsValidator>,
}
struct SelectedOnly;
impl FunctionNameResolver for SelectedOnly {
    fn resolve_function(&self, _: &str) -> Option<runmat_types::FunctionId> {
        None
    }
    fn name_resolution_completeness(&self) -> NameResolutionCompleteness {
        NameResolutionCompleteness::Complete
    }
}
fn error(message: &str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_builtin("settings")
        .with_identifier("RunMat:settings:ValidationFcn")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
fn admits(runtime: &RuntimeContext, binding: &BoundFunctionBinding) -> bool {
    match &binding.authority {
        BoundFunctionAuthority::Local { .. } => {
            binding.authority.admits_local(&runtime.session_lease())
                && binding.authority.local_lease(binding.function).is_some()
        }
        BoundFunctionAuthority::SelectedNative { origin, .. } => {
            crate::user_functions::selected_native_binding_admitted(runtime, binding, *origin)
        }
        BoundFunctionAuthority::Portable { .. } => false,
    }
}
impl SettingsValidator {
    /// Freeze the original canonical target synchronously, before any callback
    /// or mutation future can poll. Unknown source provenance never becomes a
    /// primary path function merely because its display name looks plausible.
    pub(crate) fn prepare(runtime: &RuntimeContext, value: Value) -> BuiltinResult<Rc<Self>> {
        super::super::preferences::settings::preflight(runtime).map_err(language::service_error)?;
        if !matches!(
            value,
            Value::FunctionHandle(_)
                | Value::ExternalFunctionHandle(_)
                | Value::BoundFunctionHandle(_)
                | Value::Closure(_)
        ) {
            return Err(error(
                "settings: ValidationFcn requires a named function handle on the path",
            ));
        }
        let original = RootedValue::in_context(value, runtime)?;
        let target = {
            let _scope = crate::context::RuntimeContextGuard::enter(runtime.clone());
            crate::canonicalize_callback_handle_for_semantic_resolution(original.value().clone())?
        };
        let name = match &target {
            Value::BoundFunctionHandle(handle) if handle.source_role == runmat_types::FunctionSourceRole::Primary
                && handle.source_file.is_some() && admits(runtime, &BoundFunctionBinding { function: handle.function, authority: handle.authority.clone() }) => handle.name.as_str(),
            Value::Closure(closure) if closure.source_role == runmat_types::FunctionSourceRole::Primary
                && closure.source_file.is_some() && closure.captures.is_empty() && closure.lexical_environment.is_none()
                && closure.binding.as_ref().is_some_and(|binding| admits(runtime, binding)) => closure.function_name.as_str(),
            Value::FunctionHandle(name) | Value::ExternalFunctionHandle(name)
                if runmat_builtins::builtin_catalog_entry_by_name(name.name()).is_some() => name.name(),
            _ => return Err(error("settings: ValidationFcn needs actual named path-function authority; anonymous, nested, local, unknown and unbound source handles are unsupported")),
        };
        if !crate::is_well_formed_qualified_name(name) {
            return Err(error("settings: ValidationFcn has no canonical path name"));
        }
        let name = name.to_owned();
        let callable = RepeatableCallable::select_rooted(
            Some(runtime),
            RootedValue::in_context(target, runtime)?,
            &SelectedOnly,
        )?;
        Ok(Rc::new(Self { name, callable }))
    }
    pub(crate) fn name(&self) -> &str {
        &self.name
    }
    pub(super) async fn validate_payload(
        &self,
        receiver: &SettingsReceiver,
        runtime: &RuntimeContext,
        payload: &ValuePayload,
    ) -> Result<(), PreferenceServiceError> {
        let mut budget = runtime.cpu_cooperation();
        let value =
            super::super::preferences::decode_selected_preference(payload, &mut budget, runtime)
                .await?;
        let arguments =
            BuiltinArguments::from_borrowed(std::slice::from_ref(&value), Some(runtime))
                .map_err(PreferenceServiceError::Validation)?;
        receiver.check(runtime)?;
        self.callable
            .invoke_retained(Some(runtime), arguments, 0)
            .await
            .map_err(PreferenceServiceError::Validation)?;
        Ok(())
    }
}

impl SettingsReceiver {
    pub(super) fn selected_validator(
        &self,
        runtime: &RuntimeContext,
    ) -> Option<Rc<SettingsValidator>> {
        runtime
            .state()
            .settings
            .borrow()
            .validators
            .iter()
            .find(|entry| same_host(&entry.host, &self.host) && entry.identity == self.identity)
            .map(|entry| entry.validator.clone())
    }
    pub(super) async fn prepare_validated_mutation(
        &self,
        runtime: &RuntimeContext,
        mutation: &CustomSettingsMutation,
        selected: Option<&Rc<SettingsValidator>>,
    ) -> Result<Option<super::super::PreparedSettingsMutation>, PreferenceServiceError> {
        self.identity
            .matches_operation(mutation)
            .map_err(|message| invalid(&message))?;
        let function = match mutation {
            CustomSettingsMutation::AddSetting {
                validation_function,
                ..
            } => validation_function.as_deref(),
            CustomSettingsMutation::SetPersonalValue { .. } => {
                let snapshot = self.snapshot(runtime).await?;
                let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
                    return Err(invalid("validation requires a setting"));
                };
                if setting.read_only {
                    return Err(invalid("setting is read-only"));
                }
                // Keep this owned across preparation; the authoritative host
                // compares it again against the exact original receiver.
                return match setting.validation_function.as_deref() {
                    None => Ok(None),
                    Some(function) => self
                        .encode_and_validate(runtime, mutation, function, selected)
                        .await
                        .map(Some),
                };
            }
            _ => return Ok(None),
        };
        match function {
            None => Ok(None),
            Some(function) => {
                // Reject existing child/read-only invalid creation before any
                // validator side effects. Final transaction repeats these gates.
                let snapshot = self.snapshot(runtime).await?;
                let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
                    return Err(invalid("adding a setting requires a group"));
                };
                if let CustomSettingsMutation::AddSetting {
                    name,
                    read_only,
                    personal_value,
                    ..
                } = mutation
                {
                    super::super::preferences::settings::valid_name(name)
                        .map_err(|message| invalid(&message))?;
                    if group.groups.contains_key(name) || group.settings.contains_key(name) {
                        return Err(invalid("settings name already exists"));
                    }
                    if *read_only && personal_value.is_none() {
                        return Err(invalid(
                            "a read-only custom setting requires a personal value",
                        ));
                    }
                }
                self.encode_and_validate(runtime, mutation, function, selected)
                    .await
                    .map(Some)
            }
        }
    }
    async fn encode_and_validate(
        &self,
        runtime: &RuntimeContext,
        mutation: &CustomSettingsMutation,
        function: &str,
        selected: Option<&Rc<SettingsValidator>>,
    ) -> Result<super::super::PreparedSettingsMutation, PreferenceServiceError> {
        let validator = selected.filter(|selected| selected.name() == function)
            .ok_or_else(|| invalid("settings validator authority is unavailable in this session; its persisted name is not executable authority"))?;
        let mut budget = runtime.cpu_cooperation();
        let mutation =
            super::super::preferences::settings::encode(mutation, &mut budget, runtime).await?;
        let payload = match &mutation {
            CustomSettingsMutation::AddSetting { personal_value, .. } => personal_value.as_ref(),
            CustomSettingsMutation::SetPersonalValue { value, .. } => Some(value),
            _ => None,
        };
        let proof = if let Some(payload) = payload {
            validator.validate_payload(self, runtime, payload).await?;
            Some(
                super::super::preferences::settings::SettingsValidationProof {
                    function: function.to_owned(),
                    value: payload.clone(),
                },
            )
        } else {
            None
        };
        // Never retry a callback after reentrant removal, reset or cancellation.
        self.snapshot(runtime).await?;
        Ok(super::super::PreparedSettingsMutation { mutation, proof })
    }
}
