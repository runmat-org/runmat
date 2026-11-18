//! Named setting validators retain the canonical selected callable, never code
//! authority in the persisted recipe. Callbacks run before host transactions.
use super::super::preferences::settings::{
    effective_validation, mutation_validation, SettingsValidationRecipe,
};
use super::*;
use crate::call::descriptor::{
    FunctionNameResolver, NameResolutionCompleteness, RepeatableCallable,
};
use crate::call::BuiltinArguments;
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::value::ValuePayload;
use runmat_value::{BoundFunctionAuthority, BoundFunctionBinding, Value};
mod reacquire;

pub(crate) struct SettingsValidator {
    name: String,
    callable: RepeatableCallable,
}
pub(super) struct ValidationEntry {
    pub(super) host: Weak<dyn RuntimePreferenceService>,
    pub(super) identity: SettingsReceiverIdentity,
    pub(super) validator: Rc<SettingsValidator>,
}
#[derive(Default)]
pub(super) struct CapturedValidators {
    explicit: Option<Rc<SettingsValidator>>,
    inherited: Vec<(SettingsReceiverIdentity, Rc<SettingsValidator>)>,
}
impl CapturedValidators {
    pub(super) fn check_recipe(
        &self,
        recipe: Option<&SettingsValidationRecipe>,
    ) -> Result<(), PreferenceServiceError> {
        let specificity = |identity: &SettingsReceiverIdentity| match identity {
            SettingsReceiverIdentity::Root => 0,
            SettingsReceiverIdentity::Group { path, .. } => path.len().saturating_mul(2),
            SettingsReceiverIdentity::Setting { parent, .. } => {
                parent.len().saturating_mul(2).saturating_add(1)
            }
        };
        for (identity, selected) in &self.inherited {
            let changed = match recipe {
                // An explicitly supplied definition for a new setting overrides
                // every group selection captured from its creating receiver.
                Some(SettingsValidationRecipe { owner: None, .. }) => false,
                Some(SettingsValidationRecipe {
                    owner: Some(owner),
                    function,
                }) => {
                    specificity(identity) >= specificity(owner)
                        && (identity != owner || selected.name() != function.as_str())
                }
                None => true,
            };
            if changed {
                return Err(invalid(
                    "settings validation recipe changed from its selected callable",
                ));
            }
        }
        Ok(())
    }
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
/// Check the actual compiled callable contract without invoking a candidate.
/// Source-function declaration facts require their exact definition owner;
/// compiled catalog metadata must never be applied to a same-named source.
fn check_compiled_validator(name: &str) -> BuiltinResult<()> {
    use runmat_builtins::BuiltinParamArity;
    let descriptor = runmat_builtins::builtin_descriptor_by_name(name)
        .ok_or_else(|| error("settings: compiled validator has no callable descriptor"))?;
    if !runmat_builtins::builtin_declares_zero_outputs(name) {
        return Err(error(
            "settings: ValidationFcn must have no declared outputs",
        ));
    }
    let accepts_one = descriptor.signatures.iter().any(|signature| {
        !signature.inputs.is_empty()
            && signature
                .inputs
                .iter()
                .filter(|input| input.arity == BuiltinParamArity::Required)
                .count()
                <= 1
    });
    if !accepts_one {
        return Err(error(
            "settings: ValidationFcn must accept one proposed value",
        ));
    }
    Ok(())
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
        if !super::super::preferences::settings::valid_validation_function_name(name) {
            return Err(error("settings: ValidationFcn has no canonical path name"));
        }
        let name = name.to_owned();
        if matches!(
            &target,
            Value::FunctionHandle(_) | Value::ExternalFunctionHandle(_)
        ) {
            check_compiled_validator(&name)?;
        }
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
    pub(super) fn capture_validators(
        &self,
        runtime: &RuntimeContext,
        explicit: Option<Rc<SettingsValidator>>,
    ) -> CapturedValidators {
        let path = match &self.identity {
            SettingsReceiverIdentity::Root => &[][..],
            SettingsReceiverIdentity::Group { path, .. } => path.as_slice(),
            SettingsReceiverIdentity::Setting { parent, .. } => parent.as_slice(),
        };
        let settings = runtime.state().settings.borrow();
        let mut inherited = Vec::new();
        for entry in &settings.validators {
            let applicable = entry.identity == self.identity
                || matches!(
                    &entry.identity,
                    SettingsReceiverIdentity::Group { path: ancestor, .. } if path.starts_with(ancestor)
                );
            if applicable && same_host(&entry.host, &self.host) {
                inherited.push((entry.identity.clone(), entry.validator.clone()));
            }
        }
        CapturedValidators {
            explicit,
            inherited,
        }
    }

    pub(super) fn effective_validation(
        &self,
        snapshot: &CustomSettingsSnapshot,
    ) -> Result<Option<SettingsValidationRecipe>, PreferenceServiceError> {
        resolve(snapshot, &self.identity)?;
        let SettingsReceiverIdentity::Setting { parent, name, .. } = &self.identity else {
            return Err(invalid("validation requires a setting"));
        };
        effective_validation(
            &snapshot.root,
            snapshot.incarnation,
            parent,
            Some(name),
            None,
        )
        .map_err(|message| invalid(&message))
    }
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
    pub(super) async fn validator_for_recipe(
        &self,
        runtime: &RuntimeContext,
        recipe: &SettingsValidationRecipe,
        captured: &CapturedValidators,
    ) -> Result<Rc<SettingsValidator>, PreferenceServiceError> {
        let function = recipe.function.as_str();
        let selected = match &recipe.owner {
            None => captured.explicit.as_ref(),
            Some(owner) => captured
                .inherited
                .iter()
                .find(|(identity, _)| identity == owner)
                .map(|(_, selected)| selected),
        };
        // An already selected identity never re-enters name resolution, even
        // after path changes or source-loader unavailability.
        if let Some(selected) = selected {
            return if selected.name() == function {
                Ok(selected.clone())
            } else {
                Err(invalid(
                    "settings validation recipe differs from its selected callable",
                ))
            };
        }
        let Some(owner) = &recipe.owner else {
            return Err(invalid(
                "creating a validated setting requires its supplied function handle",
            ));
        };
        let provider = Self {
            identity: owner.clone(),
            session: self.session.clone(),
            host: self.host.clone(),
        };
        if let Some(selected) = provider.selected_validator(runtime) {
            return if selected.name() == function {
                Ok(selected)
            } else {
                Err(invalid(
                    "settings validation recipe differs from its session selection",
                ))
            };
        }
        self.check(runtime)?;
        let validator = SettingsValidator::reacquire(runtime, function)
            .await
            .map_err(PreferenceServiceError::Validation)?;
        // Loading code can suspend and reenter the host. Revalidate the actual
        // receiver/recipe before retaining authority or running a validator.
        let snapshot = self.snapshot(runtime).await?;
        let configured = match resolve(&snapshot, owner)? {
            Node::Setting(setting) => setting.validation_function.as_deref(),
            Node::Group(group) => group.validation_function.as_deref(),
        };
        if configured != Some(function) {
            return Err(invalid(
                "settings validation recipe changed during source selection",
            ));
        }
        self.check(runtime)?;
        let installed = {
            let mut settings = runtime.state().settings.borrow_mut();
            if settings
                .validators
                .iter()
                .any(|entry| same_host(&entry.host, &self.host) && entry.identity == *owner)
            {
                false
            } else {
                settings.validators.push(ValidationEntry {
                    host: Rc::downgrade(&self.host),
                    identity: owner.clone(),
                    validator: validator.clone(),
                });
                true
            }
        };
        if !installed {
            return Err(invalid("settings validator was selected concurrently; retry explicitly with the frozen session selection"));
        }
        Ok(validator)
    }
    pub(super) async fn prepare_validated_mutation(
        &self,
        runtime: &RuntimeContext,
        mutation: &CustomSettingsMutation,
        captured: &CapturedValidators,
    ) -> Result<Option<super::super::PreparedSettingsMutation>, PreferenceServiceError> {
        self.identity
            .matches_operation(mutation)
            .map_err(|message| invalid(&message))?;
        if !matches!(
            mutation,
            CustomSettingsMutation::AddSetting { .. }
                | CustomSettingsMutation::SetPersonalValue { .. }
        ) {
            return Ok(None);
        }
        let snapshot = self.snapshot(runtime).await?;
        match mutation {
            CustomSettingsMutation::AddSetting {
                name,
                read_only,
                personal_value,
                ..
            } => {
                let Node::Group(group) = resolve(&snapshot, &self.identity)? else {
                    return Err(invalid("adding a setting requires a group"));
                };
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
            CustomSettingsMutation::SetPersonalValue { .. } => {
                let Node::Setting(setting) = resolve(&snapshot, &self.identity)? else {
                    return Err(invalid("validation requires a setting"));
                };
                if setting.read_only {
                    return Err(invalid("setting is read-only"));
                }
            }
            _ => unreachable!("only value candidates reach validation"),
        }
        let recipe = mutation_validation(&snapshot.root, snapshot.incarnation, mutation)
            .map_err(|message| invalid(&message))?;
        captured.check_recipe(recipe.as_ref())?;
        match recipe {
            None => Ok(None),
            Some(recipe) => self
                .encode_and_validate(runtime, mutation, &recipe, captured)
                .await
                .map(Some),
        }
    }
    async fn encode_and_validate(
        &self,
        runtime: &RuntimeContext,
        mutation: &CustomSettingsMutation,
        recipe: &SettingsValidationRecipe,
        captured: &CapturedValidators,
    ) -> Result<super::super::PreparedSettingsMutation, PreferenceServiceError> {
        let mut budget = runtime.cpu_cooperation();
        let mutation =
            super::super::preferences::settings::encode(mutation, &mut budget, runtime).await?;
        let payload = match &mutation {
            CustomSettingsMutation::AddSetting { personal_value, .. } => personal_value.as_ref(),
            CustomSettingsMutation::SetPersonalValue { value, .. } => Some(value),
            _ => None,
        };
        let proof = if let Some(payload) = payload {
            let validator = self.validator_for_recipe(runtime, recipe, captured).await?;
            let current = self.snapshot(runtime).await?;
            if mutation_validation(&current.root, current.incarnation, &mutation)
                .map_err(|message| invalid(&message))?
                .as_ref()
                != Some(recipe)
            {
                return Err(invalid(
                    "settings validation recipe changed during source selection",
                ));
            }
            validator.validate_payload(self, runtime, payload).await?;
            Some(
                super::super::preferences::settings::SettingsValidationProof {
                    function: recipe.function.clone(),
                    owner: recipe.owner.clone(),
                    value: payload.clone(),
                },
            )
        } else {
            None
        };
        // Never retry a callback after reentrant removal, reset or cancellation.
        let snapshot = self.snapshot(runtime).await?;
        if mutation_validation(&snapshot.root, snapshot.incarnation, &mutation)
            .map_err(|message| invalid(&message))?
            .as_ref()
            != Some(recipe)
        {
            return Err(invalid(
                "settings validation recipe changed during validation",
            ));
        }
        Ok(super::super::PreparedSettingsMutation { mutation, proof })
    }
}
