//! Reacquire an inert named recipe through the canonical observed-name owner.
//! Observation selects a route; the original source loader issues executable
//! authority. A saved spelling or a numeric resolver result cannot do so.
use super::*;
use crate::user_functions::{
    RuntimeNameCandidate, RuntimeNameFilter, RuntimeNameQuery, RuntimeNameResolutionError,
    RuntimeNameRoute,
};

fn observation_error(source: RuntimeNameResolutionError) -> RuntimeError {
    match source {
        RuntimeNameResolutionError::Workspace(source)
        | RuntimeNameResolutionError::Control(source) => *source,
        RuntimeNameResolutionError::Search(source) => source.into_runtime_error("settings"),
        source => error(&format!(
            "settings: validator source observation failed: {source}"
        )),
    }
}
impl SettingsValidator {
    pub(super) async fn reacquire(
        runtime: &RuntimeContext,
        function: &str,
    ) -> BuiltinResult<Rc<Self>> {
        if !super::super::super::preferences::settings::valid_validation_function_name(function) {
            return Err(error(
                "settings: stored validator recipe has no canonical name",
            ));
        }
        runtime
            .scope(Self::reacquire_observed(runtime, function))
            .await
    }

    async fn reacquire_observed(
        runtime: &RuntimeContext,
        function: &str,
    ) -> BuiltinResult<Rc<Self>> {
        let observed = crate::user_functions::observe_runtime_name(
            function,
            RuntimeNameQuery {
                route: RuntimeNameRoute::NamedFeval,
                filter: RuntimeNameFilter::Any,
                all: false,
            },
        )
        .await
        .map_err(observation_error)?;
        let validator = match observed.selected() {
            Some(RuntimeNameCandidate::Builtin(builtin)) => {
                if builtin.0 != function {
                    return Err(error("settings: observed builtin differs from its validator recipe"));
                }
                check_compiled_validator(&builtin.0)?;
                Rc::new(Self {
                    name: function.to_owned(),
                    callable: RepeatableCallable::from_compiled_builtin(runtime, builtin.clone())?,
                })
            }
            Some(RuntimeNameCandidate::Semantic {
                function: selected,
                source: Some(source),
                definition_owner,
            }) => {
                if source.function != *selected {
                    return Err(error("settings: observed validator source differs from its selected function"));
                }
                let Value::BoundFunctionHandle(target) =
                    crate::user_functions::bound_function_handle_from_source_info(source.clone())
                else {
                    unreachable!("the source-facts issuer returns a bound handle");
                };
                if target.function != *selected
                    || definition_owner.as_ref().is_some_and(|owner| {
                        target.authority.local_definition().is_none_or(|lease| !lease.matches(owner))
                    })
                {
                    return Err(error("settings: observed validator lacks its original selected definition"));
                }
                // The observer proved this alias-to-definition mapping.
                // Preserve actual role/file/binding facts; the recipe is
                // the named-handle spelling, never executable authority.
                let mut data = target.into_data();
                data.name = function.to_owned().into();
                Self::prepare(
                    runtime,
                    Value::BoundFunctionHandle(runmat_value::BoundFunctionHandle::from_data(data)),
                )?
            }
            Some(RuntimeNameCandidate::Source(source)) => {
                let target = crate::user_functions::select_observed_source_handle_in_context(
                    runtime.clone(),
                    function.to_owned(),
                    source.clone(),
                )
                .await?
                .ok_or_else(|| error("settings: selected validator source has no available source-handle loader"))?;
                let validator = Self::prepare(runtime, target.value().clone())?;
                if validator.name() != function {
                    return Err(error("settings: source loader returned a different validator recipe"));
                }
                validator
            }
            Some(RuntimeNameCandidate::Semantic { .. }) => return Err(error(
                "settings: selected validator has no authoritative source facts",
            )),
            Some(_) => return Err(error(
                "settings: selected validator route is not an eligible named primary source or builtin",
            )),
            None => return Err(error(
                "settings: stored named validator is unavailable in this source environment",
            )),
        };
        if runtime.search_path().map(|path| path.generation()) != observed.captured_path_revision
            || crate::class_registry::class_registry_generation()
                != observed.captured_class_revision
        {
            return Err(error("settings: source selection changed while reacquiring its validator; no callback was invoked"));
        }
        Ok(validator)
    }
}
