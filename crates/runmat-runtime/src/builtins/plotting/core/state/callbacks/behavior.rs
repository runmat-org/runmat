//! Retain the original invocation selection without activating a GUI role.

use super::*;

pub(crate) fn retain_behavior(
    value: Value,
    builtin: &'static str,
) -> BuiltinResult<PlotCallableToken> {
    retain_behavior_in_context(crate::context::legacy::active().as_ref(), value, builtin)
}

pub(crate) fn retain_behavior_in_context(
    runtime: Option<&crate::context::RuntimeContext>,
    value: Value,
    builtin: &'static str,
) -> BuiltinResult<PlotCallableToken> {
    let empty = match &value {
        Value::String(runmat_value::StringElement::Text(text)) => text.trim().is_empty(),
        Value::CharArray(chars) => chars.data().is_empty(),
        Value::Tensor(tensor) => tensor.is_empty(),
        Value::Cell(cell) => cell.data().is_empty(),
        _ => false,
    };
    let authority = if empty {
        None
    } else {
        runtime
            .map(|runtime| runtime.capture_background_callback(false))
            .transpose()?
    };
    retain_root_in_context(runtime, value, authority, builtin)
        .map(|value| PlotCallableToken { value })
}

impl PlotCallableToken {
    pub(crate) fn shares_lease(&self, other: &Self) -> bool {
        self.value.0 .0.ptr_eq(&other.value.0 .0)
    }

    pub(crate) fn source_text(&self, runtime: &crate::context::RuntimeContext) -> Option<String> {
        self.belongs_to(runtime)
            .then(|| runtime.plot_behavior_source(self.value.0.slot))
            .flatten()
    }
    pub(crate) fn belongs_to(&self, runtime: &crate::context::RuntimeContext) -> bool {
        self.value.belongs_to(runtime)
    }

    pub(crate) fn prepare_behavior(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> BuiltinResult<Option<crate::context::RuntimeContext>> {
        if !self.belongs_to(runtime) {
            return Err(plotting_error(
                "graphics",
                "callback belongs to another or ended session",
            ));
        }
        runtime.prepare_plot_behavior(self.value.0.slot)
    }

    #[cfg(any(test, feature = "menu-qualification"))]
    pub(in super::super) fn retain_prepared_source(
        &self,
        runtime: &crate::context::RuntimeContext,
        source: crate::context::SessionSourceEvaluation,
    ) -> BuiltinResult<()> {
        if !self.belongs_to(runtime) {
            return Err(plotting_error(
                "graphics",
                "callback belongs to another or ended session",
            ));
        }
        runtime.retain_prepared_plot_behavior_source(self.value.0.slot, source)
    }

    #[cfg(any(test, feature = "menu-qualification"))]
    pub(in super::super) fn prepared_source(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> BuiltinResult<Option<crate::context::SessionSourceEvaluation>> {
        if !self.belongs_to(runtime) {
            return Err(plotting_error(
                "graphics",
                "callback belongs to another or ended session",
            ));
        }
        runtime.prepared_plot_behavior_source(self.value.0.slot)
    }

    pub(crate) fn resolve_in_context(
        &self,
        runtime: &crate::context::RuntimeContext,
    ) -> BuiltinResult<Value> {
        if !self.belongs_to(runtime) {
            return Err(plotting_error(
                "graphics",
                "callback belongs to another or ended session",
            ));
        }
        self.value
            .resolve_in_context(Some(runtime))
            .ok_or_else(|| plotting_error("graphics", "callback root has retired"))
    }
}
