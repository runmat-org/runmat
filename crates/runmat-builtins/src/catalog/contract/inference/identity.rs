use crate::fea_contract::catalog_entry::IdentifierForm;
use crate::fea_contract::quantity_entry::QuantityForm;
use runmat_types::{CallInference, CallRequest, ValueFact};
use serde::Serialize;

use crate::fea_contract::policy_choices::inference::SignalForm;
use crate::fea_contract::policy_types::inference::PolicyCall;
use crate::BuiltinCatalogEntry;

pub(crate) type BuiltinInferenceHandler = fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference;
pub(crate) type BuiltinFusionFactHandler = fn(&CallRequest) -> Option<ValueFact>;

#[derive(Clone, Copy, PartialEq, Eq, Serialize)]
enum ConstructorForm {
    FixedChoice(runmat_types::StaticClassIdentity),
    Quantity(QuantityForm),
    Identifier(IdentifierForm),
    Policy(&'static PolicyCall),
    TimeSamples(&'static SignalForm),
    FunctionSignal(&'static SignalForm),
}

/// Connects one catalog entry directly to inference owned by that identity.
///
/// The executable pointer is omitted from serialized catalog data because a
/// process address is not a stable contract. The surrounding entry supplies
/// the stable builtin identity; the serialized capability flag below changes
/// the catalog fingerprint when compiler admission semantics change.
#[derive(Clone, Copy, Serialize)]
pub struct IdentityInferenceRule {
    #[serde(skip)]
    handler: BuiltinInferenceHandler,
    #[serde(skip)]
    fusion_fact: Option<BuiltinFusionFactHandler>,
    structural_dimension_constructor: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    constructor: Option<ConstructorForm>,
}

impl IdentityInferenceRule {
    pub(crate) const fn new(handler: BuiltinInferenceHandler) -> Self {
        Self {
            handler,
            constructor: None,
            fusion_fact: None,
            structural_dimension_constructor: false,
        }
    }

    pub(crate) const fn with_fusion_fact(
        handler: BuiltinInferenceHandler,
        fusion_fact: BuiltinFusionFactHandler,
    ) -> Self {
        Self {
            handler,
            constructor: None,
            fusion_fact: Some(fusion_fact),
            structural_dimension_constructor: false,
        }
    }

    /// The identity's own inference treats structural dimensions (or a
    /// `like` prototype) as result shape. This grants analysis only; it does
    /// not admit the call to executable fusion.
    pub(crate) const fn with_structural_dimensions(handler: BuiltinInferenceHandler) -> Self {
        Self {
            handler,
            constructor: None,
            fusion_fact: None,
            structural_dimension_constructor: true,
        }
    }

    pub(crate) const fn with_identifier(self, form: IdentifierForm) -> Self {
        Self {
            constructor: Some(ConstructorForm::Identifier(form)),
            ..self
        }
    }
    pub fn identifier(self) -> Option<IdentifierForm> {
        use crate::fea_contract::policy_types::inference::PolicyArg;
        match self.constructor {
            Some(ConstructorForm::Identifier(form)) => Some(form),
            Some(ConstructorForm::Policy(call))
                if matches!(call.arguments, [PolicyArg::Identifier]) =>
            {
                Some(IdentifierForm::Reference(call.result))
            }
            _ => None,
        }
    }

    pub(crate) const fn with_quantity(
        handler: BuiltinInferenceHandler,
        form: QuantityForm,
    ) -> Self {
        Self {
            constructor: Some(ConstructorForm::Quantity(form)),
            ..Self::new(handler)
        }
    }

    pub fn quantity(self) -> Option<QuantityForm> {
        match self.constructor {
            Some(ConstructorForm::Quantity(form)) => Some(form),
            _ => None,
        }
    }

    pub(crate) const fn with_policy(
        handler: BuiltinInferenceHandler,
        call: &'static PolicyCall,
    ) -> Self {
        Self {
            constructor: Some(ConstructorForm::Policy(call)),
            ..Self::new(handler)
        }
    }

    pub fn policy_call(self) -> Option<&'static PolicyCall> {
        match self.constructor {
            Some(ConstructorForm::Policy(call)) => Some(call),
            _ => None,
        }
    }

    pub(crate) const fn with_fixed_choice(
        handler: BuiltinInferenceHandler,
        class: runmat_types::StaticClassIdentity,
    ) -> Self {
        Self {
            constructor: Some(ConstructorForm::FixedChoice(class)),
            ..Self::new(handler)
        }
    }

    pub fn nullary_object_class(self) -> Option<&'static str> {
        match self.constructor {
            Some(ConstructorForm::FixedChoice(class)) => Some(class.display_name()),
            Some(ConstructorForm::Policy(call)) if call.arguments.is_empty() => {
                Some(call.result.display_name())
            }
            _ => None,
        }
    }

    pub(crate) const fn with_time_samples(
        handler: BuiltinInferenceHandler,
        form: &'static SignalForm,
    ) -> Self {
        Self {
            constructor: Some(ConstructorForm::TimeSamples(form)),
            ..Self::new(handler)
        }
    }

    pub fn time_samples(self) -> Option<&'static SignalForm> {
        match self.constructor {
            Some(ConstructorForm::TimeSamples(form)) => Some(form),
            _ => None,
        }
    }

    pub(crate) const fn with_function_signal(
        handler: BuiltinInferenceHandler,
        form: &'static SignalForm,
    ) -> Self {
        Self {
            constructor: Some(ConstructorForm::FunctionSignal(form)),
            ..Self::new(handler)
        }
    }

    pub fn function_signal(self) -> Option<&'static SignalForm> {
        match self.constructor {
            Some(ConstructorForm::FunctionSignal(form)) => Some(form),
            _ => None,
        }
    }

    pub fn has_structural_dimensions(self) -> bool {
        self.structural_dimension_constructor
    }

    pub(crate) fn infer(self, request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
        let mut result = (self.handler)(request, entry);
        if let Some(form) = self.identifier() {
            form.validate(request, &mut result);
        }
        result
    }

    pub(crate) fn fusion_fact(self, request: &CallRequest) -> Option<ValueFact> {
        self.fusion_fact.and_then(|handler| handler(request))
    }

    pub(crate) fn has_fusion_fact(self) -> bool {
        self.fusion_fact.is_some()
    }
}

impl std::fmt::Debug for IdentityInferenceRule {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("IdentityInferenceRule")
    }
}

impl PartialEq for IdentityInferenceRule {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::fn_addr_eq(self.handler, other.handler)
            && self.constructor == other.constructor
            && self.structural_dimension_constructor == other.structural_dimension_constructor
            && match (self.fusion_fact, other.fusion_fact) {
                (Some(left), Some(right)) => std::ptr::fn_addr_eq(left, right),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Eq for IdentityInferenceRule {}

#[cfg(test)]
mod tests {
    use super::*;

    fn unused_handler(_: &CallRequest, _: &BuiltinCatalogEntry) -> CallInference {
        unreachable!("serialization must not execute inference")
    }

    #[test]
    fn structural_dimension_capability_changes_stable_contract() {
        let ordinary = serde_json::to_vec(&IdentityInferenceRule::new(unused_handler)).unwrap();
        let structural = serde_json::to_vec(&IdentityInferenceRule::with_structural_dimensions(
            unused_handler,
        ))
        .unwrap();
        assert_ne!(ordinary, structural);
        assert!(String::from_utf8(structural)
            .unwrap()
            .contains("\"structural_dimension_constructor\":true"));
    }
}
