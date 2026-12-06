//! Shared descriptors and contract for the app control constructors.

use crate::*;
use runmat_types::{CallInference, CallRequest, ObjectFact, ValueFact, ValueKindFact};

pub(super) const PARENT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "parent",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A live figure or container handle.",
};
pub(super) const PARENT_OPTIONAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..PARENT
};
pub(super) const STYLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "style",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The component style.",
};
pub(super) const SIZE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "sz",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "The grid size as [rows columns].",
};
pub(super) const PROPERTIES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "properties",
    ty: BuiltinParamType::PropertyName,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Property names and values.",
};

/// Every constructor in this family shares one contract: it reads and
/// changes the selected graphics host and may run callbacks.
pub(super) const CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    maturity: BuiltinContractMaturity::Incomplete,
    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
    compatibility: BuiltinCompatibility::Matlab,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    semantic_kind: BuiltinSemanticKind::General,
    workspace_effect: None,
    environment_effect: None,
    effects: &[
        runmat_types::EffectKind::EnvironmentRead,
        runmat_types::EffectKind::UserInterface,
        runmat_types::EffectKind::HostCallback,
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
    capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
};

pub(super) const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};

pub(super) const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

pub(super) const HOST_SECTION: BuiltinDocumentationSection = BuiltinDocumentationSection {
    heading: "Where controls appear",
    paragraphs: &[
        "Controls belong to their figure. RunMat draws them in the same native window or browser canvas as the figure, and clicks, typing and menu choices run the callbacks you set. A session without a graphics host, such as a headless batch run, cannot create app controls and reports `RunMat:graphics:AppHostUnavailable`.",
        "Get and set properties with dot notation or with `get` and `set`. Use `findobj` with `Tag` to find a control later, and `delete` or `close` to remove it.",
    ],
};

pub(super) const EXAMPLE_EXEMPTION: &str = "App controls need a live native window or browser app surface, which the documentation example harness does not provide. The control fixtures in runmat-runtime and the headless Chromium tests in runmat-wasm run these calls.";

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    use crate::catalog::inference::finish_fixed;
    finish_fixed(
        entry,
        request,
        ValueFact::scalar(ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: constructed_class(request, entry.identity.name)
                .map(|class| class.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
        })),
        Vec::new(),
    )
}

/// The MATLAB class a constructor in this family returns. `uibutton` and
/// `uieditfield` select a class by their literal style argument (`'state'`,
/// `'numeric'`), which comes first or follows the parent.
fn constructed_class(
    request: &CallRequest,
    name: &str,
) -> Option<runmat_types::StaticClassIdentity> {
    use runmat_types::standard;
    let style_is = |wanted: &str| {
        (0..2).any(|index| {
            request
                .literals
                .literal_string_at(index)
                .is_some_and(|style| style.eq_ignore_ascii_case(wanted))
        })
    };
    match name {
        "uimenu" => Some(standard::UI_MENU),
        "uicontextmenu" => Some(standard::UI_CONTEXT_MENU),
        "uistyle" => Some(standard::UI_STYLE),
        "uibutton" if style_is("state") => Some(standard::UI_STATE_BUTTON),
        "uieditfield" if style_is("numeric") => Some(standard::UI_NUMERIC_EDIT_FIELD),
        _ => standard::app_control_graphics_class(name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{LiteralContext, LiteralValue, OutputSelection, RequestedOutputCount};

    fn class_of(name: &str, literals: Vec<LiteralValue>) -> String {
        let entry = crate::public_builtin_catalog_entry_by_name(name).expect("entry");
        let request = CallRequest {
            arguments: literals
                .iter()
                .map(|_| ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue))
                .collect(),
            literals: LiteralContext::new(literals),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(1)),
        };
        match &infer(&request, entry).outputs[0].kind {
            ValueKindFact::Object(object) => object
                .runtime_class
                .as_ref()
                .expect("class")
                .display_name()
                .to_string(),
            other => panic!("{name} returned {other:?}"),
        }
    }

    #[test]
    fn each_constructor_returns_its_matlab_class() {
        for (name, class) in [
            ("uigridlayout", "matlab.ui.container.GridLayout"),
            ("uipanel", "matlab.ui.container.Panel"),
            ("uitabgroup", "matlab.ui.container.TabGroup"),
            ("uitab", "matlab.ui.container.Tab"),
            ("uibuttongroup", "matlab.ui.container.ButtonGroup"),
            ("uilabel", "matlab.ui.control.Label"),
            ("uibutton", "matlab.ui.control.Button"),
            ("uicheckbox", "matlab.ui.control.CheckBox"),
            ("uieditfield", "matlab.ui.control.EditField"),
            ("uicontrol", "matlab.ui.control.UIControl"),
            ("uimenu", "matlab.ui.container.Menu"),
            ("uicontextmenu", "matlab.ui.container.ContextMenu"),
            ("uistyle", "matlab.ui.style.Style"),
        ] {
            assert_eq!(class_of(name, Vec::new()), class, "{name}");
        }
        assert_eq!(
            class_of("uibutton", vec![LiteralValue::String("state".into())]),
            "matlab.ui.control.StateButton"
        );
    }
}
