//! Catalog entries for `lime` and its `fit` method (runtime owner:
//! stats/ml/lime.rs). `plot(results)` is documented on this page and
//! dispatched by the `plot` builtin.

mod fit;
mod lime_entry;

pub use fit::FIT_CATALOG_ENTRY;
pub use lime_entry::LIME_CATALOG_ENTRY;

use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] =
    &[&LIME_CATALOG_ENTRY, &FIT_CATALOG_ENTRY];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
        Vec::new(),
    )
}

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "lime runtime owner",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/stats/ml/lime.rs",
    ),
};

const REFERENCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "MathWorks R2026a lime reference",
    target: BuiltinDocumentationLinkTarget::External(
        "https://www.mathworks.com/help/stats/lime.html",
    ),
};

const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "results",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A lime object.",
}];

const VERIFICATION: [BuiltinEvidenceReference; 2] = [
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "lime constructors, fit, options and plot through the compiled VM",
        location: "crates/runmat-vm/tests/stats_ml.rs::compiled_lime_explanations",
    },
    BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "lime catalog examples and plot in the browser",
        location: "crates/runmat-wasm/tests/numerics_family_browser.rs",
    },
];

const CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    maturity: BuiltinContractMaturity::Complete,
    inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
    compatibility: BuiltinCompatibility::Matlab,
    async_behavior: BuiltinAsyncBehavior::MaySuspend,
    purity: BuiltinPurity::Impure,
    semantic_kind: BuiltinSemanticKind::General,
    workspace_effect: None,
    environment_effect: None,
    effects: &[
        runmat_types::EffectKind::MaySuspend,
        runmat_types::EffectKind::MayThrow,
    ],
    capabilities: &[],
};

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::GatherToHost,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::InspectHandles,
};

const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: runmat_types::ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};
