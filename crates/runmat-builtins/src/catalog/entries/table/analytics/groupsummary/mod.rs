use crate::*;
use runmat_types::{CallInference, CallRequest};

mod descriptor;
mod documentation;
mod extensions;
mod inference;
mod integer;
#[cfg(test)]
mod tests;

pub use descriptor::GROUPSUMMARY_DESCRIPTOR;
pub use extensions::{
    GROUPSUMMARY_EXTENSIONS, GROUPSUMMARY_INTEGER_CONTROL_EXTENSION,
    GROUPSUMMARY_RESIDENT_INPUT_EXTENSION,
};
pub use integer::GROUPSUMMARY_INTEGER_CAPABILITIES;

pub(super) const ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity {
        name: "groupsummary",
    },
    category: "table",
    documentation: documentation::DOCUMENTATION,
    descriptor: &GROUPSUMMARY_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Pure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::GatherToHost,
        fusion: BuiltinFusionPolicy::Boundary,
        distributed: BuiltinDistributedPolicy::Unsupported,
    },
    link: BuiltinLinkContract {
        reachability: BuiltinReachability::Always,
        policy: BuiltinLinkPolicy::PortableRuntime,
        execution_stack: runmat_types::ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &GROUPSUMMARY_EXTENSIONS,
    integer_capabilities: &GROUPSUMMARY_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NumericSummaryMethod {
    Mean,
    Sum,
    Min,
    Max,
    Median,
    Count,
    Numel,
}

impl NumericSummaryMethod {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "mean" => Some(Self::Mean),
            "sum" => Some(Self::Sum),
            "min" => Some(Self::Min),
            "max" => Some(Self::Max),
            "median" => Some(Self::Median),
            "count" => Some(Self::Count),
            "numel" => Some(Self::Numel),
            _ => None,
        }
    }

    pub fn output_prefix(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Sum => "sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Median => "median",
            Self::Count => "count",
            Self::Numel => "numel",
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GroupComputation {
    Numeric(NumericSummaryMethod),
    NumUnique,
    NumMissing,
}

impl GroupComputation {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "numunique" => Some(Self::NumUnique),
            "nummissing" => Some(Self::NumMissing),
            _ => NumericSummaryMethod::parse(name).map(Self::Numeric),
        }
    }
    pub fn output_prefix(self) -> &'static str {
        match self {
            Self::Numeric(method) => method.output_prefix(),
            Self::NumUnique => "numunique",
            Self::NumMissing => "nummissing",
        }
    }
}
