use crate::*;
use runmat_types::{CallInference, CallRequest};
pub(super) const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const INDEX: &[BuiltinIntegerCapabilityDescriptor] = &[BuiltinIntegerCapabilityDescriptor {
    form: "T2 = f(T, integerSelector, ___)",
    inputs: &[BuiltinIntegerInputCapability {
        name: "variable positions",
        classes: &ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "Variable positions are exact one-based indices.",
    }],
    computation_domain: BuiltinIntegerComputationDomain::Structural,
    output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
    overflow: BuiltinIntegerOverflowRule::Error,
    backend: BuiltinIntegerBackendRule::HostOnly,
    overload: BuiltinIntegerOverloadKind::StructuralParameter,
    notes: "Integer variables keep their class and values.",
}];

pub(super) struct Transformation {
    pub provenance: BuiltinCatalogProvenance,
    pub sections: &'static [BuiltinDocumentationSection],
    pub implementation: &'static [BuiltinDocumentationLink],
    pub infer: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
}
pub(super) const fn with_callback(mut entry: BuiltinCatalogEntry) -> BuiltinCatalogEntry {
    use runmat_types::EffectKind;
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.effects = &[
        EffectKind::HostCallback,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
        EffectKind::Unknown,
    ];
    entry
}
impl Transformation {
    pub(super) const fn entry(
        &self,
        name: &'static str,
        descriptor: &'static BuiltinDescriptor,
        summary: &'static str,
        examples: &'static [BuiltinExample],
    ) -> BuiltinCatalogEntry {
        BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: self.provenance,
            identity: BuiltinCatalogIdentity { name },
            category: "table",
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some(name),
                slug: Some(name),
                summary,
                description: summary,
                keywords: &["table", "timetable", "variables"],
                related: &["table"],
                sections: self.sections,
                examples,
                example_exemption: None,
                faqs: &[],
                links: &[],
                media: &[],
                evidence: BuiltinDocumentationEvidence {
                    implementation: self.implementation,
                    verification: &[BuiltinEvidenceReference {
                        kind: BuiltinEvidenceKind::UnitTest,
                        label: "Table transformations",
                        location: "crates/runmat-runtime/src/builtins/table/tests.rs",
                    }],
                    notes: &["The examples check values and variable order."],
                },
                introduced: None,
                status: Some(BuiltinDocumentationStatus::Partial),
            },
            descriptor,

            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Incomplete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    self.infer,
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
            extensions: &[],
            integer_capabilities: INDEX,
            integer_audit: None,
            suppress_auto_output: false,
        }
    }
}
