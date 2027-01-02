//! Shared FEA constructor catalog fields; identity facts stay in each entry.

use crate::*;
use runmat_types::{
    CallInference, CallRequest, CapabilityRequirement, EffectKind, ExecutionStackRequirement,
};

pub struct ConstructorEntryDefinition {
    pub provenance: BuiltinCatalogProvenance,
    pub name: &'static str,
    pub documentation: BuiltinDocumentation,
    pub descriptor: &'static BuiltinDescriptor,
    pub inference: fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
    pub integer_capabilities: &'static [BuiltinIntegerCapabilityDescriptor],
    pub integer_audit: Option<&'static BuiltinIntegerAuditDescriptor>,
    pub filesystem_read: bool,
    /// Identity-specific distributed admission; never infer from FEA category.
    pub distributed: BuiltinDistributedPolicy,
}

/// Only layout shared by the family; prose and example values are supplied by
/// the owning identity module, not inferred from runtime macro metadata.
pub struct ConstructorDocumentationDefinition {
    pub title: &'static str,
    pub summary: &'static str,
    pub description: &'static str,
    pub keywords: &'static [&'static str],
    pub related: &'static [&'static str],
    pub sections: &'static [BuiltinDocumentationSection],
    pub examples: &'static [BuiltinExample],
    pub faqs: &'static [BuiltinDocumentationFaq],
    pub links: &'static [BuiltinDocumentationLink],
    pub implementation: &'static [BuiltinDocumentationLink],
    pub verification: &'static [BuiltinEvidenceReference],
    pub notes: &'static [&'static str],
}

pub const fn documentation(definition: ConstructorDocumentationDefinition) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(definition.title),
        slug: Some(definition.title),
        summary: definition.summary,
        description: definition.description,
        keywords: definition.keywords,
        related: definition.related,
        sections: definition.sections,
        examples: definition.examples,
        example_exemption: None,
        faqs: definition.faqs,
        links: definition.links,
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: definition.implementation,
            verification: definition.verification,
            notes: definition.notes,
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Stable),
    }
}

/// Bind execution to the positional rules used by the checker.
pub(crate) const fn policy_entry(
    definition: ConstructorEntryDefinition,
    call: &'static super::policy_types::inference::PolicyCall,
) -> BuiltinCatalogEntry {
    let rule = IdentityInferenceRule::with_policy(definition.inference, call);
    let mut entry = entry(definition);
    entry.contract.inference_rule = BuiltinInferenceRule::Identity(rule);
    use super::policy_types::inference::PolicyArg;
    if matches!(
        call.arguments,
        [] | [PolicyArg::RealVector { .. }]
            | [
                PolicyArg::Identifier,
                PolicyArg::SignalKnots(_),
                PolicyArg::Typed(_),
                PolicyArg::Typed(_)
            ]
            | [
                PolicyArg::Identifier,
                PolicyArg::RealScalar | PolicyArg::RealVector3
            ]
    ) {
        entry.contract.maturity = BuiltinContractMaturity::Complete;
    }
    entry
}

/// A zero-input study choice has a fixed class for both inference and execution.
pub(crate) const fn study_choice_entry(
    definition: ConstructorEntryDefinition,
    signature: &super::study_types::inference::StudyConstructorSignature,
) -> BuiltinCatalogEntry {
    use super::study_types::inference::StudyResult;
    assert!(signature.arguments.is_empty());
    let StudyResult::Class(class) = signature.result else {
        panic!("study choice needs a fixed result class");
    };
    fixed_choice_entry(definition, class)
}

pub(crate) const fn model_choice_entry(
    definition: ConstructorEntryDefinition,
    signature: &super::model_types::inference::ModelObjectCall,
) -> BuiltinCatalogEntry {
    assert!(signature.arguments.is_empty());
    fixed_choice_entry(definition, signature.result)
}

const fn fixed_choice_entry(
    definition: ConstructorEntryDefinition,
    class: runmat_types::StaticClassIdentity,
) -> BuiltinCatalogEntry {
    let rule = IdentityInferenceRule::with_fixed_choice(definition.inference, class);
    let mut entry = entry(definition);
    entry.contract.inference_rule = BuiltinInferenceRule::Identity(rule);
    entry.contract.maturity = BuiltinContractMaturity::Complete;
    entry
}

pub const fn entry(definition: ConstructorEntryDefinition) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: definition.provenance,
        identity: BuiltinCatalogIdentity {
            name: definition.name,
        },
        category: "fea",
        documentation: definition.documentation,
        descriptor: definition.descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                definition.inference,
            )),
            compatibility: BuiltinCompatibility::RunMat,
            async_behavior: if definition.filesystem_read {
                BuiltinAsyncBehavior::MaySuspend
            } else {
                BuiltinAsyncBehavior::NeverSuspends
            },
            purity: if definition.filesystem_read {
                BuiltinPurity::DeterministicReadOnly
            } else {
                BuiltinPurity::Pure
            },
            semantic_kind: if definition.filesystem_read {
                BuiltinSemanticKind::Filesystem
            } else {
                BuiltinSemanticKind::General
            },
            workspace_effect: None,
            environment_effect: None,
            effects: if definition.filesystem_read {
                &[
                    EffectKind::EnvironmentRead,
                    EffectKind::FilesystemRead,
                    EffectKind::MaySuspend,
                    EffectKind::MayThrow,
                ]
            } else {
                &[EffectKind::MayThrow]
            },
            capabilities: if definition.filesystem_read {
                &[CapabilityRequirement::Filesystem]
            } else {
                &[]
            },
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Forbidden,
            residency: BuiltinResidencyPolicy::Host,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: definition.distributed,
        },
        link: BuiltinLinkContract {
            reachability: BuiltinReachability::Always,
            policy: BuiltinLinkPolicy::PortableRuntime,
            execution_stack: ExecutionStackRequirement::Any,
            artifact_dependencies: &[],
        },
        bindings: &REQUIRED_DEFAULT_BINDING,
        extensions: &[],
        integer_capabilities: definition.integer_capabilities,
        integer_audit: definition.integer_audit,
        suppress_auto_output: false,
    }
}

/// A constructor that may persist a supplied artifact (for example, a solver
/// mesh passed to `fea.study`) into the configured analysis artifact store.
/// Only the option supplying an artifact needs a selected writable provider.
/// Its capture and atomic publication may suspend.
pub const fn artifact_writing_entry(definition: ConstructorEntryDefinition) -> BuiltinCatalogEntry {
    let mut entry = entry(definition);
    entry.contract.purity = BuiltinPurity::Impure;
    entry.contract.semantic_kind = BuiltinSemanticKind::Filesystem;
    entry.contract.async_behavior = BuiltinAsyncBehavior::MaySuspend;
    entry.contract.effects = &[
        EffectKind::EnvironmentRead,
        EffectKind::FilesystemRead,
        EffectKind::FilesystemWrite,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ];
    entry.contract.capabilities = &[];
    entry
}

/// Procedure step IDs preserve whitespace. References require a nonblank ID.
#[derive(Clone, Copy, PartialEq, Eq, serde::Serialize)]
pub enum IdentifierForm {
    Step(runmat_types::StaticClassIdentity),
    Reference(runmat_types::StaticClassIdentity),
}
/// Names used for signal and object references require at least one non-whitespace character.
pub fn valid_reference_id(id: &str) -> bool {
    !id.trim().is_empty()
}

impl IdentifierForm {
    pub fn class(self) -> &'static str {
        match self {
            Self::Step(c) | Self::Reference(c) => c.display_name(),
        }
    }
    pub fn accepts(self, id: &str) -> bool {
        match self {
            Self::Step(_) => !id.is_empty(),
            Self::Reference(_) => valid_reference_id(id),
        }
    }
    pub(crate) fn possible(self, request: &CallRequest, index: usize) -> bool {
        use runmat_types::{DimensionFact, LiteralValue, ResidencyFact, ShapeFact, ValueKindFact};
        let Some(fact) = request.arguments.get(index) else {
            return true;
        };
        let invalid_shape = match (&fact.kind, &fact.shape) {
            (ValueKindFact::String, shape) => shape.is_definitely_nonscalar(),
            (ValueKindFact::Character, ShapeFact::Shaped { dims }) => {
                dims.iter()
                    .skip(2)
                    .any(|d| matches!(d, DimensionFact::Known(n) if *n != 1))
                    || matches!(dims.get(1), Some(DimensionFact::Known(0)))
            }
            _ => false,
        };
        let invalid_id = matches!(
            request.literals.literal_args.get(index),
            Some(LiteralValue::String(id) | LiteralValue::Character(id) | LiteralValue::Keyword(id))
                if !self.accepts(id)
        );
        !invalid_shape && !matches!(fact.residency, ResidencyFact::Remote { .. }) && !invalid_id
    }

    pub(crate) fn validate(self, request: &CallRequest, result: &mut CallInference) {
        if request.arguments.len() == 1
            && result.diagnostics.is_empty()
            && !self.possible(request, 0)
        {
            result.diagnostics.push(crate::catalog::argument_error(
                "RM-CATALOG-FEA-IDENTIFIER",
                "expected a valid host text identifier",
                0,
            ));
        }
    }
    pub(crate) const fn model(
        call: &super::model_types::inference::ModelObjectCall,
        step: bool,
    ) -> Self {
        assert!(matches!(
            call.arguments,
            [super::model_types::inference::ModelArg::Text]
        ));
        if step {
            Self::Step(call.result)
        } else {
            Self::Reference(call.result)
        }
    }
    pub(crate) const fn target(
        call: &super::study_types::inference::StudyConstructorSignature,
    ) -> Self {
        use super::study_types::inference::{StudyArgument, StudyResult};
        assert!(matches!(call.arguments, [StudyArgument::Text]));
        let StudyResult::Class(class) = call.result else {
            panic!("expected a fixed target class")
        };
        Self::Reference(class)
    }
    pub(crate) const fn attach(self, mut entry: BuiltinCatalogEntry) -> BuiltinCatalogEntry {
        let BuiltinInferenceRule::Identity(rule) = entry.contract.inference_rule else {
            panic!("expected a constructor rule")
        };
        entry.contract.inference_rule = BuiltinInferenceRule::Identity(rule.with_identifier(self));
        entry
    }
}
