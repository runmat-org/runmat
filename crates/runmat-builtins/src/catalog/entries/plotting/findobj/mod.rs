use crate::*;

mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::*;

pub const FINDOBJ_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "findobj" },
    category: "plotting",
    documentation: documentation::DOCUMENTATION,
    descriptor: &FINDOBJ_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            runmat_types::EffectKind::UserInterface,
            runmat_types::EffectKind::HostCallback,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        capabilities: &[runmat_types::CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Forbidden,
        residency: BuiltinResidencyPolicy::Host,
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
    extensions: &FINDOBJ_EXTENSIONS,
    integer_capabilities: &FINDOBJ_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

pub const FINDALL_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"findall"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&FINDALL_DESCRIPTOR,
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("findall"),
        keywords: &["graphics","handles","hidden"],examples: &[crate::BuiltinExample::checked("Find axes in a figure","f = figure; ax = axes; a = findall(f,'Type','axes');","assert(numel(a)==1);",crate::BuiltinExampleHarness::BrowserGraphics)],

        summary:"Search graphics objects including lines with hidden handles.",
        description:"Use the same roots, depth controls and property filters as findobj. The search includes line handles whose HandleVisibility is off or callback. App control searches use the same discovery rules as findobj.",
        status:Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    ..FINDOBJ_CATALOG_ENTRY
};
pub const ALLCHILD_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "children = allchild(h)",
        inputs: &[BuiltinParamDescriptor {
            name: "h",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "A numeric graphics handle or vector of handles.",
        }],
        outputs: &[BuiltinParamDescriptor {
            name: "children",
            ty: BuiltinParamType::Any,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Child handles, grouped by parent for multiple inputs.",
        }],
    }],
    ..FINDOBJ_DESCRIPTOR
};
fn infer_children(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use runmat_types::*;
    crate::catalog::inference::finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::RuntimeValue),
    )
}
pub const ALLCHILD_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"allchild"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&ALLCHILD_DESCRIPTOR,
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_children)),async_behavior:BuiltinAsyncBehavior::NeverSuspends,effects:&[runmat_types::EffectKind::UserInterface,runmat_types::EffectKind::HostCallback,runmat_types::EffectKind::MayThrow],..FINDOBJ_CATALOG_ENTRY.contract},
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("allchild"),
        keywords: &["graphics","children","handles"],examples: &[crate::BuiltinExample::checked("List figure children","f = figure; ax = axes; c = allchild(f);","assert(~isempty(c));",crate::BuiltinExampleHarness::BrowserGraphics)],

        summary:"List immediate graphics children including hidden handles.",
        description:"Pass a numeric graphics handle for a column of children or a handle vector for a cell array of child lists.",
        status:Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    ..FINDOBJ_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &ALLCHILD_CATALOG_ENTRY,
    &FINDOBJ_CATALOG_ENTRY,
    &FINDALL_CATALOG_ENTRY,
];
