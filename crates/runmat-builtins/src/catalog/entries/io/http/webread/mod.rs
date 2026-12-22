use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

mod contract;
mod message;
pub use message::*;
mod documentation;
mod examples;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::*;

pub const WEBREAD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "webread" },
    category: "io/http",
    documentation: documentation::DOCUMENTATION,
    descriptor: &WEBREAD_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::DeterministicReadOnly,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::Network,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::Network],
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &WEBREAD_EXTENSIONS,
    integer_capabilities: &WEBREAD_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &WEBREAD_CATALOG_ENTRY,
    &URLREAD_CATALOG_ENTRY,
    &HTTP_REQUEST_CATALOG_ENTRY,
    &HTTP_FIELD_CATALOG_ENTRY,
    &HTTP_BODY_CATALOG_ENTRY,
    &HTTP_URI_CATALOG_ENTRY,
    &HTTP_SEND_CATALOG_ENTRY,
];

pub(super) fn download_inference(
    req: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    use runmat_types::{ShapeFact, StorageFact, ValueFact, ValueKindFact};
    let min = if entry.identity.name == "urlread" {
        1
    } else {
        2
    };
    let mut errors = vec![];
    if req.arguments.len() < min || (req.arguments.len() - min) % 2 != 0 {
        errors.push(argument_error(
            "RM-CATALOG-URL-ARITY",
            "missing input or unpaired download option",
            req.arguments.len(),
        ));
    }
    let text = ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![Some(1), None]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(
        entry,
        req,
        vec![text, ValueFact::scalar(ValueKindFact::Logical)],
        errors,
    )
}

pub(super) const URL_ARG: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "URL",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "HTTP or HTTPS URL.",
};
pub(super) const OPTIONS_ARG: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    arity: BuiltinParamArity::Variadic,
    description: "Form data and request options.",
    ..URL_ARG
};

pub const URLREAD_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{name:"urlread"},
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{
 label:"[text,status] = urlread(URL,...)",
 inputs:&[URL_ARG, OPTIONS_ARG],
 outputs:&[
 BuiltinParamDescriptor{name:"result",description:"Read HTTP response text into a character vector.",..URL_ARG},
 BuiltinParamDescriptor{name:"status",description:"True for a successful download.",arity:BuiltinParamArity::Optional,..URL_ARG}],
 }],
 errors:&[],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,
 completion_policy:BuiltinCompletionPolicy::Public,
 },
 contract:BuiltinContractDeclaration{
 purity:BuiltinPurity::Impure,
 inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(download_inference)),
 ..WEBREAD_CATALOG_ENTRY.contract
 },
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("urlread"),
 slug:Some("urlread"),
 summary:"Read HTTP response text into a character vector.",
 description:"Use Get or Post with a cell array of form parameters. Request the second output to check download status. HTTP and HTTPS are supported.",
 keywords:&["urlread","HTTP"],
 related:&["webread"],
 examples:&[BuiltinExample{
 id:"urlread-download",
 program:"[text,status]=urlread('__RUNMAT_HTTP_BASE_URL__/message');",
 display_output:None,
 compatibility:BuiltinExampleCompatibility::Matlab,
 verification:BuiltinExampleVerification::Assertions{source:"assert(status && strcmp(text,'RunMat HTTP fixture'));"},
 ..examples::EXAMPLES[0]
 }],
 ..BuiltinDocumentation::EMPTY
 },
 extensions:&[],
 integer_capabilities:&[],
 ..WEBREAD_CATALOG_ENTRY
};
