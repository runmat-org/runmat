use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

mod contract;
mod documentation;
mod examples;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::*;

pub const WEBSAVE_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "websave" },
    category: "io/http",
    documentation: documentation::DOCUMENTATION,
    descriptor: &WEBSAVE_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::Filesystem,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::FilesystemWrite,
            EffectKind::Network,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[
            CapabilityRequirement::Filesystem,
            CapabilityRequirement::Network,
        ],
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
    extensions: &WEBSAVE_EXTENSIONS,
    integer_capabilities: &WEBSAVE_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&WEBSAVE_CATALOG_ENTRY, &URLWRITE_CATALOG_ENTRY];

use super::webread::{download_inference, OPTIONS_ARG, URL_ARG};

pub const URLWRITE_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{name:"urlwrite"},
 provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{
 label:"[file,status] = urlwrite(URL,filename,...)",
 inputs:&[URL_ARG,BuiltinParamDescriptor{name:"filename",description:"Destination filename.",..URL_ARG}, OPTIONS_ARG],
 outputs:&[
 BuiltinParamDescriptor{name:"result",description:"Download HTTP response bytes to a file and return its path.",..URL_ARG},
 BuiltinParamDescriptor{name:"status",description:"True for a successful download.",arity:BuiltinParamArity::Optional,..URL_ARG}],
 }],
 errors:&[],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,
 completion_policy:BuiltinCompletionPolicy::Public,
 },
 contract:BuiltinContractDeclaration{
 purity:BuiltinPurity::Impure,
 inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(download_inference)),
 ..WEBSAVE_CATALOG_ENTRY.contract
 },
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("urlwrite"),
 slug:Some("urlwrite"),
 summary:"Download HTTP response bytes to a file and return its path.",
 description:"Use Get or Post with a cell array of form parameters. Request the second output to check download status. HTTP and HTTPS are supported.",
 keywords:&["urlwrite","HTTP"],
 related:&["websave"],
 examples:&[BuiltinExample{
 id:"urlwrite-download",
 program:"[file,status]=urlwrite('__RUNMAT_HTTP_BASE_URL__/report','report.txt');",
 display_output:None,
 compatibility:BuiltinExampleCompatibility::Matlab,
 verification:BuiltinExampleVerification::Assertions{source:"assert(status && strcmp(fileread(file),'RunMat report'));"},
 ..examples::EXAMPLES[0]
 }],
 ..BuiltinDocumentation::EMPTY
 },
 extensions:&[],
 integer_capabilities:&[],
 ..WEBSAVE_CATALOG_ENTRY
};
