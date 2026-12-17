use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

mod contract;
mod documentation;
mod inference;
#[cfg(test)]
mod tests;

pub use contract::*;

pub const TEXTSCAN_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "textscan" },
    category: "io/import",
    documentation: documentation::DOCUMENTATION,
    descriptor: &TEXTSCAN_DESCRIPTOR,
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
            EffectKind::FilesystemRead,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        // A callable without proven argument facts may read from an open file ID.
        capabilities: &[CapabilityRequirement::Filesystem],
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
        execution_stack: ExecutionStackRequirement::Any,
        artifact_dependencies: &[],
    },
    bindings: &REQUIRED_DEFAULT_BINDING,
    extensions: &TEXTSCAN_EXTENSIONS,
    integer_capabilities: &TEXTSCAN_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: false,
};

const COLUMN_INPUTS: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "source",
        ty: BuiltinParamType::StringScalar,
        description: "Input text or file path, depending on the reader.",
        ..TEXTSCAN_DESCRIPTOR.signatures[1].inputs[0]
    },
    BuiltinParamDescriptor {
        ..TEXTSCAN_DESCRIPTOR.signatures[1].inputs[1]
    },
    BuiltinParamDescriptor {
        ..TEXTSCAN_DESCRIPTOR.signatures[1].inputs[2]
    },
];
pub const STRREAD_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "strread" },
    descriptor: &BuiltinDescriptor {
        signatures: &[BuiltinSignatureDescriptor {
            label: "[varargout] = strread(source, formatSpec, args...)",
            inputs: &COLUMN_INPUTS,
            outputs: &[BuiltinParamDescriptor {
                name: "varargout",
                ty: BuiltinParamType::Any,
                arity: BuiltinParamArity::Variadic,
                default: None,
                description: "One output per conversion column.",
            }],
        }],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        ..TEXTSCAN_DESCRIPTOR
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer_columns,
        )),
        semantic_kind: BuiltinSemanticKind::General,
        capabilities: &[],
        effects: &[EffectKind::MayThrow, EffectKind::MaySuspend],
        ..TEXTSCAN_CATALOG_ENTRY.contract
    },
    documentation: BuiltinDocumentation {
        title: Some("strread"),
        slug: Some("strread"),
        summary: "Read formatted columns from text into separate outputs.",
        description: "Read formatted columns from text into separate outputs.",
        sections: &[BuiltinDocumentationSection {
            heading: "Usage",
            paragraphs: &["Supply a format and request one output per conversion column."],
        }],
        keywords: &["strread"],
        related: &["textscan"],
        links: &[],
        faqs: &[],
        examples: &[BuiltinExample {
            id: "example",
            title: "Read formatted columns from text into separate outputs.",
            program: "x = strread('1 2','%f');",
            display_output: None,
            verification: BuiltinExampleVerification::Assertions {
                source: "assert(isequal(x,[1;2]));",
            },
            ..TEXTSCAN_CATALOG_ENTRY.documentation.examples[0]
        }],
        ..TEXTSCAN_CATALOG_ENTRY.documentation
    },
    extensions: &[],
    ..TEXTSCAN_CATALOG_ENTRY
};

pub const TEXTREAD_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{name:"textread"},
 descriptor:&BuiltinDescriptor{
 signatures:&[BuiltinSignatureDescriptor{label:"[varargout] = textread(source, formatSpec, args...)",inputs:&COLUMN_INPUTS,outputs:&[BuiltinParamDescriptor{name:"varargout",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Variadic,default:None,description:"One output per conversion column."}]}],
 output_mode:BuiltinOutputMode::ByRequestedOutputCount,
 ..TEXTSCAN_DESCRIPTOR
 },
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(inference::infer_columns)),..TEXTSCAN_CATALOG_ENTRY.contract},
 documentation:BuiltinDocumentation{
 title:Some("textread"),slug:Some("textread"),summary:"Read formatted columns from a file into separate outputs.",description:"Read formatted columns from a file into separate outputs.",
 sections:&[BuiltinDocumentationSection{heading:"Usage",paragraphs:&["Supply a format and request one output per conversion column."]}],
 keywords:&["textread"],related:&["textscan"],links:&[],faqs:&[],
 examples:&[BuiltinExample{id:"example",title:"Read formatted columns from a file into separate outputs.",program:"f = tempname; fid = fopen(f,'w'); fprintf(fid,'1 2'); fclose(fid); x = textread(f,'%f'); delete(f);",display_output:None,verification:BuiltinExampleVerification::Assertions{source:"assert(isequal(x,[1;2]));"},..TEXTSCAN_CATALOG_ENTRY.documentation.examples[0]}],
 ..TEXTSCAN_CATALOG_ENTRY.documentation
 },
 extensions:&[],
 ..TEXTSCAN_CATALOG_ENTRY
};
