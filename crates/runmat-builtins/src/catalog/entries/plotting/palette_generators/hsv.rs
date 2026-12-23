use super::shared;
use crate::*;

const SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "c = hsv()",
        inputs: &shared::INPUTS_NONE,
        outputs: &shared::OUTPUTS,
    },
    BuiltinSignatureDescriptor {
        label: "c = hsv(m)",
        inputs: &shared::INPUTS_LENGTH,
        outputs: &shared::OUTPUTS,
    },
];

pub(super) const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &shared::ERRORS,
};

pub(super) const INTEGER_CAPABILITIES: [BuiltinIntegerCapabilityDescriptor; 1] =
    [BuiltinIntegerCapabilityDescriptor {
        form: "c = hsv(integer_m)",
        inputs: &shared::LENGTH_INTEGER_INPUTS,
        computation_domain: BuiltinIntegerComputationDomain::Structural,
        output_class: BuiltinIntegerOutputClassRule::Double,
        overflow: BuiltinIntegerOverflowRule::NotApplicable,
        backend: BuiltinIntegerBackendRule::HostOnly,
        overload: BuiltinIntegerOverloadKind::StructuralParameter,
        notes: "An exact host integer row count is range-checked before RGB generation; output remains host double.",
    }];

pub const HSV_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"hsv"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&DESCRIPTOR,
    integer_capabilities:&INTEGER_CAPABILITIES,
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("hsv"),
        keywords: &["colormap","hue","saturation"],examples: &[crate::BuiltinExample::checked("Create a six-color map","c = hsv(6);","assert(isequal(size(c),[6 3]));",crate::BuiltinExampleHarness::Native)],

        summary:"Generate a cyclic RGB palette with evenly spaced hues.",
        description:"hsv(m) returns m rows starting at red with saturation and value equal to one. With no argument it uses the current colormap length.",
        ..BuiltinDocumentation::EMPTY
    },
    ..super::JET_CATALOG_ENTRY
};
