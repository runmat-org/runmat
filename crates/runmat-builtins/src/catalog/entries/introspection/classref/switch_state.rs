use super::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-SWITCH-INPUT",
            "Supply one on or off value",
            0,
        ));
    }
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(standard::ON_OFF_SWITCH.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, output, diagnostics)
}
const fn param(
    name: &'static str,
    description: &'static str,
    arity: BuiltinParamArity,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity,
        default: None,
    }
}
use BuiltinParamArity::Required;
pub const ON_OFF_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"matlab.lang.OnOffSwitchState"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:"s = matlab.lang.OnOffSwitchState(value)",inputs:&[param("value","Scalar on or off state.",Required)],outputs:&[param("s","Switch state.",Required)]}],errors:&[
    BuiltinErrorDescriptor{code:"RM-SWITCH-INPUT",identifier:Some("RunMat:OnOffSwitchState:InvalidInput"),when:"The input does not name a switch state.",message:"Expected on, off, true, false, 1 or 0"},
    BuiltinErrorDescriptor{code:"RM-SWITCH-OUTPUT",identifier:Some("RunMat:OnOffSwitchState:TooManyOutputs"),when:"Multiple outputs requested.",message:"Expected at most one switch state"}],output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
    contract:BuiltinContractDeclaration{compatibility:BuiltinCompatibility::Matlab,inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..CLASSREF_CATALOG_ENTRY.contract},
    integer_capabilities:&[],
    documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some("matlab.lang.OnOffSwitchState"),
        keywords: &["logical","switch","state"],examples: &[crate::BuiltinExample::checked("Convert an enabled state","s = matlab.lang.OnOffSwitchState('on');","assert(logical(s));",crate::BuiltinExampleHarness::Native)],
        summary:"Represent a scalar switch as an enumeration member.",description:"Use on or off text, a logical scalar or numeric 1 or 0 to select a state. Negating a state returns the opposite member.",status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
    ..CLASSREF_CATALOG_ENTRY
};
