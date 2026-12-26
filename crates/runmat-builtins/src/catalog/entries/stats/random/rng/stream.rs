use super::*;
use crate::catalog::inference::{argument_error, finish_fixed};
use runmat_types::*;
fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !matches!(request.arguments.len(), 1 | 3) {
        diagnostics.push(argument_error(
            "RM-RANDSTREAM-ARITY",
            "Supply a generator name and an optional Seed pair",
            0,
        ));
    }
    let output = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(StaticClassIdentity::new("RandStream").owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(true),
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
pub const RANDSTREAM_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"RandStream"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&BuiltinDescriptor{signatures:&[BuiltinSignatureDescriptor{label:"s = RandStream(generator)",inputs:&[param("generator","Algorithm name.",Required)],outputs:&[param("s","Independent stream handle.",Required)]},BuiltinSignatureDescriptor{label:"s = RandStream(generator,'Seed',seed)",inputs:&[param("generator","Algorithm name.",Required),param("option","Seed.",Required),param("seed","Unsigned 32-bit seed or shuffle.",Required)],outputs:&[param("s","Independent stream handle.",Required)]}],errors:&[
    BuiltinErrorDescriptor{code:"RM.RANDSTREAM.ARGUMENT",identifier:Some("RunMat:RandStream:InvalidArgument"),when:"The algorithm or seed is invalid.",message:"Invalid stream argument"},
    BuiltinErrorDescriptor{code:"RM.RANDSTREAM.OUTPUTS",identifier:Some("RunMat:RandStream:TooManyOutputs"),when:"More than one result was requested.",message:"Expected at most one output"},
],output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public},
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..RNG_CATALOG_ENTRY.contract},
    extensions:&[],integer_capabilities:&[],
    documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some("RandStream"),
        keywords: &["random","seed","generator"],examples: &[crate::BuiltinExample::checked("Repeat a seeded draw","s = RandStream('mt19937ar','Seed',1); x = rand(s,1,2);","assert(max(abs(x-[0.417022004702574 0.720324493442158])) < 1e-14);",crate::BuiltinExampleHarness::Native)],
        summary:"Create an independent random number stream.",description:"Pass the handle as the first argument to rand or randn to draw host arrays without advancing the session generator. For example, s = RandStream('mt19937ar','Seed',42) creates a Twister stream. Assigning s to another variable shares the stream position. Substreams and custom normal transforms are unavailable.",status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
    ..RNG_CATALOG_ENTRY
};
