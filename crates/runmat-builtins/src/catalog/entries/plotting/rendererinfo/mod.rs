use super::opengl::OPENGL_CATALOG_ENTRY;
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-RENDERERINFO-ARITY",
            "expected at most one target",
            1,
        ));
    }
    let count = if let Some(target) = request.arguments.first() {
        if !matches!(
            target.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Object(_)
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
        ) {
            diagnostics.push(argument_error(
                "RM-CATALOG-RENDERERINFO-TARGET",
                "expected axes or standalone visualizations",
                0,
            ));
        }
        target.shape.element_count()
    } else {
        Some(1)
    };
    let mut fields = std::collections::BTreeMap::new();
    for name in ["GraphicsRenderer", "Vendor", "Version", "RendererDevice"] {
        fields.insert(
            name.into(),
            ValueFact::proven(
                ValueKindFact::Character,
                ShapeFact::from(vec![Some(1), None]),
                StorageFact::Dense,
            ),
        );
    }
    fields.insert(
        "Details".into(),
        ValueFact::scalar(ValueKindFact::Struct(StructFact::scalar(
            Default::default(),
            false,
        ))),
    );
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Struct(StructFact::array(fields, true, vec![], false)),
            ShapeFact::from(vec![Some(1), count]),
            StorageFact::Dense,
        ),
        diagnostics,
    )
}

pub const RENDERERINFO_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"rendererinfo"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    contract:BuiltinContractDeclaration{
        inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        purity:BuiltinPurity::Impure,
        effects:&[EffectKind::EnvironmentRead,EffectKind::MayThrow],
        ..OPENGL_CATALOG_ENTRY.contract
    },
    descriptor:&BuiltinDescriptor{
        signatures:&[BuiltinSignatureDescriptor{
            label:"info = rendererinfo(target)",
            inputs:&[BuiltinParamDescriptor{name:"target",description:"Axes or standalone visualizations.",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Optional,default:None}],
            outputs:&[BuiltinParamDescriptor{name:"info",description:"One renderer structure per target.",ty:BuiltinParamType::Any,arity:BuiltinParamArity::Required,default:None}],
        }],
        output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
        errors:&[
            BuiltinErrorDescriptor{code:"RM.RENDERERINFO.INVALID_ARGUMENT",identifier:Some("RunMat:rendererinfo:InvalidArgument"),message:"rendererinfo: invalid target",when:"The target is not a live axes or standalone visualization."},
            BuiltinErrorDescriptor{code:"RM.RENDERERINFO.TOO_MANY_OUTPUTS",identifier:Some("RunMat:rendererinfo:TooManyOutputs"),message:"rendererinfo: too many outputs",when:"More than one output is requested."},
        ]
    },
    documentation:BuiltinDocumentation{
        title:Some("rendererinfo"),slug:Some("rendererinfo"),authority:BuiltinDocumentationAuthority::Catalog,
        keywords:&["graphics","renderer","device"],related:&["opengl","gca"],
        summary:"Inspect the session’s graphics renderer.",
        description:"RunMat reports the shared plotting device when available. The query leaves device initialization to the host. Unknown strings are empty and Details contains only available adapter information. Target arrays return a row of structures for the same session.",
        examples:&[BuiltinExample::checked("Inspect the renderer","info = rendererinfo();","assert(isstruct(info.Details));",BuiltinExampleHarness::Portable)],
        status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY
    },
    suppress_auto_output:false,
    ..OPENGL_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&RENDERERINFO_CATALOG_ENTRY];
