use super::annotations::RECTANGLE_CATALOG_ENTRY;
use crate::{
    catalog::inference::{argument_error, finish_fixed_outputs},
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
            "RM-CATALOG-TREEPLOT-ARITY",
            "expected parent indices and optional node and edge styles",
            0,
        ));
    }
    if let Some(p) = request.arguments.first() {
        if !matches!(
            p.kind,
            ValueKindFact::Unknown
                | ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
        ) || p.storage == StorageFact::Sparse
            || p.shape.element_count() == Some(0)
            || p.shape
                .known_dims()
                .is_some_and(|d| d.len() > 2 || d.len() == 2 && d[0].is_some_and(|n| n != 1))
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-TREEPLOT-PARENTS",
                "expected a nonempty row vector of parent indices",
                0,
            ));
        }
    }
    for (index, spec) in request.arguments.iter().enumerate().skip(1) {
        if !matches!(
            spec.kind,
            ValueKindFact::Unknown | ValueKindFact::String | ValueKindFact::Character
        ) {
            diagnostics.push(argument_error(
                "RM-CATALOG-TREEPLOT-STYLE",
                "expected a style string",
                index,
            ));
        }
    }
    finish_fixed_outputs(entry, request, vec![], diagnostics)
}
const P: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "p",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "One parent index per node. Zero indicates a root.",
};
const NODE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "NodeSpec",
    ty: BuiltinParamType::StyleSpec,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Node marker and color.",
};
const EDGE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "EdgeSpec",
    description: "Edge style, marker and color.",
    ..NODE
};
pub const TREEPLOT_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"treeplot"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..RECTANGLE_CATALOG_ENTRY.contract},
    descriptor:&BuiltinDescriptor{
        signatures:&[
            BuiltinSignatureDescriptor{label:"treeplot(p)",inputs:&[P],outputs:&[]},
            BuiltinSignatureDescriptor{label:"treeplot(p,NodeSpec,EdgeSpec)",inputs:&[P,NODE,EDGE],outputs:&[]},
        ],
        output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
        errors:&[
            BuiltinErrorDescriptor{code:"RM.TREEPLOT.INVALID_ARGUMENT",identifier:Some("RunMat:treeplot:InvalidArgument"),message:"treeplot: invalid argument",when:"The parent indices or style strings are invalid."},
            BuiltinErrorDescriptor{code:"RM.TREEPLOT.TOO_MANY_OUTPUTS",identifier:Some("RunMat:treeplot:TooManyOutputs"),message:"treeplot: too many outputs",when:"An output is requested."},
        ]
    },
    documentation:BuiltinDocumentation{
        title:Some("treeplot"),slug:Some("treeplot"),authority:BuiltinDocumentationAuthority::Catalog,
        keywords:&["parent","forest","tree"],related:&["treelayout","plot"],
        summary:"Draw a forest from a row of parent indices.",
        description:"Use zero for each root and a one-based parent index for every other node. The horizontal axis label gives the largest number of edges from a root to a leaf. Use an empty style string to select the default node or edge appearance.",
        examples:&[BuiltinExample::checked("Draw a forest","treeplot([0 1 1 0 4],'bo','r:');","assert(numel(findall(gca,'Type','line')) == 2);",BuiltinExampleHarness::BrowserGraphics)],
        status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY
    },
    ..RECTANGLE_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&TREEPLOT_CATALOG_ENTRY];
