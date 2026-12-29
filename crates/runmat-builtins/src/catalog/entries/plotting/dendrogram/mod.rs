use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    if request.arguments.is_empty() {
        diagnostics.push(argument_error(
            "RM-DENDROGRAM-TREE",
            "Expected a linkage matrix",
            0,
        ));
    }
    let vector = |shape: ShapeFact| {
        ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            shape,
            StorageFact::Dense,
        )
    };
    finish_fixed_outputs(
        entry,
        request,
        vec![
            ValueFact::unknown(DynamicReason::RuntimeValue),
            vector(ShapeFact::from(vec![None, Some(1)])),
            vector(ShapeFact::from(vec![Some(1), None])),
        ],
        diagnostics,
    )
}
const TREE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tree",
    description: "Three-column linkage matrix with one binary merge per row.",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
};
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ax",
    description: "Target axes.",
    ty: BuiltinParamType::AxesHandle,
    ..TREE
};
const P: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "P",
    description: "Maximum number of leaves. Set to zero for the full tree.",
    ty: BuiltinParamType::NumericScalar,
    ..TREE
};
const OPTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    description:
        "Leaf order, crossing checks, orientation, labels, colors, markers, cut and parent figure.",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    ..TREE
};
const fn form(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: &[
            BuiltinParamDescriptor {
                name: "H",
                description: "Line objects for the visible merges.",
                ty: BuiltinParamType::Any,
                ..TREE
            },
            BuiltinParamDescriptor {
                name: "T",
                description: "Column mapping observations to displayed leaf numbers.",
                ..TREE
            },
            BuiltinParamDescriptor {
                name: "outperm",
                description: "Leaf numbers in display order, as a row.",
                ..TREE
            },
        ],
    }
}
pub const DENDROGRAM_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:"dendrogram"},
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&BuiltinDescriptor{
        signatures:&[
            form("dendrogram(tree,Name,Value,...)",&[TREE,OPTS]),
            form("dendrogram(tree,P,Name,Value,...)",&[TREE,P,OPTS]),
            form("dendrogram(ax,tree,Name,Value,...)",&[AX,TREE,OPTS]),
            form("dendrogram(ax,tree,P,Name,Value,...)",&[AX,TREE,P,OPTS]),
        ],
        output_mode:BuiltinOutputMode::ByRequestedOutputCount,completion_policy:BuiltinCompletionPolicy::Public,
        errors:&[COORDINATE_ERROR_TOO_MANY_OUTPUTS],
    },
    documentation:BuiltinDocumentation{
        authority:BuiltinDocumentationAuthority::Catalog,title:Some("dendrogram"),slug:Some("dendrogram"),
        keywords:&["linkage","hierarchical clustering"],summary:"Draw a hierarchical cluster tree.",
        description:"Each line joins two clusters at their linkage height. The plot shows up to 30 leaves by default. Pass zero to display every observation. Reorder takes a permutation of all observations and must keep each collapsed group together. Orientation places the root at the top, bottom, left or right. Labels apply to individual observations. ClusterIndices takes precedence over ColorThreshold. ShowMarkers adds leaf symbols and ShowCut indicates the split when a single height separates the groups.",
        examples:&[BuiltinExample::checked("Collapse one pair","[h,t,p]=dendrogram([1 3 1;2 4 2],2);","assert(numel(h)==1); assert(isequal(t,[1;2;1])); assert(isequal(p,[1 2]));",BuiltinExampleHarness::BrowserGraphics)],
        status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY
    },
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..super::surf::SURF_CATALOG_ENTRY.contract},
    integer_capabilities:&[],extensions:&[],..super::surf::SURF_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&DENDROGRAM_CATALOG_ENTRY];
