use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
use crate::*;
use runmat_types::*;

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    // A scalar x can also look like an axes handle. Diagnose only when
    // neither calling convention can accommodate the arguments.
    let valid_xy = |offset: usize| {
        let data = &args[offset..];
        (3..=10).contains(&data.len())
            && data[..2].iter().all(|a| {
                a.shape.known_dims().is_none_or(|d| {
                    d.len() <= 2
                        && (d.len() < 2 || d.iter().any(|size| size.is_none_or(|n| n <= 1)))
                }) && a
                    .numeric()
                    .is_none_or(|x| x.domain != NumericDomain::Complex)
            })
    };
    if !(valid_xy(0) || (args.first().is_some_and(possible_axes_target) && valid_xy(1))) {
        diagnostics.push(argument_error(
            "RM-GSCATTER-DATA",
            "Expected x and y vectors and a grouping variable after optional axes",
            0,
        ));
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        diagnostics,
    )
}
const X: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "x",
    description: "Horizontal coordinates.",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
};
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ax",
    description: "Target axes.",
    ty: BuiltinParamType::AxesHandle,
    ..X
};
const Y: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "y",
    description: "Vertical coordinates.",
    ..X
};
const G: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "g",
    description: "Group membership for each point.",
    ty: BuiltinParamType::Any,
    ..X
};
const fn option(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        arity: BuiltinParamArity::Optional,
        ..G
    }
}
const H: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "h",
    description: "One line handle per group.",
    ty: BuiltinParamType::Any,
    ..X
};
const INPUTS: &[BuiltinParamDescriptor] = &[
    AX,
    X,
    Y,
    G,
    option("clr", "Group colors."),
    option("sym", "Marker symbols."),
    option("siz", "Marker sizes in points."),
    option("doleg", "Show the legend."),
    option("xnam", "Horizontal axis label."),
    option("ynam", "Vertical axis label."),
    option("filled", "Fill marker faces."),
];
pub const GSCATTER_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "gscatter" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    descriptor: &BuiltinDescriptor {
        signatures: &[
            BuiltinSignatureDescriptor {
                label: "gscatter(x,y,g,...)",
                inputs: INPUTS.split_at(1).1,
                outputs: &[H],
            },
            BuiltinSignatureDescriptor {
                label: "gscatter(ax,x,y,g,...)",
                inputs: INPUTS,
                outputs: &[H],
            },
        ],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[COORDINATE_ERROR_TOO_MANY_OUTPUTS],
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("gscatter"),
        slug: Some("gscatter"),
        keywords: &["scatter", "groups"],
        summary: "Draw a scatter plot by group.",
        description: "Supply a group label for each point. Append 'filled' to fill the markers.",
        examples: &[BuiltinExample::checked(
            "Draw two groups",
            "h=gscatter([1 2 3],[4 5 6],[1 2 1]);",
            "assert(numel(h)==2);",
            BuiltinExampleHarness::BrowserGraphics,
        )],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::surf::SURF_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[],
    extensions: &[],
    ..super::surf::SURF_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&GSCATTER_CATALOG_ENTRY];
