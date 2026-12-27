//! Boxplot public identity, option names, and conditional static contract.
mod contract;
mod documentation;
mod inference;
mod options;
#[cfg(test)]
mod tests;

use crate::*;
use runmat_types::{CapabilityRequirement, EffectKind, ExecutionStackRequirement};

pub use contract::{
    BOXPLOT_DESCRIPTOR, BOXPLOT_ERROR_INTERNAL, BOXPLOT_ERROR_INVALID_ARGUMENT,
    BOXPLOT_ERROR_TOO_MANY_OUTPUTS, BOXPLOT_EXTENSIONS, BOXPLOT_GPU_INPUT_EXTENSION,
    BOXPLOT_INTEGER_CAPABILITIES, BOXPLOT_INTEGER_DATA_EXTENSION, BOXPLOT_INTEGER_GROUP_EXTENSION,
    BOXPLOT_INTEGER_OPTION_EXTENSION, BOXPLOT_LOGICAL_DATA_EXTENSION,
    BOXPLOT_LOGICAL_GROUP_EXTENSION, BOXPLOT_LOGICAL_OPTION_EXTENSION,
};
pub use options::BoxplotOptionKind;

pub const BOXPLOT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    audience: crate::BuiltinCatalogAudience::Public,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "boxplot" },
    category: "stats/summary",
    documentation: documentation::DOCUMENTATION,
    descriptor: &BOXPLOT_DESCRIPTOR,
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
            inference::infer,
        )),
        compatibility: BuiltinCompatibility::Matlab,
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        purity: BuiltinPurity::Impure,
        semantic_kind: BuiltinSemanticKind::General,
        workspace_effect: None,
        environment_effect: None,
        effects: &[
            EffectKind::UserInterface,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ],
        capabilities: &[CapabilityRequirement::UserInterface],
    },
    placement: BuiltinPlacementContract {
        preparation: BuiltinOperandPreparation::RuntimeOwned,
        portability: BuiltinPortability::NativeAndWasm,
        accelerator: BuiltinAcceleratorPolicy::Optional,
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
    extensions: &BOXPLOT_EXTENSIONS,
    integer_capabilities: &BOXPLOT_INTEGER_CAPABILITIES,
    integer_audit: None,
    suppress_auto_output: true,
};

const SAMPLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ydata",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Numeric sample vector or matrix.",
};
const GROUP: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "xgroupdata",
    description: "Group coordinates for a sample vector.",
    ..SAMPLE
};
const AXES: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "ax",
    ty: BuiltinParamType::AxesHandle,
    description: "Target axes.",
    ..SAMPLE
};
const TABLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "tbl",
    ty: BuiltinParamType::Any,
    description: "Table or timetable.",
    ..SAMPLE
};
const XVAR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "xvar",
    description: "Variables containing numeric group coordinates.",
    ..TABLE
};
const YVAR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "yvar",
    description: "Numeric sample variables.",
    ..TABLE
};
const PROPS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "options",
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    description: "BoxWidth, Orientation and BoxFaceColor.",
    ..SAMPLE
};
const OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "b",
    ty: BuiltinParamType::Any,
    description: "Box chart object.",
    ..SAMPLE
}];
pub const BOXCHART_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "b = boxchart(ydata,...)",
            inputs: &[SAMPLE, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(xgroupdata,ydata,...)",
            inputs: &[GROUP, SAMPLE, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(ax,ydata,...)",
            inputs: &[AXES, SAMPLE, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(ax,xgroupdata,ydata,...)",
            inputs: &[AXES, GROUP, SAMPLE, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(ax,tbl,xvar,yvar,...)",
            inputs: &[AXES, TABLE, XVAR, YVAR, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(ax,tbl,yvar,...)",
            inputs: &[AXES, TABLE, YVAR, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(tbl,xvar,yvar,...)",
            inputs: &[TABLE, XVAR, YVAR, PROPS],
            outputs: OUTPUT,
        },
        BuiltinSignatureDescriptor {
            label: "b = boxchart(tbl,yvar,...)",
            inputs: &[TABLE, YVAR, PROPS],
            outputs: OUTPUT,
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[],
};
fn infer_chart(
    request: &runmat_types::CallRequest,
    entry: &BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    use crate::catalog::inference::{argument_error, finish_fixed};
    use runmat_types::*;
    let mut errors = vec![];
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        errors.push(argument_error(
            "RM-CATALOG-BOXCHART-ARITY",
            "provide numeric samples or a table and variable selectors",
            0,
        ));
    }
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(standard::GRAPHICS_BOX_CHART.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            if request.arguments.len()>2 || request.arguments.iter().take(2).any(|arg| matches!(
                &arg.kind, ValueKindFact::Object(obj) if obj.runtime_class.as_ref().is_some_and(|class| class.is(standard::TABLE) || class.is(standard::TIMETABLE))
            )) { ShapeFact::Unknown } else { ShapeFact::Scalar },
            StorageFact::Opaque,
        ),
        errors,
    )
}
pub const BOXCHART_CATALOG_ENTRY:BuiltinCatalogEntry=BuiltinCatalogEntry{
 identity:BuiltinCatalogIdentity{name:"boxchart"},
 contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer_chart)),..BOXPLOT_CATALOG_ENTRY.contract},
 descriptor:&BOXCHART_DESCRIPTOR,
 extensions:&[],
 integer_capabilities:&[
    BuiltinIntegerCapabilityDescriptor {
        form:"boxchart(ydata) with integer samples",
        inputs:&[BuiltinIntegerInputCapability {name:"ydata", classes:&crate::ALL_INTEGER_CLASSES, availability:BuiltinIntegerInputAvailability::Documented, scalar_double:BuiltinIntegerScalarDoubleRule::NotApplicable,notes:"Numeric sample data."}],
        notes:"Compute statistics in double precision and retain the sample class in YData.",
        ..BOXPLOT_INTEGER_CAPABILITIES[0]
    },
    BuiltinIntegerCapabilityDescriptor {
        form:"boxchart(xgroupdata,ydata) or GroupByColor with integer groups",
        inputs:&[BuiltinIntegerInputCapability {name:"xgroupdata or cgroupdata", classes:&crate::ALL_INTEGER_CLASSES, availability:BuiltinIntegerInputAvailability::Documented, scalar_double:BuiltinIntegerScalarDoubleRule::NotApplicable,notes:"Numeric position or color groups."}],
        notes:"Group by exact keys. Position coordinates must be representable for rendering.",
        ..BOXPLOT_INTEGER_CAPABILITIES[1]
    }
 ],
 documentation:BuiltinDocumentation{
 authority:BuiltinDocumentationAuthority::Catalog,
 title:Some("boxchart"),
 keywords:&["quartile","median","whisker"],
 summary:"Display a distribution for each sample column or numeric group.",
 description:concat!(
    "Supply a vector, a matrix of sample columns or numeric group coordinates and a sample vector. ",
    "Set Orientation and BoxWidth at creation. Change BoxFaceColor on the returned chart. ",
    "For a table, select numeric columns by name or index. Pair each sample column with a group column or share one column across series. Use GroupByColor with a vector of labels to draw one series per color group.",
 ),
 examples:&[BuiltinExample::checked(
    "Compare sample columns",
    "b = boxchart([1 10;2 20;3 30]); b.BoxFaceColor = 'red';",
    "assert(isequal(b.BoxFaceColor,[1 0 0])); t=table([1;2;3],[4;5;6]); h=boxchart(t,[1 2]); assert(numel(h)==2); assert(isequal(h(2).YData,[4;5;6]));",
    BuiltinExampleHarness::BrowserGraphics,
 )],
 status:Some(BuiltinDocumentationStatus::Partial),
 ..BuiltinDocumentation::EMPTY
 },
 ..BOXPLOT_CATALOG_ENTRY
};
