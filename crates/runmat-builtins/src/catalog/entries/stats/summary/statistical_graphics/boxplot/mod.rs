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
    ty: BuiltinParamType::NumericOrCategoricalArray,
    description: "Numeric or categorical group coordinates for a sample vector.",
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
    description: "Variables containing numeric or categorical group coordinates.",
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
    description: "GroupByColor, BoxWidth, Orientation and BoxFaceColor.",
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
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BoxChartOption {
    GroupByColor,
    Width,
    FaceColor,
    Orientation,
}

impl BoxChartOption {
    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "groupbycolor" => Some(Self::GroupByColor),
            "boxwidth" => Some(Self::Width),
            "boxfacecolor" => Some(Self::FaceColor),
            "orientation" => Some(Self::Orientation),
            _ => None,
        }
    }
}

/// After removing any axes and table, exactly one data prefix can leave
/// complete option pairs. Both the checker and execution use that prefix.
pub fn boxchart_prefix(count: usize) -> Option<usize> {
    [1, 2]
        .into_iter()
        .find(|&n| BOXCHART_DESCRIPTOR.option_names(n, count).is_some())
}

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
    if let (Some(first), Some(prefix)) = (
        request.arguments.first(),
        boxchart_prefix(request.arguments.len()),
    ) {
        // A numeric scalar may resolve to a live axes handle. Tables and
        // unknown receivers need runtime dispatch before selecting a form.
        let categorical = matches!(&first.kind, ValueKindFact::Object(obj)
            if obj.runtime_class.as_ref().is_some_and(|class| class.is(standard::CATEGORICAL)));
        let numeric = matches!(first.kind, ValueKindFact::Numeric(_));
        if categorical
            || (numeric && (first.shape.is_definitely_nonscalar() || request.arguments.len() == 1))
        {
            let sample = &request.arguments[prefix - 1];
            let is_matrix = |shape: &ShapeFact| matches!(shape, ShapeFact::Shaped {dims} if dims.iter().filter(|d| matches!(d,DimensionFact::Known(n) if *n>1)).count()>1);
            if (categorical && prefix == 1)
                || matches!(
                    sample.kind,
                    ValueKindFact::Logical
                        | ValueKindFact::Character
                        | ValueKindFact::String
                        | ValueKindFact::Cell(_)
                )
                || sample.shape.element_count() == Some(0)
            {
                errors.push(argument_error(
                    "RM-CATALOG-BOXCHART-DATA",
                    "expected nonempty numeric samples",
                    prefix - 1,
                ));
            }
            if prefix == 2
                && (is_matrix(&sample.shape)
                    || (numeric
                        && (is_matrix(&first.shape)
                            || matches!((first.shape.element_count(),sample.shape.element_count()),(Some(x),Some(y)) if x!=y))))
            {
                errors.push(argument_error(
                    "RM-CATALOG-BOXCHART-GROUPS",
                    "expected matching group and sample vectors",
                    0,
                ));
            }
            let mut colored = false;
            for index in (prefix..request.arguments.len()).step_by(2) {
                let Some(name) = request.literals.literal_string_at(index) else {
                    continue;
                };
                let invalid = match BoxChartOption::parse(&name) {
                    None => true,
                    Some(BoxChartOption::Width) => request
                        .literals
                        .numeric_at(index + 1)
                        .is_some_and(|w| !w.is_finite() || w <= 0.0),
                    Some(BoxChartOption::Orientation) => request
                        .literals
                        .literal_string_at(index + 1)
                        .is_some_and(|v| {
                            !v.eq_ignore_ascii_case("horizontal")
                                && !v.eq_ignore_ascii_case("vertical")
                        }),
                    Some(BoxChartOption::GroupByColor) => {
                        std::mem::replace(&mut colored, true) || is_matrix(&sample.shape)
                    }
                    Some(BoxChartOption::FaceColor) => false,
                };
                if invalid {
                    errors.push(argument_error(
                        "RM-CATALOG-BOXCHART-OPTION",
                        "invalid box chart option or value",
                        index,
                    ));
                }
            }
        }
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
 summary:"Display a distribution for each sample column or group.",
 description:concat!(
    "Supply a sample vector or matrix. To group a vector, pass numeric or categorical coordinates before the samples. ",
    "Set Orientation and BoxWidth at creation. Change BoxFaceColor on the returned chart. ",
    "For a table, select columns by name or index. Pair each sample column with a group column or share one column across series. Use GroupByColor with a vector of labels to draw one series per color group.",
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
