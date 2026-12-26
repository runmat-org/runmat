use super::transformation::{param, Transformation};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ObjectFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Debug, Default)]
pub struct ReshapeOptions {
    pub data: Option<usize>,
    pub source: Option<usize>,
    pub nested: Option<usize>,
    pub constants: Option<usize>,
    pub groups: Option<usize>,
    pub names: Option<usize>,
    pub indicator: Option<usize>,
    pub aggregation: Option<usize>,
    pub naming_rule: Option<usize>,
}

impl ReshapeOptions {
    pub fn bind(
        operation: &str,
        count: usize,
        mut text: impl FnMut(usize) -> Option<String>,
    ) -> Result<Self, &'static str> {
        let offsets = OPTIONS
            .pair_offsets(count)
            .ok_or("incomplete table reshape option")?;
        let unstack = operation == "unstack";
        let mut options = Self::default();
        for index in offsets {
            let Some(name) = text(index) else {
                continue;
            };
            let slot = match name.to_ascii_lowercase().as_str() {
                "newvariablenames" if operation == "splitvars" => &mut options.names,
                "newvariablename" if operation == "mergevars" => &mut options.names,
                "mergeastable" if operation == "mergevars" => &mut options.nested,
                "constantvariables" if unstack || operation == "stack" => &mut options.constants,
                "newdatavariablename" if operation == "stack" => &mut options.names,
                "indexvariablename" if operation == "stack" => &mut options.indicator,
                "newdatavariablenames" if unstack => &mut options.names,
                "groupingvariables" if unstack => &mut options.groups,
                "aggregationfunction" if unstack => &mut options.aggregation,
                "datavariables" if operation == "rows2vars" => &mut options.data,
                "variablenamessource" if operation == "rows2vars" => &mut options.source,
                "variablenamingrule" if unstack || operation == "rows2vars" => {
                    &mut options.naming_rule
                }
                _ => return Err("unknown table reshape option"),
            };
            if slot.replace(index + 1).is_some() {
                return Err("repeated table reshape option");
            }
        }
        Ok(options)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    let op = entry.identity.name;
    let required = match op {
        "rows2vars" => 1,
        "unstack" | "convertvars" => 3,
        "splitvars" if request.arguments.len() < 2 => 1,
        _ => 2,
    };
    if request.arguments.len() < required {
        diagnostics.push(argument_error(
            "RM-TABLE-RESHAPE-INPUT",
            "missing table or variable selector",
            0,
        ));
    } else if !entry.descriptor.accepts_counts(request.arguments.len(), 0) {
        diagnostics.push(argument_error(
            "RM-TABLE-RESHAPE-INPUT",
            "unsupported number of table transformation inputs",
            required,
        ));
    } else if let Err(message) = ReshapeOptions::bind(op, request.arguments.len() - required, |i| {
        request.literals.literal_string_at(i + required)
    }) {
        diagnostics.push(argument_error("RM-TABLE-RESHAPE-OPTION", message, required));
    }
    let mut class = None;
    if let Some(input) = request.arguments.first() {
        match &input.kind {
            ValueKindFact::Object(obj)
                if obj.runtime_class.as_ref().is_none_or(|c| {
                    c == &standard::TABLE.owned() || c == &standard::TIMETABLE.owned()
                }) =>
            {
                class = obj.runtime_class.clone()
            }
            ValueKindFact::Unknown => {}
            _ => diagnostics.push(argument_error(
                "RM-TABLE-RESHAPE-CLASS",
                "expected a table or timetable",
                0,
            )),
        }
    }
    let table = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: if op == "rows2vars" {
                Some(standard::TABLE.owned())
            } else {
                class
            },
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    if !matches!(op, "stack" | "unstack") {
        return finish_fixed_outputs(entry, request, vec![table], diagnostics);
    }
    let indices = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(entry, request, vec![table, indices], diagnostics)
}
const TABLE: BuiltinParamDescriptor = param("T", "Input table or timetable.");
const VARS: BuiltinParamDescriptor = param("vars", "Variables to reshape.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    ..param("options", "Name-value options.")
};
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    param("U", "Reshaped rows."),
    param("i", "One-based input row corresponding to each output row."),
];
const fn descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: if signatures[0].outputs.len() == 1 {
            BuiltinOutputMode::Fixed
        } else {
            BuiltinOutputMode::ByRequestedOutputCount
        },
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    }
}
macro_rules! transform {
    ($paragraphs:expr) => {
        Transformation {
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            sections: &[BuiltinDocumentationSection { heading:"Behavior", paragraphs:$paragraphs }],
            implementation: &[BuiltinDocumentationLink{
                label:"Table reshape",
                target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/reshape.rs"),
            }],
            infer,
        }
    };
}
const fn example(program: &'static str, source: &'static str) -> BuiltinExample {
    BuiltinExample {
        id: "reshape",
        title: "Check the reshaped data",
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source },
    }
}
pub(super) const STACK:BuiltinCatalogEntry=transform!(&["Stack selected variables in each row in selector order. ConstantVariables chooses repeated columns. IndexVariableName names the categorical indicator and NewDataVariableName names the stacked data."]).entry("stack",&descriptor(&[BuiltinSignatureDescriptor{label:"[S,iu] = stack(T,vars,options)",inputs:&[TABLE,VARS,OPTIONS],outputs:OUTPUTS}]),"Turn columns into rows and record their source variables.",&[example("T=table([1;2],[3;4],'VariableNames',{'X','Y'}); [S,i]=stack(T,{'X','Y'},'NewDataVariableName','V');","assert(isequal(S.V,[1;3;2;4]) && isequal(i,[1;1;2;2]));")]);
pub(super) const UNSTACK:BuiltinCatalogEntry=super::transformation::with_callback(transform!(&["GroupingVariables chooses row keys and ConstantVariables selects columns to retain. Repeated numeric values use sum by default. AggregationFunction supplies an alternative reduction. NewDataVariableNames and VariableNamingRule control the output names."]).entry("unstack",&descriptor(&[BuiltinSignatureDescriptor{label:"[U,is] = unstack(T,vars,ivar,options)",inputs:&[TABLE,VARS,param("ivar","Indicator variable."),OPTIONS],outputs:OUTPUTS}]),"Turn indicator values into separate columns.",&[example("T=table([1;1;2;2],{'X';'Y';'X';'Y'},[1;3;2;4],'VariableNames',{'K','Kind','V'}); [U,i]=unstack(T,'V','Kind');","assert(isequal(U.X,[1;2]) && isequal(U.Y,[3;4]) && isequal(i,[1;3]));")]));

const RESULT: &[BuiltinParamDescriptor] =
    &[param("U", "Table or timetable with updated variables.")];

pub(super) const MERGE: BuiltinCatalogEntry = transform!(&[
    "Merge variables in selector order. NewVariableName sets the output name. MergeAsTable retains distinct variable types in a nested table.",
]).entry(
    "mergevars", &descriptor(&[BuiltinSignatureDescriptor {
        label:"U = mergevars(T,vars,options)",inputs:&[TABLE,VARS,OPTIONS],outputs:RESULT
    }]), "Combine variables in one multicolumn variable.",
    &[example("T=table([1;2],[3;4],'VariableNames',{'X','Y'}); U=mergevars(T,{'X','Y'},'NewVariableName','XY');","assert(isequal(U.XY,[1 3;2 4]));")]
);

pub(super) const SPLIT: BuiltinCatalogEntry = transform!(&[
    "Omit the selector to split every multicolumn variable. NewVariableNames supplies names for the resulting columns.",
]).entry(
    "splitvars", &descriptor(&[BuiltinSignatureDescriptor {
        label:"U = splitvars(T)",inputs:&[TABLE],outputs:RESULT
    },BuiltinSignatureDescriptor {
        label:"U = splitvars(T,vars,options)",inputs:&[TABLE,VARS,OPTIONS],outputs:RESULT
    }]), "Expand multicolumn variables into separate variables.",
    &[example("T=table([1 3;2 4],'VariableNames',{'XY'}); U=splitvars(T);","assert(isequal(U.XY_2,[3;4]));")]
);

pub(super) const CONVERT: BuiltinCatalogEntry = super::transformation::with_callback(
    transform!(&[
        "Use a type name or function handle. Each converted variable must keep the table height.",
    ])
    .entry(
        "convertvars",
        &descriptor(&[BuiltinSignatureDescriptor {
            label: "U = convertvars(T,vars,dataType)",
            inputs: &[
                TABLE,
                VARS,
                param("dataType", "Target class or conversion function."),
            ],
            outputs: RESULT,
        }]),
        "Convert selected table variables.",
        &[example(
            "T=table([1;2],'VariableNames',{'X'}); U=convertvars(T,'X','single');",
            "assert(isa(U.X,'single'));",
        )],
    ),
);

pub(super) const ROWS: BuiltinCatalogEntry = transform!(&[
    "DataVariables selects the variables to transpose. VariableNamesSource selects a column of output names. VariableNamingRule accepts modify or preserve.",
]).entry(
    "rows2vars", &descriptor(&[BuiltinSignatureDescriptor {
        label:"U = rows2vars(T,options)",inputs:&[TABLE,OPTIONS],outputs:RESULT
    }]), "Turn rows into variables and keep the original variable names in the first column.",
    &[example("T=table([1;2],[3;4],'VariableNames',{'X','Y'}); U=rows2vars(T);","assert(isequal(U.Var1,[1;3]) && isequal(U.Var2,[2;4]));")]
);
