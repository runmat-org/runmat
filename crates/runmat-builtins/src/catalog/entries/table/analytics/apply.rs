use super::transformation::{param, with_callback, Transformation};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{standard, CallInference, CallRequest, DynamicReason, ValueFact, ValueKindFact};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableMapOption {
    Input,
    Group,
    Format,
    Handler,
    Separate,
    Extract,
    Names,
    Count,
}

#[derive(Default)]
pub struct TableMapOptions {
    slots: [Option<usize>; 8],
}

impl TableMapOptions {
    pub fn get(&self, key: TableMapOption) -> Option<usize> {
        self.slots[key as usize]
    }
    pub fn bind(
        row: bool,
        count: usize,
        mut text: impl FnMut(usize) -> Option<String>,
    ) -> Result<Self, &'static str> {
        use TableMapOption::*;
        let controls = [
            ("InputVariables", Input),
            ("GroupingVariables", Group),
            ("OutputFormat", Format),
            ("ErrorHandler", Handler),
            ("SeparateInputs", Separate),
            ("ExtractCellContents", Extract),
            ("OutputVariableNames", Names),
            ("NumOutputs", Count),
        ];
        let mut result = Self::default();
        if !count.is_multiple_of(2) {
            return Err("expected name-value pairs");
        }
        for i in (0..count).step_by(2) {
            let Some(word) = text(i) else { continue };
            let key = resolve_option_name(&word, if row { &controls[..] } else { &controls[..4] })
                .map_err(|_| "unknown or ambiguous table mapping option")?;
            if result.slots[key as usize].replace(i + 1).is_some() {
                return Err("repeated table mapping option");
            }
        }
        Ok(result)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    if request.arguments.len() < 2 {
        diagnostics.push(argument_error(
            "RM-TABLE-MAP-INPUT",
            "expected a function and a table",
            0,
        ));
    } else {
        match &request.arguments[1].kind {
            ValueKindFact::Unknown => {}
            ValueKindFact::Object(o)
                if o.runtime_class.as_ref().is_none_or(|c| {
                    c == &standard::TABLE.owned() || c == &standard::TIMETABLE.owned()
                }) => {}
            _ => diagnostics.push(argument_error(
                "RM-TABLE-MAP-CLASS",
                "expected a table or timetable",
                1,
            )),
        }
        if let Err(msg) = TableMapOptions::bind(
            entry.identity.name == "rowfun",
            request.arguments.len() - 2,
            |i| request.literals.literal_string_at(i + 2),
        ) {
            diagnostics.push(argument_error("RM-TABLE-MAP-OPTION", msg, 2));
        }
    }
    finish_fixed_outputs(
        entry,
        request,
        vec![ValueFact::unknown(DynamicReason::RuntimeValue)],
        diagnostics,
    )
}

const INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        ty: BuiltinParamType::Callable,
        ..param("func", "Function to apply.")
    },
    param("T", "Input table or timetable."),
    BuiltinParamDescriptor {
        arity: BuiltinParamArity::Variadic,
        ty: BuiltinParamType::NameValuePairs,
        ..param("options", "Name-value pairs.")
    },
];
const OUTPUTS: &[BuiltinParamDescriptor] = &[param("B", "Results in the requested output format.")];
const fn descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    }
}
const MAP:Transformation=Transformation{
    provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    sections:&[BuiltinDocumentationSection{heading:"Behavior",paragraphs:&["InputVariables selects the data. GroupingVariables partitions rows by key. OutputFormat chooses a table, timetable, uniform array or cell array. ErrorHandler supplies an alternative result when the function fails."]}],
    implementation:&[BuiltinDocumentationLink{label:"Applying table functions",target:BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/apply.rs")}],
    infer
};
const fn example(program: &'static str, source: &'static str) -> BuiltinExample {
    BuiltinExample {
        id: "apply",
        title: "Apply a function to table data",
        program,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions { source },
    }
}
pub(super) const VARFUN: BuiltinCatalogEntry = with_callback(MAP.entry(
    "varfun",
    &descriptor(&[BuiltinSignatureDescriptor {
        label: "B = varfun(func,T,options)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }]),
    "Apply a function separately to each selected variable.",
    &[example(
        "T=table([1;2],[3;4]); B=varfun(@sum,T,'OutputFormat','uniform');",
        "assert(isequal(B,[3 7]));",
    )],
));
pub(super) const ROWFUN:BuiltinCatalogEntry=with_callback(MAP.entry(
    "rowfun",&descriptor(&[BuiltinSignatureDescriptor{label:"B = rowfun(func,T,options)",inputs:INPUTS,outputs:OUTPUTS}]),
    "Apply a function to each row. SeparateInputs controls argument packing and OutputVariableNames names the results.",
    &[example("T=table([1;2],[3;4]); B=rowfun(@plus,T,'OutputVariableNames','Total');","assert(isequal(B.Total,[4;6]));")]
));
