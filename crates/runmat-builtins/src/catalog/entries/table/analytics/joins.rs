use super::transformation::{param, Transformation};
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ObjectFact,
    ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Default, Debug)]
pub struct JoinOptions {
    pub keys: Option<usize>,
    pub left_keys: Option<usize>,
    pub right_keys: Option<usize>,
    pub left_variables: Option<usize>,
    pub right_variables: Option<usize>,
    pub merge_keys: Option<usize>,
    pub kind: Option<usize>,
}

impl JoinOptions {
    pub(crate) const LOOKUP: BuiltinSignatureDescriptor = BuiltinSignatureDescriptor {
        label: "[T,iright] = join(Tleft,Tright,options)",
        inputs: INPUTS,
        outputs: &[
            param("T", "Rows in left table order."),
            param("iright", "Matching row in Tright."),
        ],
    };
    pub(crate) fn infer_lookup(
        request: &CallRequest,
        entry: &BuiltinCatalogEntry,
    ) -> CallInference {
        infer_join(request, entry, true)
    }

    /// Store value positions relative to the first option name. A dynamic
    /// option name postpones checks that require the whole option list.
    pub fn bind(
        outer: bool,
        count: usize,
        mut name: impl FnMut(usize) -> Option<String>,
    ) -> Result<Self, &'static str> {
        let offsets = INPUTS[2]
            .pair_offsets(count)
            .ok_or("expected name-value pairs")?;
        let mut plan = Self::default();
        let mut dynamic = false;
        for i in offsets {
            let Some(key) = name(i) else {
                dynamic = true;
                continue;
            };
            let slot = match key.to_ascii_lowercase().as_str() {
                "keys" => &mut plan.keys,
                "leftkeys" => &mut plan.left_keys,
                "rightkeys" => &mut plan.right_keys,
                "leftvariables" => &mut plan.left_variables,
                "rightvariables" => &mut plan.right_variables,
                "mergekeys" if outer => &mut plan.merge_keys,
                "type" if outer => &mut plan.kind,
                _ => return Err("unknown join option"),
            };
            if slot.replace(i + 1).is_some() {
                return Err("duplicate join option");
            }
        }
        if plan.keys.is_some() && (plan.left_keys.is_some() || plan.right_keys.is_some()) {
            return Err("Keys conflicts with LeftKeys and RightKeys");
        }
        if !dynamic && plan.left_keys.is_some() != plan.right_keys.is_some() {
            return Err("supply LeftKeys and RightKeys together");
        }
        Ok(plan)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    infer_join(request, entry, false)
}
fn infer_join(request: &CallRequest, entry: &BuiltinCatalogEntry, lookup: bool) -> CallInference {
    let mut diagnostics = vec![];
    let outer = entry.identity.name == "outerjoin";
    if request.arguments.len() < 2 {
        diagnostics.push(argument_error("RM-JOIN-INPUT", "expected two tables", 0));
    } else if let Err(message) = JoinOptions::bind(outer, request.arguments.len() - 2, |i| {
        request.literals.literal_string_at(i + 2)
    }) {
        diagnostics.push(argument_error("RM-JOIN-OPTION", message, 2));
    }
    let mut class = standard::TABLE;
    for (i, arg) in request.arguments.iter().take(2).enumerate() {
        match &arg.kind {
            ValueKindFact::Unknown => {}
            ValueKindFact::Object(o)
                if o.runtime_class.as_ref() == Some(&standard::TIMETABLE.owned()) =>
            {
                class = standard::TIMETABLE
            }
            ValueKindFact::Object(o)
                if o.runtime_class
                    .as_ref()
                    .is_none_or(|c| c == &standard::TABLE.owned()) => {}
            _ => diagnostics.push(argument_error(
                "RM-JOIN-TYPE",
                "expected a table or timetable",
                i,
            )),
        }
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: Some(class.owned()),
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    let index = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![None, Some(1)]),
        StorageFact::Dense,
    );
    finish_fixed_outputs(
        entry,
        request,
        if lookup {
            vec![result, index]
        } else {
            vec![result, index.clone(), index]
        },
        diagnostics,
    )
}

const INPUTS: &[BuiltinParamDescriptor] = &[
    param("Tleft", "Left table."),
    param("Tright", "Right table."),
    BuiltinParamDescriptor {
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        ..param(
            "options",
            "Select key and output variables with name-value pairs.",
        )
    },
];
const OUTPUTS: &[BuiltinParamDescriptor] = &[
    param("T", "Rows ordered by key."),
    param("ileft", "Source row in Tleft, or zero if unmatched."),
    param("iright", "Source row in Tright, or zero if unmatched."),
];
const fn descriptor(signatures: &'static [BuiltinSignatureDescriptor]) -> BuiltinDescriptor {
    BuiltinDescriptor {
        signatures,
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    }
}
const TRANSFORM: Transformation = Transformation {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    sections: &[BuiltinDocumentationSection {
        heading: "Behavior",
        paragraphs: &[BEHAVIOR],
    }],
    implementation: &[BuiltinDocumentationLink {
        label: "Table joins",
        target: BuiltinDocumentationLinkTarget::Source(SOURCE),
    }],
    infer,
};
const SOURCE:&str="https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/joins.rs";
const BEHAVIOR:&str="Keys selects matching variables. Use LeftKeys and RightKeys for different names. LeftVariables and RightVariables select output columns. Repeated keys produce all matching pairs.";
const INNER_PROGRAM:&str="A=table([1;2;2],'VariableNames',{'K'}); B=table([2;3],'VariableNames',{'K'}); [T,L,R]=innerjoin(A,B);";
pub(super) const INNER: BuiltinCatalogEntry = TRANSFORM.entry(
    "innerjoin",
    &descriptor(&[BuiltinSignatureDescriptor {
        label: "[T,ileft,iright] = innerjoin(Tleft,Tright,options)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }]),
    "Return every pair of rows with matching keys.",
    &[BuiltinExample {
        id: "keys",
        title: "Match repeated keys",
        program: INNER_PROGRAM,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(height(T)==2 && L(2)==3 && R(2)==1);",
        },
    }],
);

const OUTER_SUMMARY: &str = "Keep unmatched rows from both tables. Type selects full, left or right joins. MergeKeys combines each key pair into one variable.";
const OUTER_PROGRAM:&str="A=table([1;2;2],'VariableNames',{'K'}); B=table([2;3],'VariableNames',{'K'}); [T,L,R]=outerjoin(A,B);";
pub(super) const OUTER: BuiltinCatalogEntry = TRANSFORM.entry(
    "outerjoin",
    &descriptor(&[BuiltinSignatureDescriptor {
        label: "[T,ileft,iright] = outerjoin(Tleft,Tright,options)",
        inputs: INPUTS,
        outputs: OUTPUTS,
    }]),
    OUTER_SUMMARY,
    &[BuiltinExample {
        id: "keys",
        title: "Match repeated keys",
        program: OUTER_PROGRAM,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(height(T)==4 && L(3)==3 && R(3)==1);",
        },
    }],
);
