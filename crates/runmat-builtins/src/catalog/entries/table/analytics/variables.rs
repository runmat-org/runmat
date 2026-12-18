use crate::catalog::inference::{argument_error, finish_fixed};
use crate::*;
use runmat_types::{
    standard, CallInference, CallRequest, ObjectFact, ShapeFact, StorageFact, ValueFact,
    ValueKindFact,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariableEdit {
    Remove,
    Rename,
    Move,
    Add,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VariableOption {
    Before,
    After,
    Names,
}

#[derive(Debug, Default)]
pub struct VariableLayout {
    pub data: usize,
    pub location: Option<(VariableOption, usize)>,
    pub names: Option<usize>,
}

impl VariableEdit {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Remove => "removevars",
            Self::Rename => "renamevars",
            Self::Move => "movevars",
            Self::Add => "addvars",
        }
    }

    /// Indices are relative to the arguments following the input table.
    /// Unknown option literals defer selection until execution.
    pub fn bind(
        self,
        count: usize,
        mut text: impl FnMut(usize) -> Option<String>,
    ) -> Result<VariableLayout, &'static str> {
        let mut layout = VariableLayout::default();
        match self {
            Self::Remove if count == 1 => return Ok(layout),
            Self::Rename if count == 2 => {
                layout.names = Some(1);
                return Ok(layout);
            }
            Self::Move if count == 1 || count == 3 => {}
            Self::Add if count >= 1 => {}
            _ => return Err("wrong number of inputs"),
        }
        let mut i = 1;
        while i < count {
            let Some(key) = text(i) else {
                if self == Self::Add && layout.location.is_none() && layout.names.is_none() {
                    i += 1;
                    continue;
                }
                return Err("expected an option name");
            };
            let option = match key.to_ascii_lowercase().as_str() {
                "before" => VariableOption::Before,
                "after" => VariableOption::After,
                "newvariablenames" if self == Self::Add => VariableOption::Names,
                _ if self == Self::Add && layout.location.is_none() && layout.names.is_none() => {
                    i += 1;
                    continue;
                }
                _ => return Err("unknown variable option"),
            };
            if i + 1 == count {
                return Err("missing option value");
            }
            match option {
                VariableOption::Names if layout.names.is_none() => layout.names = Some(i + 1),
                VariableOption::Before | VariableOption::After if layout.location.is_none() => {
                    layout.location = Some((option, i + 1))
                }
                _ => return Err("duplicate or conflicting variable options"),
            }
            i += 2;
        }
        layout.data = count
            - 2 * (usize::from(layout.location.is_some()) + usize::from(layout.names.is_some()));
        Ok(layout)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let edit = match entry.identity.name {
        "removevars" => VariableEdit::Remove,
        "renamevars" => VariableEdit::Rename,
        "movevars" => VariableEdit::Move,
        _ => VariableEdit::Add,
    };
    let mut diagnostics = Vec::new();
    let count = request.arguments.len().saturating_sub(1);
    let mut deferred = false;
    let layout = edit.bind(count, |i| {
        let value = request.literals.literal_string_at(i + 1);
        deferred |= value.is_none();
        value
    });
    if let Err(message) = layout {
        if !deferred {
            diagnostics.push(argument_error("RM-TABLE-EDIT-INPUT", message, 0));
        }
    }
    let mut class = None;
    if let Some(input) = request.arguments.first() {
        match &input.kind {
            ValueKindFact::Unknown => {}
            ValueKindFact::Object(o)
                if o.runtime_class.as_ref().is_none_or(|c| {
                    c == &standard::TABLE.owned() || c == &standard::TIMETABLE.owned()
                }) =>
            {
                class = o.runtime_class.clone()
            }
            _ => diagnostics.push(argument_error(
                "RM-TABLE-EDIT-TYPE",
                "expected a table or timetable",
                0,
            )),
        }
    }
    let result = ValueFact::proven(
        ValueKindFact::Object(ObjectFact {
            class: None,
            runtime_class: class,
            properties: Default::default(),
            properties_complete: false,
            handle_semantics: Some(false),
        }),
        ShapeFact::Scalar,
        StorageFact::Opaque,
    );
    finish_fixed(entry, request, result, diagnostics)
}
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const TABLE_INPUT: BuiltinParamDescriptor = param("T", "Input table or timetable.");
const VARS: BuiltinParamDescriptor = param(
    "vars",
    "Variables selected by name, index, logical vector, or type.",
);
const NAMES: BuiltinParamDescriptor = param("newNames", "One new name per selected variable.");
const LOCATION: BuiltinParamDescriptor = param("location", "Reference variable name or position.");
const RESULT: BuiltinParamDescriptor =
    param("T2", "Table or timetable with the updated variables.");
const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: &[RESULT],
    }
}
const INDEX: &[BuiltinIntegerCapabilityDescriptor] = &[BuiltinIntegerCapabilityDescriptor {
    form: "T2 = f(T, integerSelector, ___)",
    inputs: &[BuiltinIntegerInputCapability {
        name: "variable positions",
        classes: &ALL_INTEGER_CLASSES,
        availability: BuiltinIntegerInputAvailability::Documented,
        scalar_double: BuiltinIntegerScalarDoubleRule::Allowed,
        notes: "Variable positions are exact one-based indices.",
    }],
    computation_domain: BuiltinIntegerComputationDomain::Structural,
    output_class: BuiltinIntegerOutputClassRule::FunctionSpecific,
    overflow: BuiltinIntegerOverflowRule::Error,
    backend: BuiltinIntegerBackendRule::HostOnly,
    overload: BuiltinIntegerOverloadKind::StructuralParameter,
    notes: "Integer variables keep their class and values.",
}];

const BEHAVIOR: &str = "The output keeps the original rows, row labels or times, and variable types. Variable units and descriptions follow their columns. Names must be unique.";

const SOURCE: &str = "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/table/builtins/variables.rs";

const ADD_SUMMARY: &str = "Insert variables with matching row counts. Use NewVariableNames to supply names and Before or After to set the position.";

const fn entry(
    edit: VariableEdit,
    descriptor: &'static BuiltinDescriptor,
    summary: &'static str,
    examples: &'static [BuiltinExample],
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name: edit.name() },
        category: "table",
        documentation: BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some(edit.name()),
            slug: Some(edit.name()),
            summary,
            description: summary,
            keywords: &["table", "timetable", "variables"],
            related: &["table"],
            sections: &[BuiltinDocumentationSection {
                heading: "Behavior",
                paragraphs: &[BEHAVIOR],
            }],
            examples,
            example_exemption: None,
            faqs: &[],
            links: &[],
            media: &[],
            evidence: BuiltinDocumentationEvidence {
                implementation: &[BuiltinDocumentationLink {
                    label: "Variable editing",
                    target: BuiltinDocumentationLinkTarget::Source(SOURCE),
                }],
                verification: &[BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Variable order and metadata",
                    location: "crates/runmat-runtime/src/builtins/table/tests.rs",
                }],
                notes: &["The examples check values and variable order."],
            },
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Partial),
        },
        descriptor,

        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                infer as fn(&CallRequest, &BuiltinCatalogEntry) -> CallInference,
            )),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: BuiltinPurity::Pure,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: &[
                runmat_types::EffectKind::MaySuspend,
                runmat_types::EffectKind::MayThrow,
            ],
            capabilities: &[],
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Forbidden,
            residency: BuiltinResidencyPolicy::GatherToHost,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::Unsupported,
        },
        link: BuiltinLinkContract {
            reachability: BuiltinReachability::Always,
            policy: BuiltinLinkPolicy::PortableRuntime,
            execution_stack: runmat_types::ExecutionStackRequirement::Any,
            artifact_dependencies: &[],
        },
        bindings: &REQUIRED_DEFAULT_BINDING,
        extensions: &[],
        integer_capabilities: INDEX,
        integer_audit: None,
        suppress_auto_output: false,
    }
}

const BEFORE: BuiltinParamDescriptor = param("Before", "Insert before the reference variable.");
const AFTER: BuiltinParamDescriptor = param("After", "Insert after the reference variable.");
const VAR1: BuiltinParamDescriptor = param("var1", "First additional variable.");
const REST: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..param("rest", "Additional variables and name-value pairs.")
};
pub(super) const REMOVE: BuiltinCatalogEntry = entry(
    VariableEdit::Remove,
    &BuiltinDescriptor {
        signatures: &[signature("T2 = removevars(T,vars)", &[TABLE_INPUT, VARS])],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    },
    "Remove selected variables from a table or timetable.",
    &[BuiltinExample {
        id: "edit",
        title: "Edit a two-column table",
        program: "T=table([1;2],[3;4],'VariableNames',{'A','B'}); R=removevars(T,'A');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(width(R)==1 && R.B(1)==3);",
        },
    }],
);
pub(super) const RENAME: BuiltinCatalogEntry = entry(
    VariableEdit::Rename,
    &BuiltinDescriptor {
        signatures: &[signature(
            "T2 = renamevars(T,vars,newNames)",
            &[TABLE_INPUT, VARS, NAMES],
        )],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    },
    "Rename selected variables in selection order.",
    &[BuiltinExample {
        id: "edit",
        title: "Edit a two-column table",
        program: "T=table([1;2],[3;4],'VariableNames',{'A','B'}); R=renamevars(T,'A','X');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(R.X(1)==1 && T.A(1)==1);",
        },
    }],
);
pub(super) const MOVE: BuiltinCatalogEntry = entry(
    VariableEdit::Move,
    &BuiltinDescriptor {
        signatures: &[
            signature("T2 = movevars(T,vars)", &[TABLE_INPUT, VARS]),
            signature(
                "T2 = movevars(T,vars,Before,location)",
                &[TABLE_INPUT, VARS, BEFORE, LOCATION],
            ),
            signature(
                "T2 = movevars(T,vars,After,location)",
                &[TABLE_INPUT, VARS, AFTER, LOCATION],
            ),
        ],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    },
    "Move variables to the end or place them before or after a reference variable.",
    &[BuiltinExample {
        id: "edit",
        title: "Edit a two-column table",
        program: "T=table([1;2],[3;4],'VariableNames',{'A','B'}); R=movevars(T,'B','Before','A');",
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(strcmp(R.Properties.VariableNames{1},'B'));",
        },
    }],
);
const ADD_PROGRAM: &str =
    "T=table([1;2],[3;4],'VariableNames',{'A','B'}); R=addvars(T,[5;6],'NewVariableNames','C');";
pub(super) const ADD: BuiltinCatalogEntry = entry(
    VariableEdit::Add,
    &BuiltinDescriptor {
        signatures: &[signature(
            "T2 = addvars(T,var1,rest)",
            &[TABLE_INPUT, VAR1, REST],
        )],
        output_mode: BuiltinOutputMode::Fixed,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &super::super::shared::TABLE_ERRORS,
    },
    ADD_SUMMARY,
    &[BuiltinExample {
        id: "edit",
        title: "Edit a two-column table",
        program: ADD_PROGRAM,
        display_output: None,
        compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::Portable,
        fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Assertions {
            source: "assert(width(R)==3 && R.C(2)==6);",
        },
    }],
);
