//! Shared argument layout for selected-host list dialogs.
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, LiteralContext, LiteralValue, NumericClass,
    NumericDomain, NumericFact, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum ListDialogOption {
    ListString,
    PromptString,
    SelectionMode,
    ListSize,
    InitialValue,
    Name,
    OkString,
    CancelString,
}

use ListDialogOption::*;
const OPTIONS: &[(ListDialogOption, &str)] = &[
    (ListString, "ListString"),
    (PromptString, "PromptString"),
    (SelectionMode, "SelectionMode"),
    (ListSize, "ListSize"),
    (InitialValue, "InitialValue"),
    (Name, "Name"),
    (OkString, "OKString"),
    (CancelString, "CancelString"),
];

const DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[BuiltinSignatureDescriptor {
        label: "[indx, tf] = listdlg('ListString', items, Name, Value, ...)",
        inputs: &[
            BuiltinParamDescriptor::option_name("name", "Option name. Supply ListString in any position."),
            BuiltinParamDescriptor::option_value("value"),
            BuiltinParamDescriptor::options((OPTIONS.len()-1) as u8, "Set PromptString, SelectionMode, ListSize, InitialValue, Name, OKString or CancelString."),
        ],
        outputs: &[
            BuiltinParamDescriptor {
                name: "indx",
                ty: BuiltinParamType::NumericArray,
                arity: BuiltinParamArity::Required,
                default: None,
                description: "One-based indices in list order, or an empty array on cancellation.",
            },
            BuiltinParamDescriptor {
                name: "tf",
                ty: BuiltinParamType::LogicalArray,
                arity: BuiltinParamArity::Optional,
                default: None,
                description: "True when the user confirms the selection.",
            },
        ],
    }],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM-LISTDLG-ARGUMENT",
            identifier: Some("RunMat:listdlg:InvalidArgument"),
            when: "An option, value or output count is invalid.",
            message: "invalid list dialog arguments",
        },
        BuiltinErrorDescriptor {
            code: "RM-LISTDLG-UNAVAILABLE",
            identifier: Some("RunMat:host:ListDialogUnavailable"),
            when: "The selected host cannot show a list dialog.",
            message: "The active host does not provide list dialogs",
        },
        BuiltinErrorDescriptor {
            code: "RM-LISTDLG-RESPONSE",
            identifier: Some("RunMat:listdlg:InvalidHostResponse"),
            when: "The host returns duplicate, out-of-range or excess indices.",
            message: "invalid list dialog response",
        },
    ],
};

pub(super) const LISTDLG_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    identity: BuiltinCatalogIdentity { name: "listdlg" },
    descriptor: &DESCRIPTOR,
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("listdlg"),
        slug: Some("listdlg"),
        summary: "Choose one or more items from a list.",
        description: "Call `[rows, ok] = listdlg('ListString', {'North','South'})` to open a modal list. Check `ok` before indexing the original list. Cancel, Escape and closing the window return `[]` and `false`.",
        keywords: &["list","dialog","selection"],
        related: &["inputdlg","questdlg","uigetfile"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Choose the initial selection",
                paragraphs: &[
                    "By default the first item is selected and the user can choose several rows. Use `'InitialValue', [1 3]` to start with the first and third rows selected. Use `'SelectionMode', 'single'` to allow only one row.",
                    "For example, `[row, ok] = listdlg('Name','Direction','ListString',{'North','South'},'SelectionMode','single','InitialValue',2)` starts on South. Confirming that choice returns 2 and true.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Set the text and size",
                paragraphs: &[
                    "Pass a character vector, string array or cell array of character vectors as `ListString`. A newline starts another item. Use `PromptString` for instructions above the list and `Name` for the title. Set `OKString` and `CancelString` to change the button labels. The default `ListSize` is `[160 300]` in pixels, width first.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Host requirements",
                paragraphs: &["The selected session host presents the dialog. A session without a list presenter reports an error immediately. The dialog requires an unbounded workspace."],
            },
        ],
        example_exemption: Some("The examples require an interactive list dialog presenter."),
        evidence: BuiltinDocumentationEvidence {
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "List selection, cancellation and host response validation",
                location: "crates/runmat-runtime/src/builtins/io/repl_fs/file_dialog/listdlg.rs",
            }],
            ..BuiltinDocumentationEvidence::EMPTY
        },
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        maturity: BuiltinContractMaturity::Incomplete,
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        effects: &[EffectKind::UserInterface, EffectKind::HostCallback, EffectKind::MaySuspend, EffectKind::MayThrow],
        ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY.contract
    },
    integer_audit: Some(&BuiltinIntegerAuditDescriptor {
        kind: BuiltinIntegerAuditKind::NotApplicable,
        canonical_builtin: None,
        notes: "Initial selections and pixel sizes are positive integer controls. Returned row indices are double.",
    }),
    ..super::super::uigetdir::UIGETDIR_CATALOG_ENTRY
};

/// Value positions for options whose names are known. The checker leaves
/// unresolved names open until execution supplies the complete set.
#[derive(Debug)]
pub struct ListDialogForm([Option<usize>; OPTIONS.len()]);

impl ListDialogForm {
    pub fn select(
        count: usize,
        mut name: impl FnMut(usize) -> Result<Option<String>, &'static str>,
    ) -> Result<Self, (usize, &'static str)> {
        if !DESCRIPTOR.accepts_input_count(count) {
            return Err((0, "expected ListString and complete name-value pairs"));
        }
        let mut form = Self([None; OPTIONS.len()]);
        let mut unknown = false;
        for index in (0..count).step_by(2) {
            let Some(key) = name(index).map_err(|message| (index, message))? else {
                unknown = true;
                continue;
            };
            let &(option, _) = OPTIONS
                .iter()
                .find(|(_, text)| key.eq_ignore_ascii_case(text))
                .ok_or((index, "unrecognized list dialog option"))?;
            if form.0[option as usize].replace(index + 1).is_some() {
                return Err((index, "duplicate list dialog option"));
            }
        }
        if !unknown && form.value(ListString).is_none() {
            return Err((0, "ListString is required"));
        }
        Ok(form)
    }

    pub fn value(&self, option: ListDialogOption) -> Option<usize> {
        self.0[option as usize]
    }

    pub fn multiple(mode: &str) -> Option<bool> {
        if mode.eq_ignore_ascii_case("multiple") {
            Some(true)
        } else if mode.eq_ignore_ascii_case("single") {
            Some(false)
        } else {
            None
        }
    }

    pub fn positive_integer(value: f64) -> Option<u32> {
        ((1.0..=f64::from(u32::MAX)).contains(&value) && value.fract() == 0.0)
            .then_some(value as u32)
    }

    pub fn output_limit() -> usize {
        DESCRIPTOR.signatures[0].outputs.len()
    }
}

fn text(value: &ValueFact) -> bool {
    match value.kind {
        ValueKindFact::Character => crate::catalog::inference::character_row_or_empty(&value.shape),
        _ => super::text(value),
    }
}

fn lines(value: &ValueFact) -> bool {
    match &value.kind {
        ValueKindFact::String => true,
        ValueKindFact::Cell(cell) => {
            let valid = |element: &ValueFact| {
                matches!(
                    element.kind,
                    ValueKindFact::Character | ValueKindFact::Unknown
                ) && text(element)
            };
            (cell.elements_complete || valid(&cell.element)) && cell.elements.iter().all(valid)
        }
        _ => text(value),
    }
}

fn control(
    value: &ValueFact,
    literal: Option<&LiteralValue>,
    length: Option<usize>,
    upper: Option<usize>,
) -> bool {
    if !matches!(
        value.kind,
        ValueKindFact::Unknown
            | ValueKindFact::Numeric(NumericFact {
                domain: NumericDomain::Real,
                ..
            })
    ) || matches!(value.storage, StorageFact::Sparse)
        || matches!(value.residency, ResidencyFact::Device { .. })
        || value.shape.known_dims().is_some_and(|dims| {
            dims.iter().skip(2).any(|n| n.is_some_and(|n| n != 1))
                || dims
                    .iter()
                    .take(2)
                    .filter(|n| n.is_some_and(|n| n > 1))
                    .count()
                    > 1
        })
        || length
            .zip(value.shape.element_count())
            .is_some_and(|(n, actual)| n != actual)
    {
        return false;
    }
    let valid = |v: &LiteralValue| {
        LiteralContext::numeric_from_literal(v).is_none_or(|n| {
            ListDialogForm::positive_integer(n)
                .is_some_and(|v| upper.is_none_or(|limit| v as usize <= limit))
        })
    };
    match literal {
        Some(LiteralValue::Vector(values)) => values.iter().all(valid),
        Some(LiteralValue::Matrix(rows)) => rows.iter().flatten().all(valid),
        Some(v) => valid(v),
        None => true,
    }
}

fn validate(request: &CallRequest) -> Result<(), (usize, &'static str)> {
    let form = ListDialogForm::select(request.arguments.len(), |i| {
        let key = &request.arguments[i];
        if !super::text(key)
            || matches!(key.kind, ValueKindFact::Character) && key.shape.element_count() == Some(0)
        {
            return Err("option names must be text scalars");
        }
        Ok(request.literals.literal_string_at(i))
    })?;
    let single = form
        .value(SelectionMode)
        .and_then(|i| request.literals.literal_string_at(i))
        .and_then(|s| ListDialogForm::multiple(&s))
        == Some(false);
    let rows = form
        .value(ListString)
        .and_then(|i| request.literals.literal_string_at(i))
        .map(|s| s.split('\n').count());
    for &(option, key) in OPTIONS {
        let Some(i) = form.value(option) else {
            continue;
        };
        let value = &request.arguments[i];
        let literal = request.literals.literal_args.get(i);
        let valid = match option {
            ListString => {
                lines(value)
                    && !(matches!(value.kind, ValueKindFact::String | ValueKindFact::Cell(_))
                        && value.shape.element_count() == Some(0))
            }
            PromptString => lines(value),
            Name | OkString | CancelString => text(value),
            SelectionMode => {
                text(value)
                    && request
                        .literals
                        .literal_string_at(i)
                        .is_none_or(|s| ListDialogForm::multiple(&s).is_some())
            }
            ListSize => control(value, literal, Some(2), None),
            InitialValue => control(value, literal, single.then_some(1), rows),
        };
        if !valid {
            return Err((i, key));
        }
    }
    Ok(())
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let diagnostics = validate(request)
        .err()
        .into_iter()
        .map(|(index, detail)| {
            argument_error(
                "RM-LISTDLG-ARGUMENT",
                format!("listdlg: invalid arguments ({detail})"),
                index,
            )
        })
        .collect();
    finish_fixed_outputs(
        entry,
        request,
        vec![
            ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(vec![None, None]),
                StorageFact::Dense,
            ),
            ValueFact::scalar(ValueKindFact::Logical),
        ],
        diagnostics,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_types::{DynamicReason, OutputSelection, RequestedOutputCount};

    #[test]
    fn listdlg_defers_unknown_option_names_but_checks_known_controls() {
        let unknown = || ValueFact::unknown(DynamicReason::RuntimeValue);
        let mut request = CallRequest {
            arguments: vec![unknown(), unknown(), unknown(), unknown()],
            literals: LiteralContext::new(vec![
                LiteralValue::Unknown,
                LiteralValue::Unknown,
                LiteralValue::String("SelectionMode".into()),
                LiteralValue::Unknown,
            ]),
            outputs: OutputSelection::new(RequestedOutputCount::Exactly(2)),
        };
        let entry = &LISTDLG_CATALOG_ENTRY;
        let deferred = infer_catalog_call(entry, &request);
        assert!(deferred.diagnostics.is_empty());
        assert_eq!(deferred.outputs.len(), 2);
        assert_eq!(deferred.outputs[0].shape.element_count(), None);
        assert_eq!(deferred.outputs[1].kind, ValueKindFact::Logical);
        request.literals.literal_args[3] = LiteralValue::String("unrecognized".into());
        assert!(!infer_catalog_call(entry, &request).diagnostics.is_empty());
    }
}
