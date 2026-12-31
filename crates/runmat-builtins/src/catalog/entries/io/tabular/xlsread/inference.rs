use crate::{catalog::inference::argument_error, BuiltinCatalogEntry};
use runmat_types::*;

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut numeric = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    );
    numeric.layout = LayoutFact::ColumnMajor;
    numeric.contiguity = ContiguityFact::Contiguous;
    numeric.view = ViewFact::Materialized;
    numeric.residency = ResidencyFact::Host;
    let cells = |element| {
        ValueFact::proven(
            ValueKindFact::Cell(CellFact {
                element: Box::new(element),
                elements: Vec::new(),
                elements_complete: false,
            }),
            ShapeFact::from(vec![None, None]),
            StorageFact::Dense,
        )
    };
    let text = cells(ValueFact::proven(
        ValueKindFact::Character,
        ShapeFact::from(vec![None, None]),
        StorageFact::Dense,
    ));
    let raw = cells(ValueFact::unknown(DynamicReason::RuntimeValue));
    let mut contract = CallContract::fixed(vec![numeric, text, raw]);
    contract.effects = entry.contract.effect_set();
    contract.capabilities = entry.contract.capability_set();
    let mut result = infer_call(&contract, request);
    let argc = request.arguments.len();
    if !entry.descriptor.accepts_input_count(argc) {
        result.diagnostics.push(argument_error(
            "RM-CATALOG-XLSREAD-ARITY",
            "xlsread accepts filename and at most three selectors",
            0,
        ));
    }
    filename(
        request,
        &mut result.diagnostics,
        "RM-CATALOG-XLSREAD-FILENAME",
    );
    if let Some(selectors) = super::xlsread_selectors(argc) {
        for (offset, selector) in selectors.iter().enumerate() {
            let index = offset + 1;
            let value = &request.arguments[index];
            let text = request.literals.literal_string_at(index);
            let scalar_text = super::super::super::repl_fs::text_input::scalar(value);
            let numeric = matches!(
                value.kind,
                ValueKindFact::Numeric(NumericFact {
                    domain: NumericDomain::Real,
                    ..
                })
            );
            let elements = value.shape.element_count();
            use super::XlsReadSelector::*;
            let valid = match selector {
                SheetOrRange | Sheet => scalar_text || (numeric && elements.is_none_or(|n| n == 1)),
                Range => scalar_text || (numeric && elements.is_none_or(|n| matches!(n, 2 | 4))),
                Mode => {
                    scalar_text
                        && text
                            .as_deref()
                            .is_none_or(super::XlsReadSelector::basic_mode)
                }
            };
            if !valid || text.is_some_and(|v| v.trim().is_empty()) {
                let (code, message) = match selector {
                    Mode => ("RM-CATALOG-XLSREAD-MODE", "fourth input must be '-basic'"),
                    Range => (
                        "RM-CATALOG-XLSREAD-RANGE",
                        "expected an A1 range or a two- or four-element numeric range",
                    ),
                    SheetOrRange | Sheet => (
                        "RM-CATALOG-XLSREAD-SHEET",
                        "expected scalar text or a numeric worksheet index",
                    ),
                };
                result
                    .diagnostics
                    .push(argument_error(code, message, index));
            }
        }
    }
    result
}

pub(super) fn filename(
    request: &CallRequest,
    diagnostics: &mut Vec<InferenceDiagnostic>,
    code: &'static str,
) {
    if request
        .arguments
        .first()
        .is_some_and(|value| !super::super::super::repl_fs::text_input::scalar(value))
        || request
            .literals
            .literal_string_at(0)
            .is_some_and(|text| text.trim().is_empty())
    {
        diagnostics.push(argument_error(
            code,
            "filename must be nonempty scalar text",
            0,
        ));
    }
}

pub(super) fn metadata_inputs(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
) -> Vec<InferenceDiagnostic> {
    let mut diagnostics = Vec::new();
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-TEXT-IO-INPUT",
            "expected one workbook filename",
            0,
        ));
    }
    filename(request, &mut diagnostics, "RM-TEXT-IO-INPUT");
    diagnostics
}
