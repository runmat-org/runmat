use super::facts::*;
use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum RecordMode {
    Elements,
    Rows,
    Unknown,
}
#[derive(Clone, Copy)]
pub(super) enum ElementShape {
    PreserveVector,
    BothRow,
}
#[derive(Clone, Copy)]
pub(super) enum ResultClass {
    CommonText(&'static str),
    Common,
    Left,
}

#[derive(Default, Clone, Copy)]
pub struct BinarySetOptions {
    pub rows: bool,
    pub stable: Option<bool>,
    pub legacy: bool,
}
pub enum BinarySetError {
    Order,
    Legacy,
    Unknown,
}
impl BinarySetOptions {
    pub fn push(&mut self, text: &str) -> Result<(), BinarySetError> {
        match text.trim().to_ascii_lowercase().as_str() {
            "rows" => self.rows = true,
            "legacy" => self.legacy = true,
            "r2012a" => return Err(BinarySetError::Legacy),
            word @ ("stable" | "sorted") => {
                let stable = word == "stable";
                if self.stable.is_some_and(|prev| prev != stable) {
                    return Err(BinarySetError::Order);
                }
                self.stable = Some(stable);
            }
            _ => return Err(BinarySetError::Unknown),
        }
        if self.legacy && self.stable.is_some() {
            return Err(BinarySetError::Legacy);
        }
        Ok(())
    }
}
pub(super) fn binary_options(
    request: &CallRequest,
    diagnostics: &mut Vec<InferenceDiagnostic>,
) -> (RecordMode, bool) {
    let mut flags = BinarySetOptions::default();
    let mut dynamic = false;
    for i in 2..request.arguments.len() {
        let Some(word) = text_option(request, i, diagnostics) else {
            dynamic = true;
            continue;
        };
        if let Err(e) = flags.push(&word) {
            let (code, msg) = match e {
                BinarySetError::Order => ("RM-SET-ORDER", "conflicting sorted/stable options"),
                BinarySetError::Legacy => ("RM-SET-OPTION", "invalid legacy option combination"),
                BinarySetError::Unknown => ("RM-SET-OPTION", "unsupported set option"),
            };
            diagnostics.push(argument_error(code, msg, i));
        }
    }
    (
        if flags.rows {
            RecordMode::Rows
        } else if dynamic {
            RecordMode::Unknown
        } else {
            RecordMode::Elements
        },
        flags.legacy,
    )
}

pub(super) fn output_shape(
    a: &ValueFact,
    b: Option<&ValueFact>,
    rows: RecordMode,
    policy: ElementShape,
) -> ShapeFact {
    match rows {
        RecordMode::Rows => ShapeFact::from(vec![
            if dimension(&a.shape, 0) == Some(0)
                && b.is_none_or(|b| dimension(&b.shape, 0) == Some(0))
            {
                Some(0)
            } else {
                None
            },
            dimension(&a.shape, 1),
        ]),
        RecordMode::Unknown => ShapeFact::Unknown,
        RecordMode::Elements => {
            let empty = a.shape.element_count() == Some(0)
                && b.is_none_or(|b| b.shape.element_count() == Some(0));
            let length = if empty { Some(0) } else { None };
            let row = match policy {
                ElementShape::PreserveVector => is_row(&a.shape),
                ElementShape::BothRow => match (is_row(&a.shape), b.and_then(|b| is_row(&b.shape)))
                {
                    (Some(a), Some(b)) => Some(a && b),
                    (Some(false), _) | (_, Some(false)) => Some(false),
                    _ => None,
                },
            };
            match row {
                Some(true) => ShapeFact::from(vec![Some(1), length]),
                Some(false) => column(length),
                None => ShapeFact::Unknown,
            }
        }
    }
}
fn is_row(shape: &ShapeFact) -> Option<bool> {
    match shape {
        ShapeFact::Scalar => Some(true),
        ShapeFact::Shaped { dims } => {
            if dims.len() == 1 {
                return Some(true);
            }
            match dimension(shape, 0) {
                Some(1) if dims.iter().skip(2).all(|d| *d == DimensionFact::Known(1)) => Some(true),
                Some(rows) if rows != 1 => Some(false),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Same-class outputs are proven without conflating logical and numeric values.
/// Mixed-class normalization stays runtime-owned unless its exact result is known.
pub(super) fn binary_kind(a: &ValueFact, b: &ValueFact) -> ValueKindFact {
    match (&a.kind, &b.kind) {
        (ValueKindFact::Numeric(a), ValueKindFact::Numeric(b)) if a == b => {
            ValueKindFact::Numeric(*a)
        }
        (ValueKindFact::Character, ValueKindFact::Character) => ValueKindFact::Character,
        (ValueKindFact::String, ValueKindFact::String) => ValueKindFact::String,
        (ValueKindFact::Logical, ValueKindFact::Logical) => ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        }),
        (ValueKindFact::Numeric(a), ValueKindFact::Numeric(b)) if a.domain == b.domain => {
            if a.class == NumericClass::Double && b.class.integer_class().is_some() {
                ValueKindFact::Numeric(*b)
            } else if b.class == NumericClass::Double && a.class.integer_class().is_some() {
                ValueKindFact::Numeric(*a)
            } else if a.class == NumericClass::Double && b.class == NumericClass::Single {
                ValueKindFact::Numeric(*b)
            } else if b.class == NumericClass::Double && a.class == NumericClass::Single {
                ValueKindFact::Numeric(*a)
            } else {
                ValueKindFact::Unknown
            }
        }
        _ => ValueKindFact::Unknown,
    }
}
pub(super) fn finish_binary(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    (rows, legacy): (RecordMode, bool),
    shape: ElementShape,
    class: ResultClass,
    outputs: usize,
    mut diagnostics: Vec<InferenceDiagnostic>,
) -> CallInference {
    count(request, 2, &mut diagnostics);
    let a = argument(request, 0);
    let b = argument(request, 1);
    let cell_text = matches!(class, ResultClass::Left | ResultClass::CommonText(_))
        && (matches!(a.kind, ValueKindFact::Cell(_)) || matches!(b.kind, ValueKindFact::Cell(_)));
    if cell_text {
        for (index, v) in [&a, &b].into_iter().enumerate() {
            let valid = match &v.kind {
                ValueKindFact::Cell(c) => {
                    matches!(
                        c.element.kind,
                        ValueKindFact::Character | ValueKindFact::Unknown
                    ) && c.elements.iter().all(|e| {
                        matches!(e.kind, ValueKindFact::Character | ValueKindFact::Unknown)
                    })
                }
                ValueKindFact::Character if matches!(class, ResultClass::CommonText(_)) => true,
                ValueKindFact::String | ValueKindFact::Unknown => true,
                _ => false,
            };
            if !valid || rows == RecordMode::Rows {
                diagnostics.push(argument_error(
                    if let ResultClass::CommonText(code) = class {
                        code
                    } else {
                        "RM-SETDIFF-CELL"
                    },
                    "expected character vectors in cells or string arrays without rows",
                    index,
                ));
            }
        }
    } else {
        accepted_data(&a, true, false, &mut diagnostics, 0);
        accepted_data(&b, true, false, &mut diagnostics, 1);
    }
    if rows == RecordMode::Rows {
        row_compatibility(&a, &b, &mut diagnostics);
    }
    let residency = first_resident(&a, &b);
    let mut values = ValueFact::proven(
        match class {
            ResultClass::Left | ResultClass::CommonText(_) if cell_text => match (&a.kind, &b.kind)
            {
                (ValueKindFact::Cell(c), ValueKindFact::Cell(_) | ValueKindFact::Character)
                | (ValueKindFact::Character, ValueKindFact::Cell(c)) => {
                    ValueKindFact::Cell(CellFact {
                        element: c.element.clone(),
                        elements: vec![],
                        elements_complete: false,
                    })
                }
                (ValueKindFact::String, _) | (_, ValueKindFact::String) => ValueKindFact::String,
                _ => ValueKindFact::Unknown,
            },
            ResultClass::Common | ResultClass::CommonText(_) => binary_kind(&a, &b),
            ResultClass::Left => a.kind.clone(),
        },
        output_shape(&a, Some(&b), rows, shape),
        StorageFact::Dense,
    );
    values.residency = residency.clone();
    let index_shape = match rows {
        RecordMode::Unknown => ShapeFact::Unknown,
        RecordMode::Elements if legacy => match is_row(&values.shape) {
            Some(true) => ShapeFact::from(vec![Some(1), None]),
            Some(false) => column(None),
            None => ShapeFact::Unknown,
        },
        _ => column(None),
    };
    let mut result = vec![values];
    result.extend((1..outputs).map(|_| index(index_shape.clone(), residency.clone())));
    finish_fixed_outputs(entry, request, result, diagnostics)
}
