use crate::{
    DynamicReason, FactInference, InferenceDiagnostic, LiteralValue, NumericClass, NumericDomain,
    NumericFact, ShapeFact, StorageFact, StructFact, ValueFact, ValueKindFact,
};
use std::collections::BTreeMap;

/// Source-known scalar arithmetic using the host's represented precision rules.
/// Unsupported classes/operations and non-finite results retain no exact value.
pub fn infer_binary_literal(
    operator: crate::OperatorKind,
    left: &LiteralValue,
    right: &LiteralValue,
) -> LiteralValue {
    let left_fact = infer_literal(left).fact;
    let right_fact = infer_literal(right).fact;
    if !left_fact.is_scalar() || !right_fact.is_scalar() {
        return LiteralValue::Unknown;
    }
    let operator = match operator {
        crate::OperatorKind::Mrdivide => crate::OperatorKind::ElementwiseDivide,
        crate::OperatorKind::Mldivide => crate::OperatorKind::ElementwiseLeftDivide,
        other => other,
    };
    let Some(recipe) = crate::RealFloatingRecipe::for_facts(operator, &left_fact, &right_fact)
    else {
        return LiteralValue::Unknown;
    };
    let Some((left, right)) = crate::LiteralContext::numeric_from_literal(left)
        .zip(crate::LiteralContext::numeric_from_literal(right))
        .filter(|(left, right)| left.is_finite() && right.is_finite())
    else {
        return LiteralValue::Unknown;
    };
    recipe
        .evaluate(left, right)
        .filter(|value| value.is_finite())
        .map_or(LiteralValue::Unknown, |value| LiteralValue::Real {
            text: value.to_string(),
            class: recipe.result_class(),
        })
}

pub fn infer_unary_literal(operator: crate::OperatorKind, operand: &LiteralValue) -> LiteralValue {
    match (operator, operand) {
        (crate::OperatorKind::UnaryPlus, _) => unary_plus_literal(operand),
        (crate::OperatorKind::UnaryMinus, LiteralValue::Number(value)) if value.is_finite() => {
            LiteralValue::Number(-value)
        }
        (crate::OperatorKind::UnaryMinus, LiteralValue::Real { class, .. })
            if matches!(class, NumericClass::Double | NumericClass::Single) =>
        {
            crate::LiteralContext::numeric_from_literal(operand)
                .filter(|value| value.is_finite())
                .map_or(LiteralValue::Unknown, |value| LiteralValue::Real {
                    text: (-value).to_string(),
                    class: *class,
                })
        }
        _ => LiteralValue::Unknown,
    }
}

fn unary_plus_literal(operand: &LiteralValue) -> LiteralValue {
    match operand {
        LiteralValue::Bool(value) => LiteralValue::Number(f64::from(u8::from(*value))),
        LiteralValue::Number(_)
        | LiteralValue::Real { .. }
        | LiteralValue::Integer { .. }
        | LiteralValue::Complex { .. }
        | LiteralValue::Symbolic(_)
        | LiteralValue::Empty => operand.clone(),
        LiteralValue::Vector(values) => {
            let values: Vec<_> = values.iter().map(unary_plus_literal).collect();
            if values
                .iter()
                .any(|value| matches!(value, LiteralValue::Unknown))
            {
                LiteralValue::Unknown
            } else {
                LiteralValue::Vector(values)
            }
        }
        LiteralValue::Matrix(rows) => {
            let rows: Vec<Vec<_>> = rows
                .iter()
                .map(|row| row.iter().map(unary_plus_literal).collect())
                .collect();
            if rows
                .iter()
                .flatten()
                .any(|value| matches!(value, LiteralValue::Unknown))
            {
                LiteralValue::Unknown
            } else {
                LiteralValue::Matrix(rows)
            }
        }
        // Unary plus converts character code units to double. The literal
        // schema has no numeric row-text form; preserve the separately inferred
        // numeric shape/class and leave its exact element values unknown.
        LiteralValue::Character(_)
        | LiteralValue::String(_)
        | LiteralValue::Keyword(_)
        | LiteralValue::Unknown => LiteralValue::Unknown,
    }
}

pub fn infer_literal(literal: &LiteralValue) -> FactInference {
    let fact = match literal {
        LiteralValue::Number(_) => numeric_scalar(NumericClass::Double, NumericDomain::Real),
        LiteralValue::Real { class, .. } => numeric_scalar(*class, NumericDomain::Real),
        LiteralValue::Integer { class, .. } => numeric_scalar(*class, NumericDomain::Real),
        LiteralValue::Complex { class, .. } => numeric_scalar(*class, NumericDomain::Complex),
        LiteralValue::Bool(_) => ValueFact::scalar(ValueKindFact::Logical),
        LiteralValue::Character(value) => ValueFact::proven(
            ValueKindFact::Character,
            ShapeFact::from(match value.encode_utf16().count() {
                0 => vec![Some(0), Some(0)],
                count => vec![Some(1), Some(count)],
            }),
            StorageFact::Dense,
        ),
        LiteralValue::String(_) | LiteralValue::Keyword(_) => {
            ValueFact::scalar(ValueKindFact::String)
        }
        LiteralValue::Symbolic(_) => ValueFact::scalar(ValueKindFact::Symbolic),
        LiteralValue::Empty => ValueFact::proven(
            ValueKindFact::Numeric(NumericFact {
                class: NumericClass::Double,
                domain: NumericDomain::Real,
            }),
            ShapeFact::from(vec![Some(0), Some(0)]),
            StorageFact::Dense,
        ),
        LiteralValue::Unknown => ValueFact::unknown(DynamicReason::RuntimeValue),
        LiteralValue::Vector(values) => return infer_vector(values),
        LiteralValue::Matrix(rows) => return infer_matrix(rows),
    };
    FactInference::exact(fact)
}

fn infer_vector(values: &[LiteralValue]) -> FactInference {
    let inferred = values.iter().map(infer_literal).collect::<Vec<_>>();
    let diagnostics = inferred
        .iter()
        .flat_map(|value| value.diagnostics.clone())
        .collect();
    let facts = inferred
        .into_iter()
        .map(|value| value.fact)
        .collect::<Vec<_>>();
    let kind = homogeneous_kind(&facts);
    // A literal vector is an array value/context token, never an implicit
    // cell. Heterogeneous or partially unknown element categories retain the
    // proven vector shape while widening only the kind.
    let fact = ValueFact::proven(
        kind,
        ShapeFact::from(vec![Some(1), Some(values.len())]),
        StorageFact::Dense,
    );
    FactInference { fact, diagnostics }
}

fn infer_matrix(rows: &[Vec<LiteralValue>]) -> FactInference {
    let columns = rows.first().map(Vec::len).unwrap_or(0);
    if rows.iter().any(|row| row.len() != columns) {
        return FactInference {
            fact: ValueFact::unknown(DynamicReason::ConflictingControlFlow),
            diagnostics: vec![InferenceDiagnostic::error(
                "RM-TYPE-LITERAL-MATRIX",
                "matrix literal rows must have equal widths",
            )],
        };
    }
    let facts = rows
        .iter()
        .flatten()
        .map(|literal| infer_literal(literal).fact)
        .collect::<Vec<_>>();
    FactInference::exact(ValueFact::proven(
        homogeneous_kind(&facts),
        ShapeFact::from(vec![Some(rows.len()), Some(columns)]),
        StorageFact::Dense,
    ))
}

fn homogeneous_kind(facts: &[ValueFact]) -> ValueKindFact {
    let Some(first) = facts.first() else {
        return ValueKindFact::Numeric(NumericFact {
            class: NumericClass::Double,
            domain: NumericDomain::Real,
        });
    };
    if facts.iter().all(|fact| fact.kind == first.kind) {
        first.kind.clone()
    } else {
        ValueKindFact::Unknown
    }
}

fn numeric_scalar(class: NumericClass, domain: NumericDomain) -> ValueFact {
    ValueFact::scalar(ValueKindFact::Numeric(NumericFact { class, domain }))
}

pub fn infer_struct_literal(fields: BTreeMap<String, ValueFact>) -> FactInference {
    FactInference::exact(ValueFact::scalar(ValueKindFact::Struct(
        StructFact::scalar(fields, true),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{LiteralContext, OperatorKind};

    #[test]
    fn unary_plus_literals_agree_with_numeric_logical_and_character_facts() {
        for (input, expected) in [
            (LiteralValue::Bool(true), LiteralValue::Number(1.0)),
            (LiteralValue::Bool(false), LiteralValue::Number(0.0)),
            (
                LiteralValue::Vector(vec![LiteralValue::Bool(true), LiteralValue::Bool(false)]),
                LiteralValue::Vector(vec![LiteralValue::Number(1.0), LiteralValue::Number(0.0)]),
            ),
        ] {
            let output = infer_unary_literal(OperatorKind::UnaryPlus, &input);
            assert_eq!(output, expected);
            assert_eq!(
                infer_literal(&output).fact.numeric().unwrap().class,
                NumericClass::Double
            );
        }
        for input in [
            LiteralValue::Character("AZ".into()),
            LiteralValue::String("AZ".into()),
        ] {
            assert_eq!(
                infer_unary_literal(OperatorKind::UnaryPlus, &input),
                LiteralValue::Unknown
            );
        }
        let integer = LiteralValue::Integer {
            text: "9007199254740993".into(),
            class: NumericClass::Int64,
        };
        assert_eq!(
            infer_unary_literal(OperatorKind::UnaryPlus, &integer),
            integer
        );
    }

    #[test]
    fn scalar_literal_arithmetic_preserves_represented_precision_and_unknown_boundaries() {
        let difference = infer_binary_literal(
            OperatorKind::Subtract,
            &LiteralValue::Number(50.0),
            &LiteralValue::Number(1.0),
        );
        assert_eq!(
            LiteralContext::numeric_from_literal(&difference),
            Some(49.0)
        );
        let single = LiteralValue::Real {
            text: "16777216".into(),
            class: NumericClass::Single,
        };
        let rounded = infer_binary_literal(OperatorKind::Add, &single, &LiteralValue::Number(1.0));
        assert!(matches!(
            rounded,
            LiteralValue::Real {
                class: NumericClass::Single,
                ..
            }
        ));
        assert_eq!(
            LiteralContext::numeric_from_literal(&rounded),
            Some(16777216.0)
        );
        let next = infer_binary_literal(
            OperatorKind::Subtract,
            &rounded,
            &LiteralValue::Number(16777216.0),
        );
        assert_eq!(LiteralContext::numeric_from_literal(&next), Some(0.0));
        for left in [
            LiteralValue::Unknown,
            LiteralValue::Integer {
                text: "18446744073709551615".into(),
                class: NumericClass::UInt64,
            },
        ] {
            assert_eq!(
                infer_binary_literal(OperatorKind::Subtract, &left, &LiteralValue::Number(1.0)),
                LiteralValue::Unknown
            );
        }
        assert_eq!(
            infer_binary_literal(
                OperatorKind::Mrdivide,
                &LiteralValue::Number(1.0),
                &LiteralValue::Number(0.0)
            ),
            LiteralValue::Unknown
        );
        let negative = infer_unary_literal(OperatorKind::UnaryMinus, &single);
        assert!(matches!(
            negative,
            LiteralValue::Real {
                class: NumericClass::Single,
                ..
            }
        ));
        assert_eq!(
            LiteralContext::numeric_from_literal(&negative),
            Some(-16777216.0)
        );
        assert_eq!(
            infer_unary_literal(
                OperatorKind::UnaryMinus,
                &LiteralValue::Integer {
                    text: "18446744073709551615".into(),
                    class: NumericClass::UInt64
                }
            ),
            LiteralValue::Unknown
        );
    }
}
