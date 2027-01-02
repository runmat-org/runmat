use crate::catalog::inference::{argument_error, finish_fixed_outputs};
use crate::BuiltinCatalogEntry;
use runmat_types::{
    CallInference, CallRequest, DynamicReason, LiteralValue, NumericClass, NumericDomain,
    NumericFact, ResidencyFact, ShapeFact, StorageFact, ValueFact, ValueKindFact,
};

#[derive(Clone, Copy)]
pub enum Function {
    Asin,
    Acos,
    Atan,
    Asec,
    Acsc,
    Acot,
    Arcsec,
    Arccsc,
    Arccot,
    Asech,
    Acsch,
    Acoth,
    Csch,
}

impl Function {
    /// Unknown arguments defer to execution. Real values can promote to
    /// complex results, so this returns the input domain before evaluation.
    pub fn input(
        self,
        input: &ValueFact,
    ) -> Result<Option<(NumericClass, NumericDomain)>, (&'static str, &'static str)> {
        if input.storage == StorageFact::Sparse {
            return Err((
                "RM-CATALOG-INVERSE-DEGREE-SPARSE",
                "does not accept sparse input",
            ));
        }
        match &input.kind {
            ValueKindFact::Numeric(NumericFact { class, domain }) => {
                if *domain == NumericDomain::Complex
                    && !matches!(class, NumericClass::Single | NumericClass::Double)
                {
                    return Err((
                        "RM-CATALOG-INVERSE-DEGREE-COMPLEX-INTEGER",
                        "does not accept complex integer input",
                    ));
                }
                Ok(Some((
                    if *class == NumericClass::Single {
                        NumericClass::Single
                    } else {
                        NumericClass::Double
                    },
                    *domain,
                )))
            }
            ValueKindFact::Logical | ValueKindFact::Character => {
                Ok(Some((NumericClass::Double, NumericDomain::Real)))
            }
            ValueKindFact::Unknown => Ok(None),
            _ => Err((
                "RM-CATALOG-INVERSE-DEGREE-INPUT",
                "requires numeric, logical or character input",
            )),
        }
    }

    fn real_domain_is_closed(self) -> bool {
        matches!(
            self,
            Self::Atan | Self::Acot | Self::Arccot | Self::Csch | Self::Acsch
        )
    }
}

pub(super) fn infer(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    function: Function,
) -> CallInference {
    let name = entry.identity.name;
    let mut diagnostics = Vec::new();
    if !entry.descriptor.accepts_counts(request.arguments.len(), 1) {
        diagnostics.push(argument_error(
            "RM-CATALOG-INVERSE-DEGREE-ARITY",
            format!("{name} requires exactly one input"),
            request.arguments.len().saturating_sub(1),
        ));
    }
    let input = request.arguments.first();
    let mut output = ValueFact::unknown(DynamicReason::RuntimeValue);
    output.shape = input.map_or(ShapeFact::Unknown, |input| input.shape.clone());

    output.residency = input.map_or(ResidencyFact::Unknown, |input| match &input.residency {
        ResidencyFact::Host => ResidencyFact::Host,
        _ => ResidencyFact::Unknown,
    });
    if let Some(input) = input {
        let class_and_domain = match function.input(input) {
            Ok(fact) => fact,
            Err((code, reason)) => {
                diagnostics.push(argument_error(code, format!("{name} {reason}"), 0));
                None
            }
        };
        if let Some((class, domain)) = class_and_domain {
            crate::catalog::inference::materialize_floating_class(&mut output, class, false);
            let literal_domain = request
                .literals
                .literal_args
                .first()
                .and_then(|literal| literal_domain(literal, function));
            if let Some(output_domain) = if domain == NumericDomain::Complex {
                Some(NumericDomain::Complex)
            } else if function.real_domain_is_closed() {
                Some(NumericDomain::Real)
            } else {
                literal_domain
            } {
                output.kind = ValueKindFact::Numeric(NumericFact {
                    class,
                    domain: output_domain,
                });
            }
        }
    }
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}

fn literal_domain(literal: &LiteralValue, function: Function) -> Option<NumericDomain> {
    match literal {
        LiteralValue::Number(value) => Some(real_domain(*value, function)),
        LiteralValue::Real { text, .. } | LiteralValue::Integer { text, .. } => text
            .parse::<f64>()
            .ok()
            .map(|value| real_domain(value, function)),
        LiteralValue::Bool(value) => Some(real_domain(f64::from(u8::from(*value)), function)),
        LiteralValue::Character(value) => combine_domains(
            value
                .chars()
                .map(|character| Some(real_domain(f64::from(u32::from(character)), function))),
        ),
        LiteralValue::Complex { .. } => Some(NumericDomain::Complex),
        LiteralValue::Vector(values) => {
            combine_domains(values.iter().map(|value| literal_domain(value, function)))
        }
        LiteralValue::Matrix(rows) => combine_domains(
            rows.iter()
                .flatten()
                .map(|value| literal_domain(value, function)),
        ),
        LiteralValue::Empty => Some(NumericDomain::Real),
        LiteralValue::String(_)
        | LiteralValue::Keyword(_)
        | LiteralValue::Symbolic(_)
        | LiteralValue::Unknown => None,
    }
}

fn combine_domains(
    domains: impl IntoIterator<Item = Option<NumericDomain>>,
) -> Option<NumericDomain> {
    let mut combined = NumericDomain::Real;
    for domain in domains {
        if domain? == NumericDomain::Complex {
            combined = NumericDomain::Complex;
        }
    }
    Some(combined)
}

fn real_domain(value: f64, function: Function) -> NumericDomain {
    let real = match function {
        Function::Asin | Function::Acos => value.is_nan() || (-1.0..=1.0).contains(&value),
        Function::Atan | Function::Acot | Function::Arccot | Function::Acsch | Function::Csch => {
            true
        }
        Function::Asech => value.is_nan() || (0.0..=1.0).contains(&value),
        Function::Arcsec | Function::Arccsc | Function::Acoth => {
            value.is_nan() || value.abs() >= 1.0
        }
        Function::Asec | Function::Acsc => value.is_nan() || value.abs() >= 1.0,
    };
    if real {
        NumericDomain::Real
    } else {
        NumericDomain::Complex
    }
}
