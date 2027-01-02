//! Constructor dimensions use exact integers. An empty size list here
//! means an explicit empty input. A call with no arguments is handled by its caller.
use runmat_types::{
    LiteralContext, LiteralValue, NumericDomain, ShapeFact, ValueFact, ValueKindFact,
};

pub fn normalize_dimensions<T: Copy + PartialEq>(
    mut dimensions: Vec<T>,
    zero: T,
    one: T,
) -> Vec<T> {
    match dimensions.len() {
        0 => vec![zero, zero],
        1 => vec![dimensions[0]; 2],
        _ => {
            while dimensions.len() > 2 && dimensions.last() == Some(&one) {
                dimensions.pop();
            }
            dimensions
        }
    }
}

/// The selected-source path can inspect the same dimension policy without
/// formatting an error before its host metadata admission. The ordinary
/// constructor remains the owner of the source-level diagnostic text.
#[derive(Clone, Copy, Debug)]
pub enum ConstructorDimensionFailure {
    NonIntegral,
    OutOfRange,
}

impl ConstructorDimensionFailure {
    pub fn message(self, label: &str) -> String {
        match self {
            Self::NonIntegral => format!("{label}: dimensions must be finite integer values"),
            Self::OutOfRange => {
                format!("{label}: dimension is outside the supported platform range")
            }
        }
    }
}

pub fn checked_constructor_float_dimension(
    value: f64,
) -> Result<usize, ConstructorDimensionFailure> {
    if !value.is_finite() || value.fract() != 0.0 {
        return Err(ConstructorDimensionFailure::NonIntegral);
    }
    if value <= 0.0 {
        return Ok(0);
    }
    if value >= usize::MAX as f64 {
        return Err(ConstructorDimensionFailure::OutOfRange);
    }
    Ok(value as usize)
}

fn extent(literal: &LiteralValue) -> Option<usize> {
    if let LiteralValue::Integer { text, .. } = literal {
        return usize::try_from(text.parse::<i128>().ok()?.max(0)).ok();
    }
    checked_constructor_float_dimension(LiteralContext::numeric_from_literal(literal)?).ok()
}

/// A dimension argument can contribute zero, one or several extents.
/// Unknown vector lengths and optional trailing singleton axes prevent a rank claim.
pub fn dimension_shape(arguments: &[ValueFact], literals: &[LiteralValue]) -> ShapeFact {
    let mut dims = Vec::new();
    for (i, arg) in arguments.iter().enumerate() {
        match literals.get(i) {
            Some(LiteralValue::Empty) => {}
            Some(LiteralValue::Vector(values)) => dims.extend(values.iter().map(extent)),
            Some(LiteralValue::Matrix(rows))
                if rows.len() <= 1 || rows.iter().all(|r| r.len() <= 1) =>
            {
                dims.extend(rows.iter().flatten().map(extent))
            }
            Some(
                n @ (LiteralValue::Number(_)
                | LiteralValue::Real { .. }
                | LiteralValue::Integer { .. }),
            ) => dims.push(extent(n)),
            Some(LiteralValue::Unknown) | None if matches!(&arg.kind,ValueKindFact::Numeric(n) if n.domain==NumericDomain::Real) => {
                match arg.shape.element_count() {
                    Some(0) => {}
                    Some(1) => dims.push(None),
                    Some(2) if arguments.len() == 1 => return ShapeFact::Ranked { rank: 2 },
                    _ => return ShapeFact::Unknown,
                }
            }
            _ => return ShapeFact::Unknown,
        }
    }
    let dims = normalize_dimensions(dims, Some(0), Some(1));
    if dims.len() > 2 && dims.last() == Some(&None) {
        return ShapeFact::Unknown;
    }
    ShapeFact::from(dims)
}

#[test]
fn explicit_empty_size_means_zero_by_zero() {
    let input = ValueFact::scalar(ValueKindFact::Unknown);
    assert_eq!(
        dimension_shape(&[input], &[LiteralValue::Empty]),
        ShapeFact::from(vec![Some(0), Some(0)])
    );
}
