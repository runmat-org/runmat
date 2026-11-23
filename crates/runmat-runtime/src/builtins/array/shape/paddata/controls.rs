use super::*;
use crate::builtins::common::arg_tokens::scalar_keyword_eq as keyword;
use runmat_value::NumericScalar;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Pattern {
    Constant,
    Edge,
    Circular,
    Flip,
    Reflect,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Side {
    Trailing,
    Leading,
    Both,
}
impl Side {
    pub(super) fn leading_count(self, added: usize) -> usize {
        match self {
            Self::Trailing => 0,
            Self::Leading => added,
            Self::Both => added / 2,
        }
    }
}
#[derive(Clone, Copy)]
pub(super) struct Options<'a> {
    pub dimension: Option<&'a Value>,
    pub fill: Option<&'a Value>,
    pub pattern: Pattern,
    pub side: Side,
}
impl<'a> Options<'a> {
    pub(super) fn parse(options: crate::call::FunctionArgumentView<'a>) -> BuiltinResult<Self> {
        if !options.len().is_multiple_of(2) {
            return Err(invalid("expected name-value pairs"));
        }
        let mut result = Self {
            dimension: None,
            fill: None,
            pattern: Pattern::Constant,
            side: Side::Trailing,
        };
        let mut seen = 0u8;
        for pair in options.chunks_exact(2) {
            let name = pair.get(0).expect("option name");
            let value = pair.get(1).expect("option value");
            let flag = if keyword(name, "Dimension", "paddata")? {
                1
            } else if keyword(name, "FillValue", "paddata")? {
                2
            } else if keyword(name, "Pattern", "paddata")? {
                4
            } else if keyword(name, "Side", "paddata")? {
                8
            } else {
                return Err(invalid("unrecognized option name"));
            };
            if seen & flag != 0 {
                return Err(invalid("duplicate option name"));
            }
            seen |= flag;
            match flag {
                1 => {
                    result.dimension = if matches!(
                        value,
                        Value::String(_) | Value::StringArray(_) | Value::CharArray(_)
                    ) && keyword(value, "auto", "paddata")?
                    {
                        None
                    } else {
                        Some(value)
                    };
                }
                2 => result.fill = Some(value),
                4 => {
                    result.pattern = if keyword(value, "constant", "paddata")? {
                        Pattern::Constant
                    } else if keyword(value, "edge", "paddata")? {
                        Pattern::Edge
                    } else if keyword(value, "circular", "paddata")? {
                        Pattern::Circular
                    } else if keyword(value, "flip", "paddata")? {
                        Pattern::Flip
                    } else if keyword(value, "reflect", "paddata")? {
                        Pattern::Reflect
                    } else {
                        return Err(invalid("unknown padding pattern"));
                    }
                }
                8 => {
                    result.side = if keyword(value, "trailing", "paddata")? {
                        Side::Trailing
                    } else if keyword(value, "leading", "paddata")? {
                        Side::Leading
                    } else if keyword(value, "both", "paddata")? {
                        Side::Both
                    } else {
                        return Err(invalid("unknown padding side"));
                    }
                }
                _ => unreachable!(),
            }
        }
        if seen & 6 == 6 {
            return Err(invalid("FillValue and Pattern cannot both be specified"));
        }
        Ok(result)
    }
}

#[derive(Clone, Copy)]
pub(super) struct Sizes<'a>(&'a Value);
impl<'a> Sizes<'a> {
    pub(super) fn new(value: &'a Value) -> BuiltinResult<Self> {
        match value {
            Value::Num(_) | Value::Int(_) => Ok(Self(value)),
            Value::Tensor(tensor) if !tensor.is_empty() => Ok(Self(value)),
            _ => Err(invalid(
                "sizes and dimensions require a nonempty real numeric scalar or vector",
            )),
        }
    }
    pub(super) fn len(self) -> usize {
        match self.0 {
            Value::Tensor(value) => value.len(),
            _ => 1,
        }
    }
    pub(super) fn shape(self) -> &'a [usize] {
        match self.0 {
            Value::Tensor(value) => value.shape(),
            _ => &[1, 1],
        }
    }
    pub(super) fn at(self, index: usize) -> BuiltinResult<usize> {
        let scalar = match self.0 {
            Value::Num(value) => NumericScalar::F64(*value),
            Value::Int(value) => value.clone().into(),
            Value::Tensor(value) => value.numeric_value_at(index).expect("size index"),
            _ => unreachable!(),
        };
        if let Some(integer) = scalar.into_int_value() {
            return integer.try_to_usize().ok_or_else(|| {
                invalid("sizes and dimensions exceed platform limits or are negative")
            });
        }
        let value = scalar.materialize_f64();
        if !value.is_finite()
            || value < 0.0
            || value.fract() != 0.0
            || value as u128 > usize::MAX as u128
        {
            return Err(invalid(
                "sizes and dimensions must be finite nonnegative integers within platform limits",
            ));
        }
        Ok(value as usize)
    }
}
