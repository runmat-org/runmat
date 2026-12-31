//! Resolve gradient components and spacing roles before allocating output buffers.
use crate::{BuiltinParamArity, BuiltinSignatureDescriptor, GRADIENT_DESCRIPTOR};

#[derive(Clone, Copy, Debug)]
pub enum GradientAxes {
    Vector(usize),
    Array(usize),
}

impl GradientAxes {
    /// Shape is normalized to at least two dimensions. A partially known
    /// matrix can still become a vector when its other extent resolves.
    pub fn resolve(rank: usize, rows: Option<usize>, cols: Option<usize>) -> Option<Self> {
        if rank > 2 {
            return Some(Self::Array(rank));
        }
        match (rows?, cols?) {
            (_, 1) => Some(Self::Vector(1)),
            (1, _) => Some(Self::Vector(2)),
            _ => Some(Self::Array(2)),
        }
    }

    pub fn count(self) -> usize {
        match self {
            Self::Vector(_) => 1,
            Self::Array(rank) => rank,
        }
    }

    /// The first component runs across columns and the second down rows.
    pub fn axis(self, component: usize) -> usize {
        match self {
            Self::Vector(axis) => axis,
            Self::Array(_) => match component {
                0 => 2,
                1 => 1,
                i => i + 1,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientSpacingForm {
    Unit,
    SharedScalar,
    PerAxis,
}

pub struct GradientForm {
    pub signature: &'static BuiltinSignatureDescriptor,
    pub spacing: GradientSpacingForm,
}

impl GradientForm {
    pub fn select(axes: GradientAxes, spacings: usize, outputs: usize) -> Result<Self, String> {
        let count = axes.count();
        if outputs > count {
            return Err(format!(
                "gradient: requested {outputs} outputs, but input supports at most {count}"
            ));
        }
        let spacing = match spacings {
            0 => GradientSpacingForm::Unit,
            n if n == count => GradientSpacingForm::PerAxis,
            1 => GradientSpacingForm::SharedScalar,
            _ => {
                return Err(format!(
                    "gradient: expected 0, 1, or {count} spacing arguments"
                ))
            }
        };
        let variadic = outputs > 1 || spacings > 1;
        let signature = GRADIENT_DESCRIPTOR
            .signatures
            .iter()
            .find(|s| {
                (s.inputs.len() > 1) == (spacings > 0)
                    && (s.outputs[0].arity == BuiltinParamArity::Variadic) == variadic
            })
            .ok_or("gradient: missing signature")?;
        Ok(Self { signature, spacing })
    }
}

impl GradientSpacingForm {
    pub fn validate(
        self,
        elements: Option<usize>,
        non_singleton_axes: usize,
        expected: Option<usize>,
    ) -> Result<(), &'static str> {
        if elements == Some(0) {
            return Err("gradient: spacing cannot be empty");
        }
        if non_singleton_axes > 1 {
            return Err("gradient: spacing must be a scalar or a coordinate vector");
        }
        if elements.is_some_and(|n| n > 1) || non_singleton_axes == 1 {
            if self == Self::SharedScalar {
                return Err("gradient: coordinate-vector spacing for arrays requires one spacing argument per gradient dimension");
            }
            if matches!((elements, expected), (Some(n), Some(m)) if n != m) {
                return Err(
                    "gradient: coordinate-vector spacing length does not match dimension length",
                );
            }
        }
        Ok(())
    }
}

/// Validate the differences actually used at endpoints and interior points.
/// An unknown coordinate leaves comparisons with its known neighbors open.
pub fn validate_gradient_spacing(
    values: impl IntoIterator<Item = Option<f64>>,
) -> Result<(), &'static str> {
    let mut values = values.into_iter();
    let Some(first) = values.next() else {
        return Err("gradient: spacing cannot be empty");
    };
    let Some(second) = values.next() else {
        return match first {
            Some(x) if !x.is_finite() => Err("gradient: spacing must be finite"),
            Some(0.) => Err("gradient: spacing must be nonzero"),
            _ => Ok(()),
        };
    };
    let (mut previous, mut earlier) = (None, None);
    for x in [first, second].into_iter().chain(values) {
        if let Some(v) = x {
            if !v.is_finite() {
                return Err("gradient: coordinate-vector spacing must be finite");
            }
            if previous == x {
                return Err("gradient: coordinate-vector spacing points must be distinct");
            }
            if earlier == x {
                return Err("gradient: coordinate-vector spacing cannot produce zero finite-difference denominator");
            }
        }
        earlier = previous;
        previous = x;
    }
    Ok(())
}
