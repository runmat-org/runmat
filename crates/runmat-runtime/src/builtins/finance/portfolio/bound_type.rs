//! The authored bound kind and the continuous solver's separate admission.

use super::{invalid, is_empty, BuiltinResult, Real, RootedValue, Value, Work};
use crate::builtins::table::{
    categorical_from_static_levels_in_captured_context, categorical_label_view,
};
use runmat_value::{CellArray, StringElement};

const LEVELS: &[&str] = &["conditional", "simple"];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Kind {
    Conditional,
    Simple,
}

impl Kind {
    fn parse(label: Option<&str>) -> BuiltinResult<Self> {
        match label {
            Some(label) if label.eq_ignore_ascii_case(LEVELS[0]) => Ok(Self::Conditional),
            Some(label) if label.eq_ignore_ascii_case(LEVELS[1]) => Ok(Self::Simple),
            _ => Err(invalid("BoundType must be Simple or Conditional")),
        }
    }

    fn code(self) -> f64 {
        match self {
            Self::Conditional => 1.0,
            Self::Simple => 2.0,
        }
    }

    fn from_chars(value: &Value) -> BuiltinResult<Self> {
        let Value::CharArray(chars) = value else {
            return Err(invalid("BoundType cells must contain character vectors"));
        };
        if !matches!(chars.shape(), [1, _] | [_, 1]) || chars.validate_layout().is_err() {
            return Err(invalid("BoundType must be a character vector"));
        }
        let matches = |label: &str| {
            chars.data().len() == label.len()
                && chars.data().iter().zip(label.bytes()).all(|(unit, byte)| {
                    u8::try_from(unit.raw()).is_ok_and(|unit| unit.eq_ignore_ascii_case(&byte))
                })
        };
        if matches(LEVELS[0]) {
            Ok(Self::Conditional)
        } else if matches(LEVELS[1]) {
            Ok(Self::Simple)
        } else {
            Self::parse(None)
        }
    }
}

pub(super) enum BoundTypes<'a> {
    Repeat(Kind),
    Strings(&'a [StringElement]),
    Cell(&'a CellArray),
    Retained(&'a Value),
}

impl<'a> BoundTypes<'a> {
    /// Constructor and setBounds accept text forms. Only the copy constructor
    /// and solver may select an already-authored categorical property.
    pub(super) fn input(value: &'a Value) -> BuiltinResult<Option<Self>> {
        if is_empty(value) {
            return Ok(None);
        }
        let types = match value {
            Value::String(text) => Self::Repeat(Kind::parse(text.as_str())?),
            Value::CharArray(_) => Self::Repeat(Kind::from_chars(value)?),
            Value::StringArray(values) => {
                values
                    .validate_layout()
                    .map_err(|_| invalid("invalid BoundType string layout"))?;
                validate_shape(values.shape(), values.data().len())?;
                Self::Strings(values.data())
            }
            Value::Cell(values) => {
                values
                    .validate_layout()
                    .map_err(|_| invalid("invalid BoundType cell layout"))?;
                validate_shape(&values.shape, values.data().len())?;
                Self::Cell(values)
            }
            _ => return Err(invalid("BoundType must be text or []")),
        };
        Ok(Some(types))
    }

    fn len(&self) -> BuiltinResult<usize> {
        match self {
            Self::Repeat(_) => Ok(1),
            Self::Strings(values) => Ok(values.len()),
            Self::Cell(values) => Ok(values.data().len()),
            Self::Retained(value) => {
                let view = retained_view(value)?;
                if view.shape() != [view.len(), 1] || view.len() == 0 {
                    return Err(invalid("authored BoundType must be a categorical column"));
                }
                Ok(view.len())
            }
        }
    }

    fn at(&self, index: usize) -> BuiltinResult<Kind> {
        fn at_broadcast<T>(values: &[T], index: usize) -> &T {
            &values[if values.len() == 1 { 0 } else { index }]
        }
        match self {
            Self::Repeat(kind) => Ok(*kind),
            Self::Strings(values) => Kind::parse(at_broadcast(values, index).as_str()),
            Self::Cell(values) => Kind::from_chars(at_broadcast(values.data(), index)),
            Self::Retained(value) => {
                Kind::parse(retained_view(value)?.observation_label_at(index)?)
            }
        }
    }

    /// Check only distinct input coordinates before any output-sized work.
    /// A broadcast scalar can describe more assets than memory can admit.
    pub(super) async fn validate(
        &self,
        assets: usize,
        lower: Option<Real<'_>>,
        upper: Option<Real<'_>>,
        work: &mut Work<'_>,
    ) -> BuiltinResult<()> {
        let len = self.len()?;
        if (len != 1 || matches!(self, Self::Retained(_))) && len != assets {
            return Err(invalid("BoundType does not match NumAssets"));
        }
        let samples = len
            .max(lower.map_or(0, |value| value.parts().0.len()))
            .max(upper.map_or(0, |value| value.parts().0.len()));
        for start in (0..samples).step_by(Work::CHUNK) {
            let end = samples.min(start.saturating_add(Work::CHUNK));
            for index in start..end {
                if self.at(index)? == Kind::Conditional
                    && [lower, upper]
                        .into_iter()
                        .flatten()
                        .any(|bound| bound.vector_value(index) < 0.0)
                {
                    return Err(invalid("Conditional BoundType requires nonnegative bounds"));
                }
            }
            work.completed(end - start).await?;
        }
        Ok(())
    }

    pub(super) async fn project(
        &self,
        assets: usize,
        work: &mut Work<'_>,
    ) -> BuiltinResult<RootedValue> {
        if let Self::Retained(value) = self {
            return RootedValue::in_captured_context(
                (**value).clone(),
                work.runtime,
                &work.captured,
            );
        }
        let codes = work
            .write_double_tensor([assets, 1], async |_, start, output| {
                for (offset, dest) in output.iter_mut().enumerate() {
                    *dest = self.at(start + offset)?.code();
                }
                Ok(())
            })
            .await?;
        let Value::Tensor(codes) = codes else {
            unreachable!("bound kinds project an exact code tensor");
        };
        categorical_from_static_levels_in_captured_context(
            work.runtime,
            &work.captured,
            codes,
            LEVELS,
        )
    }
}

fn validate_shape(shape: &[usize], len: usize) -> BuiltinResult<()> {
    if matches!(shape, [1, _] | [_, 1]) && len != 0 {
        Ok(())
    } else {
        Err(invalid("BoundType must be a nonempty text vector or []"))
    }
}

fn retained_view(value: &Value) -> BuiltinResult<crate::builtins::table::CategoricalLabelView<'_>> {
    match value {
        Value::Object(object) if object.is_class(runmat_types::standard::CATEGORICAL) => {
            categorical_label_view(object)
        }
        _ => Err(invalid("authored BoundType must be categorical or []")),
    }
}

#[cfg(any(test, feature = "portfolio-qualification"))]
pub(super) async fn require_continuous(
    value: &Value,
    assets: usize,
    work: &mut Work<'_>,
) -> BuiltinResult<()> {
    if is_empty(value) {
        return Ok(());
    }
    let view = retained_view(value)?;
    if view.shape() != [assets, 1] || view.len() != assets {
        return Err(invalid("authored BoundType does not match NumAssets"));
    }
    for start in (0..assets).step_by(Work::CHUNK) {
        let end = assets.min(start.saturating_add(Work::CHUNK));
        for index in start..end {
            if Kind::parse(view.observation_label_at(index)?)? == Kind::Conditional {
                return Err(crate::runtime_error::semantic_error(
                    "RunMat:Portfolio:UnsupportedConditionalBounds",
                    "Conditional BoundType requires a semicontinuous frontier solver",
                ));
            }
        }
        work.completed(end - start).await?;
    }
    Ok(())
}
