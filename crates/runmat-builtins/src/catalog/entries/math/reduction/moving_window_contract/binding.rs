//! Moving control positions are relative to the arguments after A and k.
//! The caller supplies borrowed keyword comparisons or static literal facts.
use crate::{BuiltinDescriptor, BuiltinSignatureDescriptor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovingKeyword {
    Omit,
    Include,
    Endpoints,
    SamplePoints,
    Shrink,
    Discard,
    Fill,
    Other,
}

impl MovingKeyword {
    pub fn recognize(mut matches: impl FnMut(&str) -> bool) -> Self {
        for (text, token) in [
            ("omitnan", Self::Omit),
            ("omitmissing", Self::Omit),
            ("includenan", Self::Include),
            ("includemissing", Self::Include),
            ("endpoints", Self::Endpoints),
            ("samplepoints", Self::SamplePoints),
            ("shrink", Self::Shrink),
            ("discard", Self::Discard),
            ("fill", Self::Fill),
        ] {
            if matches(text) {
                return token;
            }
        }
        Self::Other
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MovingToken {
    Dynamic,
    Numeric,
    Text(MovingKeyword),
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MovingControls {
    pub weight: Option<usize>,
    pub dimension: Option<usize>,
    pub omit: Option<bool>,
    pub endpoint: Option<usize>,
    pub points: Option<usize>,
}

impl MovingControls {
    pub fn count(raw: f64) -> Result<usize, &'static str> {
        if !raw.is_finite() {
            return Err("must be finite");
        }
        let rounded = raw.round();
        if (rounded - raw).abs() > 1e-9 {
            return Err("must be an integer");
        }
        if rounded < 0. {
            return Err("must be nonnegative");
        }
        if rounded > usize::MAX as f64 || (usize::BITS == 64 && rounded == usize::MAX as f64) {
            return Err("is too large");
        }
        Ok(rounded as usize)
    }

    pub fn population(raw: f64) -> Option<bool> {
        if raw.abs() <= f64::EPSILON {
            Some(false)
        } else if (raw - 1.0).abs() <= f64::EPSILON {
            Some(true)
        } else {
            None
        }
    }

    /// A dynamic token can change all subsequent positions, so defer the call.
    pub fn bind(
        descriptor: &BuiltinDescriptor,
        len: usize,
        token: impl Fn(usize) -> MovingToken,
    ) -> Result<Option<(&'static BuiltinSignatureDescriptor, Self)>, &'static str> {
        use MovingKeyword::*;
        use MovingToken::*;
        let signatures = descriptor.signatures;
        let weighted = signatures
            .iter()
            .any(|s| s.inputs.iter().any(|p| p.name == "w"));
        let mut result = Self::default();
        let mut index = 0;
        while index < len {
            match token(index) {
                Dynamic => return Ok(None),
                Numeric if weighted && result.weight.is_none() => result.weight = Some(index),
                Numeric if result.dimension.is_none() => result.dimension = Some(index),
                Numeric => return Err("multiple dimensions supplied"),
                Text(flag @ (Include | Omit)) => {
                    if result.omit.replace(flag == Omit).is_some() {
                        return Err("multiple missing value flags supplied");
                    }
                }
                Text(Endpoints) => {
                    index += 1;
                    if index >= len {
                        return Err("Endpoints requires a value");
                    }
                    if result.endpoint.replace(index).is_some() {
                        return Err("multiple Endpoints options provided");
                    }
                    match token(index) {
                        Dynamic => return Ok(None),
                        Numeric | Text(Shrink | Discard | Fill) => (),
                        _ => return Err("unsupported Endpoints value"),
                    }
                }
                Text(SamplePoints) => {
                    index += 1;
                    if index >= len {
                        return Err("SamplePoints requires a value");
                    }
                    if result.points.replace(index).is_some() {
                        return Err("multiple SamplePoints options provided");
                    }
                    if matches!(token(index), Text(_)) {
                        return Err("SamplePoints must be numeric");
                    }
                }
                Text(_) => return Err("unrecognised moving-window option"),
            }
            index += 1;
        }
        if result.points.is_some() && result.endpoint.is_some_and(|i| token(i) != Text(Shrink)) {
            return Err("SamplePoints currently requires Endpoints 'shrink'");
        }
        let roles = [
            ("w", result.weight.is_some()),
            ("dim", result.dimension.is_some()),
            ("nanflag", result.omit.is_some()),
            (
                "NameValue",
                result.points.is_some() || result.endpoint.is_some(),
            ),
        ];
        let signature = signatures
            .iter()
            .find(|s| {
                s.inputs.iter().skip(2).map(|p| p.name).eq(roles
                    .iter()
                    .filter_map(|(role, present)| present.then_some(*role)))
            })
            .ok_or("undeclared moving-window form")?;
        Ok(Some((signature, result)))
    }
}
