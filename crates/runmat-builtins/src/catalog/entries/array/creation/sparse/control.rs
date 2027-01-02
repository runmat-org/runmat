/// Public sparse storage spelling, decoded once at the argument boundary.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseStorageType {
    Double,
    Single,
    Logical,
}

/// Constructor form selected by admitted arity and whether argument three is
/// text. Unknown argument contents do not determine dimensions or stored nnz.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SparseConstructionForm {
    Conversion,
    Dimensions,
    Triplets,
}
impl SparseConstructionForm {
    pub fn for_arguments(count: usize, third_is_text: bool) -> Option<Self> {
        match count {
            1 => Some(Self::Conversion),
            2 => Some(Self::Dimensions),
            3 if third_is_text => Some(Self::Dimensions),
            3 | 5 | 6 => Some(Self::Triplets),
            _ => None,
        }
    }
}
impl SparseStorageType {
    pub fn parse(label: &str) -> Option<Self> {
        match label.to_ascii_lowercase().as_str() {
            "double" => Some(Self::Double),
            "single" => Some(Self::Single),
            "logical" => Some(Self::Logical),
            _ => None,
        }
    }
}

/// Known dimensions stay exact even when a sibling dimension is dynamic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseIdentityArg {
    Scalar(Option<usize>),
    Pair([Option<usize>; 2]),
    Storage(Option<SparseStorageType>),
    UnknownSize,
    Unknown,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SparseIdentityPlan {
    pub signature: Option<usize>,
    pub dimensions: [Option<usize>; 2],
    pub storage: Option<SparseStorageType>,
}

impl SparseIdentityArg {
    pub fn integer(value: i128) -> Result<usize, &'static str> {
        usize::try_from(value.max(0)).map_err(|_| "dimension exceeds the maximum supported size")
    }

    pub fn number(value: f64) -> Result<usize, &'static str> {
        if !value.is_finite() || value.fract() != 0.0 {
            return Err("dimensions must be finite integers");
        }
        if value >= (usize::MAX as u128 + 1) as f64 {
            return Err("dimension exceeds the maximum supported size");
        }
        Ok(value.max(0.) as usize)
    }

    fn matches(self, ty: crate::BuiltinParamType) -> bool {
        use crate::BuiltinParamType::{NumericArray, SizeArg, StringScalar};
        matches!(
            (self, ty),
            (Self::Unknown, _)
                | (Self::UnknownSize, SizeArg | NumericArray)
                | (Self::Scalar(_), SizeArg)
                | (Self::Pair(_), NumericArray)
                | (Self::Storage(_), StringScalar)
        )
    }
}

impl SparseIdentityPlan {
    pub fn select(args: &[SparseIdentityArg]) -> Result<Self, &'static str> {
        use crate::BuiltinParamType::{NumericArray, SizeArg, StringScalar};
        use SparseIdentityArg::*;
        let mut result: Option<Self> = None;
        for (index, form) in super::SPEYE_DESCRIPTOR.signatures.iter().enumerate() {
            if args.len() != form.inputs.len()
                || !args
                    .iter()
                    .zip(form.inputs)
                    .all(|(arg, param)| arg.matches(param.ty))
            {
                continue;
            }
            let typed = form.inputs.last().is_some_and(|p| p.ty == StringScalar);
            let storage = if typed {
                match args.last() {
                    Some(Storage(s)) => *s,
                    _ => None,
                }
            } else {
                Some(SparseStorageType::Double)
            };
            let sizes = &form.inputs[..args.len() - usize::from(typed)];
            let scalar = |i: usize| match args[i] {
                Scalar(n) => n,
                _ => None,
            };
            let dimensions = match sizes {
                [] => [Some(1); 2],
                [p] if p.ty == SizeArg => [scalar(0); 2],
                [p] if p.ty == NumericArray => match args[0] {
                    Pair(pair) => pair,
                    _ => [None; 2],
                },
                [_, _] => [scalar(0), scalar(1)],
                _ => return Err("invalid sparse identity signature"),
            };
            if let Some(prior) = result.as_mut() {
                prior.signature = None;
                if storage != prior.storage {
                    prior.storage = None;
                }
                for (extent, other) in prior.dimensions.iter_mut().zip(dimensions) {
                    if *extent != other {
                        *extent = None;
                    }
                }
            } else {
                result = Some(Self {
                    signature: Some(index),
                    dimensions,
                    storage,
                });
            }
        }
        let plan = result.ok_or(
            "expected a scalar, two dimensions or a size pair with an optional storage type",
        )?;
        if let Some(cols) = plan.dimensions[1] {
            Self::column_capacity(cols)?;
            if let Some(rows) = plan.dimensions[0] {
                rows.checked_mul(cols)
                    .ok_or("sparse identity size overflow")?;
            }
        }
        Ok(plan)
    }

    pub fn column_capacity(columns: usize) -> Result<usize, &'static str> {
        columns
            .checked_add(1)
            .filter(|&count| count <= isize::MAX as usize / std::mem::size_of::<usize>())
            .ok_or("column pointer array exceeds the maximum supported size")
    }
}
