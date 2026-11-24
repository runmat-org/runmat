use super::FunctionInputTarget;
use crate::FunctionId;
use std::{collections::HashSet, fmt, hash::Hash};

/// Checked ordered fixed inputs in one owning function's ID namespace.
///
/// This type has no wire representation. Retained products must admit a
/// matching set of component revisions before storing or reading its facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionInputLayout<T> {
    function: FunctionId,
    fixed: Vec<FunctionInputTarget<T>>,
    minimum_fixed: usize,
    varargin: Option<T>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionInputLayoutError {
    MinimumExceedsFixed,
    MinimumEndsAtIgnored,
    DuplicateFixedTarget,
    VariadicTargetIsFixed,
    RequiredFollowsDefault,
    PositionOverflow,
}

impl fmt::Display for FunctionInputLayoutError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::MinimumExceedsFixed => "minimum function inputs exceed the fixed input count",
            Self::MinimumEndsAtIgnored => "minimum function inputs must end at a required binding",
            Self::DuplicateFixedTarget => "a fixed input binding is declared more than once",
            Self::VariadicTargetIsFixed => "varargin is also a fixed input binding",
            Self::RequiredFollowsDefault => {
                "a required input cannot follow an input with a default"
            }
            Self::PositionOverflow => {
                "required input position exceeds the supported argument count"
            }
        })
    }
}

impl std::error::Error for FunctionInputLayoutError {}

/// The minimum accepted count for exact positional validation. Supply each
/// named fixed input's original ordinal and whether it has a default, in
/// declaration order; ignored positions have no entry.
pub fn required_fixed_input_minimum(
    declarations: impl IntoIterator<Item = (usize, bool)>,
) -> Result<usize, (usize, FunctionInputLayoutError)> {
    let mut minimum = 0;
    let mut seen_default = false;
    for (ordinal, has_default) in declarations {
        if has_default {
            seen_default = true;
        } else if seen_default {
            return Err((ordinal, FunctionInputLayoutError::RequiredFollowsDefault));
        } else {
            minimum = ordinal
                .checked_add(1)
                .ok_or((ordinal, FunctionInputLayoutError::PositionOverflow))?;
        }
    }
    Ok(minimum)
}

impl<T: Copy + Eq + Hash> FunctionInputLayout<T> {
    pub fn checked(
        function: FunctionId,
        fixed: Vec<FunctionInputTarget<T>>,
        minimum_fixed: usize,
        varargin: Option<T>,
    ) -> Result<Self, FunctionInputLayoutError> {
        use FunctionInputLayoutError as Error;
        if minimum_fixed > fixed.len() {
            return Err(Error::MinimumExceedsFixed);
        }
        if minimum_fixed > 0 && matches!(fixed[minimum_fixed - 1], FunctionInputTarget::Ignore) {
            return Err(Error::MinimumEndsAtIgnored);
        }
        let mut seen = HashSet::new();
        for &target in &fixed {
            if let FunctionInputTarget::Bind(binding) = target {
                if Some(binding) == varargin {
                    return Err(Error::VariadicTargetIsFixed);
                }
                if !seen.insert(binding) {
                    return Err(Error::DuplicateFixedTarget);
                }
            }
        }
        Ok(Self {
            function,
            fixed,
            minimum_fixed,
            varargin,
        })
    }
}

impl<T: Copy> FunctionInputLayout<T> {
    pub fn function(&self) -> FunctionId {
        self.function
    }

    pub fn fixed(&self) -> &[FunctionInputTarget<T>] {
        &self.fixed
    }

    pub fn minimum_fixed(&self) -> usize {
        self.minimum_fixed
    }

    pub fn varargin(&self) -> Option<T> {
        self.varargin
    }

    /// Bound positions in declaration order. The ordinal is the original
    /// caller index, even when earlier positions have no binding.
    pub fn bound_positions(&self) -> impl Iterator<Item = (usize, T)> + '_ {
        self.fixed
            .iter()
            .enumerate()
            .filter_map(|(index, target)| match *target {
                FunctionInputTarget::Bind(binding) => Some((index, binding)),
                FunctionInputTarget::Ignore => None,
            })
    }
}
