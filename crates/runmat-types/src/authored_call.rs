//! Source syntax that a flattened value-only call cannot reconstruct.

use serde::{Deserialize, Serialize};

/// Source operand slots, after lowering each `Name=Value` to a key/value
/// pair but before any positional comma-list expansion. An empty pair list
/// means every operand was authored positionally. Legacy callers carry no
/// layout; they must not be relabeled as positional.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthoredCallLayout {
    operand_count: usize,
    named_pair_starts: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuthoredCallLayoutError;

impl std::fmt::Display for AuthoredCallLayoutError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("invalid authored call argument layout")
    }
}

impl std::error::Error for AuthoredCallLayoutError {}

impl AuthoredCallLayout {
    pub fn from_syntax(operands: impl IntoIterator<Item = bool>) -> Self {
        let mut operand_count = 0;
        let mut named_pair_starts = Vec::new();
        for is_named in operands {
            if is_named {
                named_pair_starts.push(operand_count);
            }
            operand_count += 1 + usize::from(is_named);
        }
        Self {
            operand_count,
            named_pair_starts,
        }
    }

    pub fn named_pair_starts(&self) -> &[usize] {
        &self.named_pair_starts
    }

    /// Validate operand-relative metadata against the structure being lowered
    /// or decoded. This also checks trusted-compiler output; deserialization is
    /// not an authority for a pair boundary.
    pub fn validate(&self, operand_count: usize) -> Result<(), AuthoredCallLayoutError> {
        if self.operand_count != operand_count {
            return Err(AuthoredCallLayoutError);
        }
        let mut end = 0;
        for &start in &self.named_pair_starts {
            if start < end {
                return Err(AuthoredCallLayoutError);
            }
            end = start.checked_add(2).ok_or(AuthoredCallLayoutError)?;
            if end > operand_count {
                return Err(AuthoredCallLayoutError);
            }
        }
        Ok(())
    }

    /// Project source operand positions onto retained value slots. Widths come
    /// from the existing materializer, not from the syntax or value types.
    /// A positional operand can contribute zero or many values; both operands
    /// of an authored pair must independently contribute one.
    pub fn expand<'a>(
        &'a self,
        operand_widths: &'a [usize],
    ) -> Result<ExpandedCallLayout<'a>, AuthoredCallLayoutError> {
        self.validate(operand_widths.len())?;
        for &start in &self.named_pair_starts {
            if operand_widths[start..start + 2] != [1, 1] {
                return Err(AuthoredCallLayoutError);
            }
        }
        let value_count = operand_widths.iter().try_fold(0usize, |offset, &width| {
            offset.checked_add(width).ok_or(AuthoredCallLayoutError)
        })?;
        Ok(ExpandedCallLayout {
            operand_widths,
            source_starts: &self.named_pair_starts,
            value_count,
        })
    }
}

/// Borrowed projection of validated metadata into actual materialized slots.
#[derive(Clone, Copy, Debug)]
pub struct ExpandedCallLayout<'a> {
    operand_widths: &'a [usize],
    source_starts: &'a [usize],
    value_count: usize,
}

impl<'a> ExpandedCallLayout<'a> {
    pub fn value_count(self) -> usize {
        self.value_count
    }

    pub fn named_pair_starts(self) -> impl ExactSizeIterator<Item = usize> + 'a {
        let mut previous = 0;
        let mut offset = 0;
        self.source_starts.iter().map(move |&start| {
            // expand validated the sum of the entire sequence.
            offset += self.operand_widths[previous..start].iter().sum::<usize>();
            previous = start;
            offset
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn authored_pairs_project_actual_operand_widths() {
        let syntax = AuthoredCallLayout::from_syntax([false, false, true, false, true]);
        assert_eq!(syntax.named_pair_starts(), &[2, 5]);
        let layout = syntax.expand(&[2, 0, 1, 1, 3, 1, 1]).unwrap();
        assert_eq!(layout.value_count(), 9);
        assert_eq!(layout.named_pair_starts().collect::<Vec<_>>(), vec![2, 7]);
        assert!(syntax.expand(&[2, 0, 2, 0, 3, 1, 1]).is_err());
        assert!(syntax.expand(&[2, 0, 1, 1]).is_err());
        assert!(syntax.expand(&[usize::MAX, 0, 1, 1, 3, 1, 1]).is_err());

        let positional = AuthoredCallLayout::from_syntax([false, false, false]);
        assert_eq!(positional.expand(&[1, 0, 3]).unwrap().value_count(), 4);
        assert_eq!(
            positional
                .expand(&[1, 0, 3])
                .unwrap()
                .named_pair_starts()
                .len(),
            0
        );
    }

    #[test]
    fn authored_layout_refuses_overlapping_or_incomplete_pairs() {
        for positions in [vec![0, 1], vec![3], vec![usize::MAX]] {
            let malformed = AuthoredCallLayout {
                operand_count: 4,
                named_pair_starts: positions,
            };
            assert!(malformed.expand(&[1, 1, 1, 1]).is_err());
        }
    }
}
