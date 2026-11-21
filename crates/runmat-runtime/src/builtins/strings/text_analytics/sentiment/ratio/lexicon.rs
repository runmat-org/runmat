use super::*;
use crate::context::host_allocation::HostTypedWorkspace;
use runmat_value::exact_capacity_vec_with;
use std::{collections::hash_map::RandomState, hash::BuildHasher};

static DEFAULT: &[(&str, f64)] = include!(concat!(env!("OUT_DIR"), "/ratio_vader_index.rs"));

enum Rows {
    Admitted(HostTypedWorkspace<usize>),
    Unbounded(Vec<usize>),
}

impl Rows {
    fn slice(&self) -> &[usize] {
        match self {
            Self::Admitted(rows) => rows.as_slice(),
            Self::Unbounded(rows) => rows,
        }
    }

    fn set(&mut self, slot: usize, row: usize) {
        match self {
            Self::Admitted(rows) => rows.as_mut_slice()[slot] = row,
            Self::Unbounded(rows) => rows[slot] = row,
        }
    }
}

/// The index's only variable storage is one admitted array of row numbers.
/// Text and numeric payloads remain in the original table (or gathered column).
pub(super) struct CustomLexicon<'a> {
    rows: Rows,
    tokens: &'a Value,
    scores: &'a Value,
    hasher: RandomState,
    _receipt: Option<HostAllocationReceipt>,
}

impl<'a> CustomLexicon<'a> {
    pub(super) async fn build(
        scope: &ScoringScope<'_>,
        budget: &mut Option<CpuCooperationBudget>,
        height: usize,
        tokens: &'a Value,
        scores: &'a Value,
    ) -> BuiltinResult<Self> {
        let token_count = match tokens {
            Value::String(_) => 1,
            Value::StringArray(tokens) => tokens.data().len(),
            _ => return Err(error("SentimentLexicon Token column must contain strings")),
        };
        let valid_scores = match scores {
            Value::Tensor(scores) => scores.rows() == height && scores.len() == height,
            _ => height == 1 && real_numeric_scalar(scores).is_some(),
        };
        if token_count != height || !valid_scores {
            return Err(error(
                "SentimentLexicon requires one token and one numeric score per table row",
            ));
        }
        let capacity = if height == 0 {
            0
        } else {
            height
                .checked_mul(2)
                .and_then(usize::checked_next_power_of_two)
                .ok_or_else(|| scope.allocation_error(HostAllocationError::Overflow))?
        };
        let receipt = if capacity == 0 {
            None
        } else {
            let scratch = HostTypedWorkspace::<usize>::quoted_bytes(capacity)
                .map_err(|cause| scope.allocation_error(cause))?;
            scope.admit(
                HostAllocationPlan::new(scratch, 0)
                    .map_err(|cause| scope.allocation_error(cause))?,
            )?
        };
        let rows = match (scope.runtime, receipt.as_ref()) {
            (Some(runtime), Some(receipt)) => Rows::Admitted(
                receipt
                    .temporary_typed(runtime, capacity)
                    .map_err(|cause| scope.allocation_error(cause))?,
            ),
            (_, None) => Rows::Unbounded(
                exact_capacity_vec_with(capacity, |_| 0)
                    .map_err(|cause| scope.allocation_error(cause))?,
            ),
            (None, Some(_)) => unreachable!("managed admission requires a runtime"),
        };
        let mut result = Self {
            rows,
            tokens,
            scores,
            hasher: RandomState::new(),
            _receipt: receipt,
        };
        for row in 0..height {
            let token = result.token(row)?;
            if token.is_empty() || !already_lowercase(token) {
                return Err(error(
                    "SentimentLexicon tokens must be nonempty lowercase strings",
                ));
            }
            if !result.score_at(row)?.is_finite() {
                return Err(error("SentimentScore values must be finite"));
            }
            if let Some(slot) = result.slot(token, scope)? {
                // A repeated token has the score from the last table row.
                result.rows.set(slot, row + 1);
            }
            if (row + 1).is_multiple_of(256) || row + 1 == height {
                scope.advance(budget, row % 256 + 1).await?;
            }
        }
        scope.check()?;
        Ok(result)
    }

    fn token(&self, row: usize) -> BuiltinResult<&'a str> {
        let token = match self.tokens {
            Value::String(token) => token.as_str(),
            Value::StringArray(tokens) => tokens.data()[row].as_str(),
            _ => unreachable!("validated string column"),
        };
        token
            .map(str::trim)
            .ok_or_else(|| error("SentimentLexicon Token column cannot contain missing strings"))
    }

    fn score_at(&self, row: usize) -> BuiltinResult<f64> {
        let score = match self.scores {
            Value::Tensor(scores) => scores
                .numeric_value_at(row)
                .map(NumericScalar::materialize_f64),
            scalar => real_numeric_scalar(scalar),
        };
        score.ok_or_else(|| error("SentimentScore values must be real numbers"))
    }

    fn slot(&self, token: &str, scope: &ScoringScope<'_>) -> BuiltinResult<Option<usize>> {
        let rows = self.rows.slice();
        if rows.is_empty() {
            return Ok(None);
        }
        let mask = rows.len() - 1;
        let mut slot = self.hasher.hash_one(token) as usize & mask;
        for probe in 0..rows.len() {
            if probe != 0 && probe.is_multiple_of(256) {
                scope.check()?;
            }
            if rows[slot] == 0 || self.token(rows[slot] - 1)? == token {
                return Ok(Some(slot));
            }
            slot = (slot + 1) & mask;
        }
        Err(error("SentimentLexicon index has no available slot"))
    }
}

pub(super) fn score(
    custom: Option<&CustomLexicon<'_>>,
    token: &str,
    scope: &ScoringScope<'_>,
) -> BuiltinResult<f64> {
    if let Some(custom) = custom {
        match custom
            .slot(token, scope)?
            .map(|slot| custom.rows.slice()[slot])
        {
            Some(row) if row != 0 => custom.score_at(row - 1),
            _ => Ok(0.0),
        }
    } else {
        Ok(DEFAULT
            .binary_search_by(|(keyword, _)| keyword.cmp(&token))
            .ok()
            .map_or(0.0, |index| DEFAULT[index].1))
    }
}
