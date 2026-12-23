//! One full-text numeric-token diagnostic for floating and integer replay.
//! The staged caller uses its checked byte length for an exact retained
//! allocation; ordinary `to_string` below does not certify resource use.

use super::super::diagnostic::DiagnosticReservation;
use crate::context::host_effect::{ExactHostEffectDiagnosticStrings, HostEffectAllocationError};
use runmat_builtins::READMATRIX_ERROR_NON_NUMERIC_TOKEN;
use std::fmt;
use std::fmt::Write as _;

const BUILTIN: &str = "readmatrix";

const PREFIX: &str = "readmatrix: unable to parse numeric value '";
const LINE: &str = "' on line ";
const COLUMN: &str = " column ";

pub(super) struct NumericTokenDiagnostic<'a> {
    token: &'a str,
    line: usize,
    column: usize,
}

#[derive(Debug, thiserror::Error)]
pub(super) enum NumericDiagnosticBuildError {
    #[error("numeric diagnostic length exceeds addressable storage")]
    LengthOverflow,
    #[error("numeric diagnostic allocation failed")]
    Allocation(#[source] std::collections::TryReserveError),
    #[error("numeric diagnostic formatting failed")]
    Formatting,
}

impl<'a> NumericTokenDiagnostic<'a> {
    pub(super) fn maximum_total_bytes(opened_extent: usize) -> Option<usize> {
        let coordinate = opened_extent.checked_add(1)?;
        PREFIX
            .len()
            .checked_add(opened_extent)?
            .checked_add(LINE.len())?
            .checked_add(decimal_digits(coordinate))?
            .checked_add(COLUMN.len())?
            .checked_add(decimal_digits(coordinate))?
            .checked_add(
                READMATRIX_ERROR_NON_NUMERIC_TOKEN
                    .identifier
                    .map_or(0, str::len),
            )?
            .checked_add(BUILTIN.len())
    }

    pub(super) fn new(token: &'a str, line: usize, column: usize) -> Self {
        Self {
            token,
            line,
            column,
        }
    }

    pub(super) fn requested_text_bytes(&self) -> Option<usize> {
        PREFIX
            .len()
            .checked_add(self.token.len())?
            .checked_add(LINE.len())?
            .checked_add(decimal_digits(self.line))?
            .checked_add(COLUMN.len())?
            .checked_add(decimal_digits(self.column))
    }

    pub(super) fn try_render(&self) -> Result<String, NumericDiagnosticBuildError> {
        let requested = self
            .requested_text_bytes()
            .ok_or(NumericDiagnosticBuildError::LengthOverflow)?;
        let mut text = String::new();
        text.try_reserve_exact(requested)
            .map_err(NumericDiagnosticBuildError::Allocation)?;
        write!(&mut text, "{self}").map_err(|_| NumericDiagnosticBuildError::Formatting)?;
        debug_assert_eq!(text.len(), requested);
        Ok(text)
    }

    pub(super) fn try_render_charged(
        &self,
        reservation: &dyn DiagnosticReservation,
    ) -> Result<crate::RuntimeError, HostEffectAllocationError> {
        let message_bytes = self
            .requested_text_bytes()
            .ok_or(HostEffectAllocationError::Overflow)?;
        let identifier = READMATRIX_ERROR_NON_NUMERIC_TOKEN.identifier;
        let total = message_bytes
            .checked_add(identifier.map_or(0, str::len))
            .and_then(|bytes| bytes.checked_add(BUILTIN.len()))
            .ok_or(HostEffectAllocationError::Overflow)?;
        let claim = reservation.reserve_diagnostic_claim(total)?;
        let strings = ExactHostEffectDiagnosticStrings::render(
            total,
            message_bytes,
            self,
            identifier,
            BUILTIN,
            claim,
        )?;
        Ok(strings.into_error())
    }
}

impl fmt::Display for NumericTokenDiagnostic<'_> {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            output,
            "{PREFIX}{}{LINE}{}{COLUMN}{}",
            self.token, self.line, self.column
        )
    }
}

fn decimal_digits(mut number: usize) -> usize {
    let mut digits = 1;
    while number >= 10 {
        number /= 10;
        digits += 1;
    }
    digits
}

#[cfg(test)]
mod tests;
