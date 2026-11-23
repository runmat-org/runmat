//! Regular-expression compilation funded by the caller's host allocation owner.
//!
//! An unbounded workspace compiles with the engine defaults. A finite
//! (managed) workspace precharges a scratch peak that covers the compiled
//! automata and their search caches, then compiles with engine size limits
//! no larger than that charge. When the expression needs larger automata, the
//! limit grows by a factor of four and the larger peak is admitted again, so
//! the ceiling follows the session's admitted budget. The charge stays held
//! for as long as the compiled expression lives.

use crate::context::host_allocation::{
    HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use crate::BuiltinResult;
use regex::{Regex, RegexBuilder};

/// First automaton size limit tried in a finite workspace.
const INITIAL_LIMIT: u64 = 32 * 1024;
/// The engine's default compiled-size limit. An unbounded workspace reports
/// the same "too large" error past this size, so a finite one does too.
const MAX_LIMIT: u64 = 10 * (1 << 20);
/// Bounded backtracker visited-set capacity (engine default).
const BACKTRACK_VISITED_BYTES: u64 = 256 * 1024;
/// Parser, translator and expression-text scratch per source byte.
const SOURCE_SCRATCH_PER_BYTE: u64 = 64;
/// Minimum parse scratch for one typed expression (lowered Unicode classes).
const PARSE_SCRATCH_FLOOR: u64 = 64 * 1024;

/// A compiled expression and, in a finite workspace, the receipt that funds it.
pub(crate) struct AdmittedRegex {
    regex: Regex,
    _scratch: Option<HostAllocationReceipt>,
}

impl AdmittedRegex {
    pub(crate) fn regex(&self) -> &Regex {
        &self.regex
    }
}

/// The scratch peak for one expression, admitted before its text is built.
/// `admit` reserves through the caller's original owner; `allocation` maps
/// an owner failure to the caller's error.
pub(crate) struct RegexAdmission<Admit, Allocation> {
    managed: bool,
    limit: u64,
    source: usize,
    receipt: Option<HostAllocationReceipt>,
    admit: Admit,
    allocation: Allocation,
}

impl<Admit, Allocation> RegexAdmission<Admit, Allocation>
where
    Admit: FnMut(HostAllocationPlan) -> BuiltinResult<Option<HostAllocationReceipt>>,
    Allocation: Fn(HostAllocationError) -> crate::RuntimeError,
{
    /// `source_bytes` estimates the expression text from the caller's
    /// pattern sources. An unbounded workspace (`managed == false`) admits
    /// nothing and compiles with the engine defaults.
    pub(crate) fn begin(
        source_bytes: usize,
        managed: bool,
        admit: Admit,
        allocation: Allocation,
    ) -> BuiltinResult<Self> {
        let mut admission = Self {
            managed,
            limit: INITIAL_LIMIT,
            source: source_bytes,
            receipt: None,
            admit,
            allocation,
        };
        if managed {
            admission.readmit()?;
        }
        Ok(admission)
    }

    fn readmit(&mut self) -> BuiltinResult<()> {
        self.receipt = None;
        let plan = scratch_peak_bytes(self.limit, self.source)
            .and_then(|bytes| HostAllocationPlan::new(bytes, 0))
            .map_err(&self.allocation)?;
        self.receipt = (self.admit)(plan)?;
        Ok(())
    }

    /// Compile within the admitted peak. Typed expressions can expand when
    /// their classes are lowered, so text longer than the estimate is
    /// admitted again before compilation. An automaton larger than the
    /// current limit grows the limit by four and admits the larger peak.
    pub(crate) fn compile(
        mut self,
        expression: &str,
        case_insensitive: bool,
        syntax: impl Fn(regex::Error) -> crate::RuntimeError,
    ) -> BuiltinResult<AdmittedRegex> {
        let mut builder = RegexBuilder::new(expression);
        builder.case_insensitive(case_insensitive);
        if !self.managed {
            return Ok(AdmittedRegex {
                regex: builder.build().map_err(syntax)?,
                _scratch: None,
            });
        }
        if expression.len() > self.source {
            self.source = expression.len();
            self.readmit()?;
        }
        loop {
            let bytes = usize::try_from(self.limit)
                .map_err(|_| (self.allocation)(HostAllocationError::Overflow))?;
            match builder.size_limit(bytes).dfa_size_limit(bytes).build() {
                Ok(regex) => {
                    return Ok(AdmittedRegex {
                        regex,
                        _scratch: self.receipt.take(),
                    })
                }
                Err(regex::Error::CompiledTooBig(_)) if self.limit < MAX_LIMIT => {
                    self.limit = (self.limit * 4).min(MAX_LIMIT);
                    self.readmit()?;
                }
                Err(error) => return Err(syntax(error)),
            }
        }
    }
}

/// Transient parser and translator scratch for lowering `source_bytes` of
/// authored expression text. Lowered Unicode classes can be large even for
/// short sources, so the charge has a floor.
pub(crate) fn parse_scratch_bytes(source_bytes: usize) -> Result<u64, HostAllocationError> {
    u64::try_from(source_bytes)
        .ok()
        .and_then(|bytes| bytes.checked_mul(SOURCE_SCRATCH_PER_BYTE))
        .and_then(|bytes| bytes.checked_add(PARSE_SCRATCH_FLOOR))
        .ok_or(HostAllocationError::Overflow)
}

/// Upper bound on live engine memory for one compiled expression with
/// automaton limit `limit`: forward and reverse NFAs and the one-pass DFA
/// (each at most `limit`), forward and reverse lazy DFA caches (each at most
/// `limit`), a PikeVM cache no larger than its NFA, the backtracker's visited
/// set, and scratch proportional to the source text during compilation.
fn scratch_peak_bytes(limit: u64, source_bytes: usize) -> Result<u64, HostAllocationError> {
    let source = parse_scratch_bytes(source_bytes)?;
    limit
        .checked_mul(6)
        .and_then(|bytes| bytes.checked_add(BACKTRACK_VISITED_BYTES))
        .and_then(|bytes| bytes.checked_add(source))
        .ok_or(HostAllocationError::Overflow)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile_managed(
        estimate: usize,
        expression: &str,
        plans: &mut Vec<u64>,
    ) -> BuiltinResult<AdmittedRegex> {
        RegexAdmission::begin(
            estimate,
            true,
            |plan: HostAllocationPlan| {
                plans.push(plan.scratch_peak_bytes());
                Ok(None)
            },
            |error| crate::build_runtime_error(format!("{error:?}")).build(),
        )?
        .compile(expression, false, |error| {
            crate::build_runtime_error(error.to_string()).build()
        })
    }

    #[test]
    fn finite_compilation_admits_one_peak_for_small_expressions() {
        let mut plans = Vec::new();
        let expression = r"(Height|Width)_\d+";
        let regex = compile_managed(expression.len(), expression, &mut plans).expect("compiles");
        assert!(regex.regex().is_match("Width_12"));
        assert_eq!(
            plans,
            [scratch_peak_bytes(INITIAL_LIMIT, expression.len()).unwrap()]
        );
    }

    #[test]
    fn finite_compilation_readmits_expanded_expression_text() {
        let mut plans = Vec::new();
        let expanded = "x".repeat(300);
        let regex = compile_managed(4, &expanded, &mut plans).expect("compiles");
        assert!(regex.regex().is_match(&expanded));
        assert_eq!(
            plans,
            [
                scratch_peak_bytes(INITIAL_LIMIT, 4).unwrap(),
                scratch_peak_bytes(INITIAL_LIMIT, 300).unwrap()
            ]
        );
    }

    #[test]
    fn finite_compilation_grows_the_admitted_limit_for_large_automata() {
        let mut plans = Vec::new();
        let regex = compile_managed(7, r"\w{200}", &mut plans).expect("compiles");
        assert!(plans.len() > 1, "{plans:?}");
        assert!(plans.windows(2).all(|pair| pair[0] < pair[1]));
        assert!(regex.regex().is_match(&"a".repeat(200)));
    }

    #[test]
    fn finite_compilation_reports_the_engine_ceiling() {
        let mut plans = Vec::new();
        let error = compile_managed(10, r"\w{100000}", &mut plans)
            .err()
            .expect("too large");
        assert!(error.to_string().contains("exceeds size limit"), "{error}");
        assert_eq!(
            plans.last().copied(),
            Some(scratch_peak_bytes(MAX_LIMIT, 10).unwrap())
        );
    }

    #[test]
    fn unbounded_compilation_admits_nothing() {
        let mut admitted = 0;
        let regex = RegexAdmission::begin(
            2,
            false,
            |_| {
                admitted += 1;
                Ok(None)
            },
            |error| crate::build_runtime_error(format!("{error:?}")).build(),
        )
        .unwrap()
        .compile(r"\w{200}", false, |error| {
            crate::build_runtime_error(error.to_string()).build()
        })
        .unwrap();
        assert!(regex.regex().is_match(&"b".repeat(200)));
        assert_eq!(admitted, 0);
    }

    #[test]
    fn finite_admission_denial_stops_compilation() {
        let error = RegexAdmission::begin(
            2,
            true,
            |_| Err(crate::build_runtime_error("denied").build()),
            |error| crate::build_runtime_error(format!("{error:?}")).build(),
        )
        .err()
        .expect("denied");
        assert_eq!(error.to_string(), "denied");
    }
}
