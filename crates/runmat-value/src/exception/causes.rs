use std::fmt;

use runmat_async::runtime_error::{
    AuthoredExceptionCauseOwner, RuntimeError, SharedAuthoredExceptionCauses,
};

use super::MException;

#[derive(Clone, Default)]
pub struct ExceptionCauses(Option<SharedAuthoredExceptionCauses<Records>>);

struct Records {
    values: Vec<MException>,
    depth: u16,
    nodes: u64,
}

/// Build one ordered cause list in ordinary allocation policy. Codec
/// continuations move one already reconstructed exception at a time.
pub struct UnboundedExceptionCausesBuilder {
    records: Records,
}

impl UnboundedExceptionCausesBuilder {
    pub fn with_capacity(count: usize) -> Result<Self, ExceptionCauseError> {
        let limits = runmat_execution::value::ValueLimits::default();
        if u64::try_from(count).map_or(true, |count| count >= limits.max_nodes) {
            return Err(ExceptionCauseError::Limit);
        }
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| ExceptionCauseError::Allocation)?;
        Ok(Self {
            records: Records {
                values,
                depth: 0,
                nodes: 1,
            },
        })
    }

    pub fn try_push(&mut self, child: MException) -> Result<(), ExceptionCauseError> {
        let limits = runmat_execution::value::ValueLimits::default();
        let depth = self.records.depth.max(
            child
                .causes
                .depth()
                .checked_add(1)
                .ok_or(ExceptionCauseError::Limit)?,
        );
        let nodes = self
            .records
            .nodes
            .checked_add(child.causes.nodes())
            .ok_or(ExceptionCauseError::Limit)?;
        if depth > limits.max_depth || nodes > limits.max_nodes {
            return Err(ExceptionCauseError::Limit);
        }
        self.records
            .values
            .try_reserve(1)
            .map_err(|_| ExceptionCauseError::Allocation)?;
        self.records.values.push(child);
        self.records.depth = depth;
        self.records.nodes = nodes;
        Ok(())
    }

    pub fn finish(self) -> ExceptionCauses {
        if self.records.values.is_empty() {
            return ExceptionCauses::default();
        }
        ExceptionCauses(Some(SharedAuthoredExceptionCauses::new(self.records)))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExceptionCauseError {
    Limit,
    Allocation,
}

impl fmt::Display for ExceptionCauseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Limit => "exception cause tree exceeds the supported depth or element limit",
            Self::Allocation => "could not allocate the authored exception cause list",
        })
    }
}

impl std::error::Error for ExceptionCauseError {}

impl ExceptionCauses {
    pub fn from_runtime_error(error: Option<&RuntimeError>) -> Self {
        Self(
            error
                .and_then(RuntimeError::authored_exception_causes)
                .and_then(AuthoredExceptionCauseOwner::downcast),
        )
    }

    pub fn retain_in_error(self, error: RuntimeError) -> RuntimeError {
        error.with_authored_exception_causes(self.0.map(AuthoredExceptionCauseOwner::retain))
    }

    pub fn as_slice(&self) -> &[MException] {
        self.0
            .as_ref()
            .map_or(&[], |records| records.values.as_slice())
    }

    pub(super) fn append_unbounded(&self, child: MException) -> Result<Self, ExceptionCauseError> {
        let old = self.as_slice();
        let len = old.len().checked_add(1).ok_or(ExceptionCauseError::Limit)?;
        let mut builder = UnboundedExceptionCausesBuilder::with_capacity(len)?;
        builder.records.values.extend_from_slice(old);
        builder.records.depth = self.depth();
        builder.records.nodes = self.nodes();
        builder.try_push(child)?;
        Ok(builder.finish())
    }

    fn depth(&self) -> u16 {
        self.0.as_ref().map_or(0, |records| records.depth)
    }

    // The current exception itself counts as a node even when it has no
    // attached cause records.
    fn nodes(&self) -> u64 {
        self.0.as_ref().map_or(1, |records| records.nodes)
    }
}

impl fmt::Debug for ExceptionCauses {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ExceptionCauses")
            .field("len", &self.as_slice().len())
            .field("depth", &self.depth())
            .finish()
    }
}

impl PartialEq for ExceptionCauses {
    fn eq(&self, other: &Self) -> bool {
        match (&self.0, &other.0) {
            (Some(first), Some(second)) => {
                SharedAuthoredExceptionCauses::ptr_eq(first, second)
                    || first.values == second.values
            }
            (None, None) => true,
            _ => false,
        }
    }
}
