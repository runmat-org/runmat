use crate::runtime_error::semantic_error;
use crate::RuntimeError;
use runmat_value::Value;

mod control;
pub(crate) mod endpoint;
mod path;

pub use endpoint::{PreparedSequenceEndpoint, SequenceEndpointSpec};
pub use path::{
    assignment_container_in_context, AssignmentStepSpec, PreparedSequenceDestination,
    SequenceDestinationBuilder,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DestinationCardinality {
    Fixed,
    Discard,
    Sequence(usize),
}

impl DestinationCardinality {
    const fn count(self) -> usize {
        match self {
            Self::Fixed | Self::Discard => 1,
            Self::Sequence(count) => count,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DestinationRange {
    start: usize,
    len: usize,
}

impl DestinationRange {
    pub const fn start(self) -> usize {
        self.start
    }

    pub const fn len(self) -> usize {
        self.len
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DestinationLayout {
    ranges: Vec<DestinationRange>,
    total: usize,
}

impl DestinationLayout {
    pub fn new(
        cardinalities: impl IntoIterator<Item = DestinationCardinality>,
    ) -> Result<Self, RuntimeError> {
        let mut ranges = Vec::new();
        let mut total = 0usize;
        for cardinality in cardinalities {
            let len = cardinality.count();
            ranges.push(DestinationRange { start: total, len });
            total = total.checked_add(len).ok_or_else(|| {
                semantic_error(
                    "DestinationCardinalityOverflow",
                    "output destination cardinality exceeds the supported limit",
                )
            })?;
        }
        Ok(Self { ranges, total })
    }

    pub const fn total(&self) -> usize {
        self.total
    }

    pub fn ranges(&self) -> &[DestinationRange] {
        &self.ranges
    }

    pub fn distribute(self, mut values: Vec<Value>) -> Result<Vec<Vec<Value>>, RuntimeError> {
        if values.len() < self.total {
            return Err(semantic_error(
                "CommaSeparatedListOutputShortage",
                format!(
                    "sequence assignment requires exactly one value per destination element (expected {}, received {})",
                    self.total, values.len()
                ),
            ));
        }
        values.truncate(self.total);
        let mut remaining = values.into_iter();
        self.ranges
            .into_iter()
            .map(|range| Ok(remaining.by_ref().take(range.len).collect()))
            .collect()
    }
}

#[cfg(test)]
mod tests;
