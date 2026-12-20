#[cfg(any(feature = "plot-core", test))]
use crate::execution::{CpuCooperationBudget, ExecutionServiceError};

use super::KeyAtom;

mod builder;
use builder::{BuildProgress, GroupIndexBuilder};

/// The semantic group grammar and execution service remain separate failure
/// domains. Callers adapt each at their public builtin boundary.
#[cfg(any(feature = "plot-core", test))]
#[derive(Debug)]
pub(crate) enum GroupIndexBuildError {
    Invalid(String),
    Service(ExecutionServiceError),
}

/// A tuple key; each component retains its typed identity until presentation.
pub(crate) type GroupKey = Vec<KeyAtom>;

/// The ordering contract selected by the builtin accepting the grouping value.
#[derive(Clone, Debug)]
pub(crate) enum KeyOrder {
    Sorted,
    FirstAppearance,
    Explicit(Vec<GroupKey>),
}

/// A deterministic index over nonmissing grouping observations.
#[derive(Clone, Debug)]
pub(crate) struct GroupIndex {
    pub(crate) ids: Vec<f64>,
    pub(crate) keys: Vec<GroupKey>,
    pub(crate) first_rows: Vec<Option<usize>>,
    pub(crate) row_groups: Vec<Vec<usize>>,
}

impl GroupIndex {
    pub(crate) fn build(rows: Vec<Option<GroupKey>>, order: KeyOrder) -> Result<Self, String> {
        Self::build_from_builder(GroupIndexBuilder::new(rows, order))
    }

    /// The synchronous and cooperative drivers run the same bounded exact-key
    /// state machine; neither driver enters a nested executor.
    #[cfg(any(feature = "plot-core", test))]
    pub(crate) async fn build_cooperative(
        rows: Vec<Option<GroupKey>>,
        order: KeyOrder,
        budget: Option<&mut CpuCooperationBudget>,
    ) -> Result<Self, GroupIndexBuildError> {
        let mut builder = GroupIndexBuilder::new(rows, order);
        let Some(budget) = budget else {
            return Self::build_from_builder(builder).map_err(GroupIndexBuildError::Invalid);
        };
        budget
            .checkpoint(0)
            .await
            .map_err(GroupIndexBuildError::Service)?;
        loop {
            let mut units = 0;
            match builder
                .step(Some(&mut units))
                .map_err(GroupIndexBuildError::Invalid)?
            {
                BuildProgress::Work => budget
                    .checkpoint(units)
                    .await
                    .map_err(GroupIndexBuildError::Service)?,
                BuildProgress::Complete(index) => return Ok(index),
            }
        }
    }

    fn build_from_builder(mut builder: GroupIndexBuilder) -> Result<Self, String> {
        loop {
            match builder.step(None)? {
                BuildProgress::Work => {}
                BuildProgress::Complete(index) => return Ok(index),
            }
        }
    }
}

#[cfg(test)]
mod tests;
