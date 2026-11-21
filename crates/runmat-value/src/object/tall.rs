//! Typed, session-fenced deferred operations over retained host sources.

use std::path::PathBuf;
use std::sync::{Arc, Weak};

use runmat_types::{standard, BuiltinId, StaticClassIdentity};

use crate::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Operation {
    Identity,
    IsTabular,
    RowSuffix(usize),
}

#[derive(Clone, Debug)]
enum Source {
    InMemory(Value),
    WholeRowArrayDatastore(Value),
    FileDatastore {
        descriptor: Value,
        input_generation: Weak<()>,
        paths: Arc<[PathBuf]>,
        builtin_reader: Option<BuiltinId>,
    },
    ParquetDatastore {
        descriptor: Value,
        input_generation: Weak<()>,
        paths: Arc<[PathBuf]>,
    },
}

impl Source {
    fn retained_value(&self) -> &Value {
        match self {
            Self::InMemory(value) | Self::WholeRowArrayDatastore(value) => value,
            Self::FileDatastore { descriptor, .. } | Self::ParquetDatastore { descriptor, .. } => {
                descriptor
            }
        }
    }

    fn gathered_value(&self) -> Option<&Value> {
        match self {
            Self::InMemory(value) => Some(value),
            // Concatenating all same-class partitions along dimension one
            // yields the original source, regardless of ReadSize. This
            // immutable descriptor has no cursor or callbacks to replay.
            Self::WholeRowArrayDatastore(Value::Object(datastore)) => datastore.property("Data"),
            Self::WholeRowArrayDatastore(_)
            | Self::FileDatastore { .. }
            | Self::ParquetDatastore { .. } => None,
        }
    }
}

#[derive(Debug)]
pub struct DeferredTallPlan {
    session: Weak<()>,
    source: Source,
    source_class: Option<StaticClassIdentity>,
    operation: Operation,
}

/// The value layer admits the original plan and exposes its retained source.
/// Runtime executes row selection through its ordinary typed indexing owners.
pub enum DeferredTallEvaluation<'a> {
    Borrowed(&'a Value),
    Logical(bool),
    RowSuffix {
        source: &'a Value,
        count: usize,
    },
    FileDatastore {
        descriptor: &'a Value,
        input_generation: &'a Weak<()>,
        paths: &'a [PathBuf],
        builtin_reader: Option<&'a BuiltinId>,
        suffix_rows: Option<usize>,
    },
    ParquetDatastore {
        descriptor: &'a Value,
        input_generation: &'a Weak<()>,
        paths: &'a [PathBuf],
        suffix_rows: Option<usize>,
    },
}

impl DeferredTallPlan {
    pub fn in_memory(session: Weak<()>, source: Value, source_class: StaticClassIdentity) -> Self {
        Self {
            session,
            source: Source::InMemory(source),
            source_class: Some(source_class),
            operation: Operation::Identity,
        }
    }

    /// The caller must first authenticate the built-in row-wise descriptor and
    /// its same-class source. The stored descriptor is its captured value
    /// generation, independent of subsequent property replacement.
    pub fn whole_row_array_datastore(
        session: Weak<()>,
        source: Value,
        source_class: StaticClassIdentity,
    ) -> Self {
        Self {
            session,
            source: Source::WholeRowArrayDatastore(source),
            source_class: Some(source_class),
            operation: Operation::Identity,
        }
    }

    /// Retain a file-mode datastore descriptor. The producer
    /// authenticates the class, reader, and source generation before issuing
    /// a plan; execution still has to prove the exact live input authority.
    pub fn file_datastore(
        session: Weak<()>,
        descriptor: Value,
        input_generation: Weak<()>,
        paths: Vec<PathBuf>,
        builtin_reader: Option<BuiltinId>,
        uniform: bool,
    ) -> Self {
        Self {
            session,
            source: Source::FileDatastore {
                descriptor,
                input_generation,
                paths: paths.into(),
                builtin_reader,
            },
            source_class: (!uniform).then_some(standard::CELL),
            operation: Operation::Identity,
        }
    }

    /// Retain an authenticated Parquet descriptor and its immutable selection.
    pub fn parquet_datastore(
        session: Weak<()>,
        descriptor: Value,
        input_generation: Weak<()>,
        paths: Vec<PathBuf>,
        source_class: StaticClassIdentity,
    ) -> Self {
        Self {
            session,
            source: Source::ParquetDatastore {
                descriptor,
                input_generation,
                paths: paths.into(),
            },
            source_class: Some(source_class),
            operation: Operation::Identity,
        }
    }

    /// Internal planning operation. Public dispatch still needs a pinned
    /// reference result for the carrier and evaluation boundary.
    pub fn is_tabular_plan(&self) -> Option<Self> {
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: Some(self.underlying_class()?),
            operation: Operation::IsTabular,
        })
    }

    pub fn underlying_class(&self) -> Option<StaticClassIdentity> {
        match self.operation {
            Operation::Identity | Operation::RowSuffix(_) => self.source_class,
            Operation::IsTabular => Some(standard::LOGICAL),
        }
    }

    pub fn row_suffix_in(&self, session: &Weak<()>, count: usize) -> Option<Self> {
        if count == 0 || !self.belongs_to(session) {
            return None;
        }
        let operation = match self.operation {
            Operation::Identity => Operation::RowSuffix(count),
            Operation::RowSuffix(previous) => Operation::RowSuffix(previous.min(count)),
            // A positive row limit cannot change a scalar predicate result.
            Operation::IsTabular => Operation::IsTabular,
        };
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            operation,
        })
    }

    pub fn evaluation_in(&self, session: &Weak<()>) -> Option<DeferredTallEvaluation<'_>> {
        if !self.belongs_to(session) {
            return None;
        }
        if let Source::ParquetDatastore {
            descriptor,
            input_generation,
            paths,
        } = &self.source
        {
            let suffix_rows = match self.operation {
                Operation::Identity => None,
                Operation::RowSuffix(count) => Some(count),
                Operation::IsTabular => {
                    return Some(DeferredTallEvaluation::Logical(matches!(
                        self.source_class?,
                        standard::TABLE | standard::TIMETABLE
                    )));
                }
            };
            return Some(DeferredTallEvaluation::ParquetDatastore {
                descriptor,
                input_generation,
                paths,
                suffix_rows,
            });
        }
        if let Source::FileDatastore {
            descriptor,
            input_generation,
            paths,
            builtin_reader,
        } = &self.source
        {
            let suffix_rows = match self.operation {
                Operation::Identity => None,
                Operation::RowSuffix(count) => Some(count),
                Operation::IsTabular => {
                    return Some(DeferredTallEvaluation::Logical(matches!(
                        self.source_class?,
                        standard::TABLE | standard::TIMETABLE
                    )));
                }
            };
            return Some(DeferredTallEvaluation::FileDatastore {
                descriptor,
                input_generation,
                paths,
                builtin_reader: builtin_reader.as_ref(),
                suffix_rows,
            });
        }
        Some(match self.operation {
            Operation::Identity => DeferredTallEvaluation::Borrowed(self.source.gathered_value()?),
            Operation::IsTabular => DeferredTallEvaluation::Logical(matches!(
                self.source_class?,
                standard::TABLE | standard::TIMETABLE
            )),
            Operation::RowSuffix(count) => DeferredTallEvaluation::RowSuffix {
                source: self.source.gathered_value()?,
                count,
            },
        })
    }

    fn belongs_to(&self, session: &Weak<()>) -> bool {
        self.session.strong_count() > 0 && self.session.ptr_eq(session)
    }

    pub(super) fn source(&self) -> &Value {
        self.source.retained_value()
    }
}

impl PartialEq for DeferredTallPlan {
    fn eq(&self, other: &Self) -> bool {
        // A plan is an execution owner. Comparing plans must not evaluate or
        // traverse their source arrays.
        std::ptr::eq(self, other)
    }
}
