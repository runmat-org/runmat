//! Typed, session-fenced deferred operations over retained host sources.

use std::path::PathBuf;
use std::rc::Rc;
use std::sync::{Arc, Weak};

use runmat_types::{standard, BuiltinId, StaticClassIdentity};

use crate::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredTallStep {
    RowSuffix(usize),
    Unary(DeferredTallUnary),
    ExtractText(usize),
    /// Count pattern occurrences per element. The index names the retained
    /// pattern in the plan's selector list (shared with ExtractText).
    CountText {
        selector: usize,
        ignore_case: bool,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeferredTallUnary {
    Plus,
    Minus,
}

pub enum DeferredTallInput<'a> {
    Borrowed(&'a Value),
    Logical(bool),
}

#[derive(Clone, Debug)]
pub enum DeferredFileDatastoreLocation {
    Path(PathBuf),
    TerminalPattern { directory: PathBuf, name: String },
}

pub enum DeferredFileDatastoreOperation<'a> {
    Rows { suffix_rows: Option<usize> },
    ExtractText(&'a Value),
}

#[derive(Clone, Debug)]
enum Source {
    InMemory(Value),
    WholeRowArrayDatastore {
        descriptor: Value,
        read_size: std::num::NonZeroUsize,
    },
    FileDatastore {
        descriptor: Value,
        input_generation: Weak<()>,
        locations: Arc<[DeferredFileDatastoreLocation]>,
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
            Self::InMemory(value) => value,
            Self::WholeRowArrayDatastore { descriptor, .. }
            | Self::FileDatastore { descriptor, .. }
            | Self::ParquetDatastore { descriptor, .. } => descriptor,
        }
    }

    fn gathered_value(&self) -> Option<&Value> {
        match self {
            Self::InMemory(value) => Some(value),
            // Concatenating all same-class partitions along dimension one
            // yields the original source, regardless of ReadSize. This
            // immutable descriptor has no cursor or callbacks to replay.
            Self::WholeRowArrayDatastore {
                descriptor: Value::Object(datastore),
                ..
            } => datastore.property("Data"),
            Self::WholeRowArrayDatastore { .. }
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
    projected_logical: Option<bool>,
    steps: Vec<DeferredTallStep>,
    extract_selectors: Vec<Rc<Value>>,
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
    Pipeline {
        input: DeferredTallInput<'a>,
        steps: &'a [DeferredTallStep],
        extract_selectors: &'a [Rc<Value>],
        partition_rows: Option<std::num::NonZeroUsize>,
    },
    FileDatastore {
        descriptor: &'a Value,
        input_generation: &'a Weak<()>,
        locations: &'a [DeferredFileDatastoreLocation],
        builtin_reader: Option<&'a BuiltinId>,
        operation: DeferredFileDatastoreOperation<'a>,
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
            projected_logical: None,
            steps: Vec::new(),
            extract_selectors: Vec::new(),
        }
    }

    /// The caller must first authenticate the built-in row-wise descriptor and
    /// its same-class source. The stored descriptor is its captured value
    /// generation, independent of subsequent property replacement.
    pub fn whole_row_array_datastore(
        session: Weak<()>,
        source: Value,
        source_class: StaticClassIdentity,
        read_size: std::num::NonZeroUsize,
    ) -> Self {
        Self {
            session,
            source: Source::WholeRowArrayDatastore {
                descriptor: source,
                read_size,
            },
            source_class: Some(source_class),
            projected_logical: None,
            steps: Vec::new(),
            extract_selectors: Vec::new(),
        }
    }

    /// Retain a file-mode datastore descriptor. The producer
    /// authenticates the class, reader, and source generation before issuing
    /// a plan; execution still has to prove the exact live input authority.
    pub fn file_datastore(
        session: Weak<()>,
        descriptor: Value,
        input_generation: Weak<()>,
        locations: Vec<DeferredFileDatastoreLocation>,
        builtin_reader: Option<BuiltinId>,
        uniform: bool,
    ) -> Self {
        Self {
            session,
            source: Source::FileDatastore {
                descriptor,
                input_generation,
                locations: locations.into(),
                builtin_reader,
            },
            source_class: (!uniform).then_some(standard::CELL),
            projected_logical: None,
            steps: Vec::new(),
            extract_selectors: Vec::new(),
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
            projected_logical: None,
            steps: Vec::new(),
            extract_selectors: Vec::new(),
        }
    }

    /// Internal planning operation. Public dispatch still needs a pinned
    /// reference result for the carrier and evaluation boundary.
    pub fn is_tabular_plan(&self) -> Option<Self> {
        let underlying = self.underlying_class()?;
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            projected_logical: Some(
                underlying == standard::TABLE || underlying == standard::TIMETABLE,
            ),
            steps: Vec::new(),
            extract_selectors: Vec::new(),
        })
    }

    pub fn underlying_class(&self) -> Option<StaticClassIdentity> {
        let mut class = if self.projected_logical.is_some() {
            standard::LOGICAL
        } else {
            self.source_class?
        };
        for step in &self.steps {
            class = match step {
                DeferredTallStep::RowSuffix(_) => class,
                DeferredTallStep::Unary(_) if class == standard::LOGICAL => standard::DOUBLE,
                DeferredTallStep::Unary(_) => class,
                DeferredTallStep::ExtractText(_) if class == standard::CHAR => standard::CELL,
                DeferredTallStep::ExtractText(_) => class,
                DeferredTallStep::CountText { .. } => standard::DOUBLE,
            };
        }
        Some(class)
    }

    pub fn row_suffix_in(&self, session: &Weak<()>, count: usize) -> Option<Self> {
        if count == 0
            || !self.belongs_to(session)
            || (matches!(&self.source, Source::FileDatastore { .. })
                && !self.extract_selectors.is_empty())
        {
            return None;
        }
        let mut steps = self.steps.clone();
        // A positive row limit cannot change a projected scalar.
        if self.projected_logical.is_none() {
            if let Some(DeferredTallStep::RowSuffix(previous)) = steps.last_mut() {
                *previous = (*previous).min(count);
            } else {
                steps.push(DeferredTallStep::RowSuffix(count));
            }
        }
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            projected_logical: self.projected_logical,
            steps,
            extract_selectors: self.extract_selectors.clone(),
        })
    }

    pub fn unary_in(&self, session: &Weak<()>, operation: DeferredTallUnary) -> Option<Self> {
        if !self.belongs_to(session)
            || (self.projected_logical.is_none()
                && matches!(
                    &self.source,
                    Source::FileDatastore { .. } | Source::ParquetDatastore { .. }
                ))
        {
            return None;
        }
        let mut steps = self.steps.clone();
        steps.push(DeferredTallStep::Unary(operation));
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            projected_logical: self.projected_logical,
            steps,
            extract_selectors: self.extract_selectors.clone(),
        })
    }

    /// Defer text extraction from retained arrays or a file datastore. With
    /// a nonuniform datastore each reader result is one cell in a column,
    /// regardless of the shape returned by the reader; with UniformRead=true
    /// the reads concatenate vertically into one text column first.
    pub fn extract_text_in(&self, session: &Weak<()>, selector: Value) -> Option<Self> {
        let supported = match &self.source {
            Source::InMemory(_) | Source::WholeRowArrayDatastore { .. } => matches!(
                self.underlying_class(),
                Some(standard::STRING | standard::CHAR | standard::CELL)
            ),
            Source::FileDatastore { .. } => self.steps.is_empty(),
            _ => false,
        };
        if !self.belongs_to(session)
            || self.projected_logical.is_some()
            || !supported
            || self
                .steps
                .iter()
                .any(|step| matches!(step, DeferredTallStep::Unary(_)))
        {
            return None;
        }
        let mut steps = self.steps.clone();
        let mut extract_selectors = self.extract_selectors.clone();
        steps.push(DeferredTallStep::ExtractText(extract_selectors.len()));
        extract_selectors.push(Rc::new(selector));
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            projected_logical: None,
            steps,
            extract_selectors,
        })
    }

    /// Defer `count` over retained string or cell text, including a row-wise
    /// arrayDatastore over such text. The result is a tall double array of
    /// the same size as the text.
    pub fn count_text_in(
        &self,
        session: &Weak<()>,
        pattern: Value,
        ignore_case: bool,
    ) -> Option<Self> {
        let supported = matches!(
            &self.source,
            Source::InMemory(_) | Source::WholeRowArrayDatastore { .. }
        ) && matches!(
            self.underlying_class(),
            Some(standard::STRING | standard::CELL)
        );
        if !self.belongs_to(session) || self.projected_logical.is_some() || !supported {
            return None;
        }
        let mut steps = self.steps.clone();
        let mut extract_selectors = self.extract_selectors.clone();
        steps.push(DeferredTallStep::CountText {
            selector: extract_selectors.len(),
            ignore_case,
        });
        extract_selectors.push(Rc::new(pattern));
        Some(Self {
            session: self.session.clone(),
            source: self.source.clone(),
            source_class: self.source_class,
            projected_logical: None,
            steps,
            extract_selectors,
        })
    }

    pub fn evaluation_in(&self, session: &Weak<()>) -> Option<DeferredTallEvaluation<'_>> {
        if !self.belongs_to(session) {
            return None;
        }
        let suffix = || match self.steps.as_slice() {
            [] => Some(None),
            [DeferredTallStep::RowSuffix(count)] => Some(Some(*count)),
            _ => None,
        };
        if let (
            Source::ParquetDatastore {
                descriptor,
                input_generation,
                paths,
            },
            None,
        ) = (&self.source, self.projected_logical)
        {
            return Some(DeferredTallEvaluation::ParquetDatastore {
                descriptor,
                input_generation,
                paths,
                suffix_rows: suffix()?,
            });
        }
        if let (
            Source::FileDatastore {
                descriptor,
                input_generation,
                locations,
                builtin_reader,
                ..
            },
            None,
        ) = (&self.source, self.projected_logical)
        {
            let operation = match self.steps.as_slice() {
                [DeferredTallStep::ExtractText(index)] => {
                    DeferredFileDatastoreOperation::ExtractText(
                        self.extract_selectors.get(*index)?.as_ref(),
                    )
                }
                _ => DeferredFileDatastoreOperation::Rows {
                    suffix_rows: suffix()?,
                },
            };
            return Some(DeferredTallEvaluation::FileDatastore {
                descriptor,
                input_generation,
                locations,
                builtin_reader: builtin_reader.as_ref(),
                operation,
            });
        }
        Some(match (self.projected_logical, self.steps.as_slice()) {
            (None, []) => DeferredTallEvaluation::Borrowed(self.source.gathered_value()?),
            (Some(value), []) => DeferredTallEvaluation::Logical(value),
            (None, [DeferredTallStep::RowSuffix(count)]) => DeferredTallEvaluation::RowSuffix {
                source: self.source.gathered_value()?,
                count: *count,
            },
            (projected_logical, steps) => DeferredTallEvaluation::Pipeline {
                input: match projected_logical {
                    Some(value) => DeferredTallInput::Logical(value),
                    None => DeferredTallInput::Borrowed(self.source.gathered_value()?),
                },
                steps,
                extract_selectors: &self.extract_selectors,
                partition_rows: match &self.source {
                    Source::WholeRowArrayDatastore { read_size, .. } => Some(*read_size),
                    _ => None,
                },
            },
        })
    }

    fn belongs_to(&self, session: &Weak<()>) -> bool {
        self.session.strong_count() > 0 && self.session.ptr_eq(session)
    }

    pub(super) fn retained_value_at(&self, index: usize) -> Option<&Value> {
        match index {
            0 => Some(self.source.retained_value()),
            index => self.extract_selectors.get(index - 1).map(AsRef::as_ref),
        }
    }

    pub(super) fn for_each_retained_value<'a>(&'a self, mut visit: impl FnMut(&'a Value)) {
        visit(self.source.retained_value());
        for selector in &self.extract_selectors {
            visit(selector);
        }
    }
}

impl PartialEq for DeferredTallPlan {
    fn eq(&self, other: &Self) -> bool {
        // A plan is an execution owner. Comparing plans must not evaluate or
        // traverse their source arrays.
        std::ptr::eq(self, other)
    }
}
