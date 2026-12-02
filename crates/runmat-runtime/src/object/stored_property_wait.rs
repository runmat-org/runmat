//! Observe an exact admitted stored property without invoking code under GC.

use crate::builtins::common::shape::array_shapes_equal;
use crate::builtins::logical::rel::isequal::{
    equal_sequence, equal_structure_fields, values_equal,
};
use crate::call::BuiltinArguments;
use crate::class_registry::SelectedReceiverView;
use crate::{RuntimeError, Value};
use futures::task::AtomicWaker;
use runmat_types::MemberAccess;
use runmat_value::{
    CharArray, ComplexTensor, IntValue, LogicalArray, ObjectInstance, SharedShape, StringArray,
    StringElement, Tensor,
};
use std::future::poll_fn;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::task::Poll;

fn unavailable(detail: &'static str) -> RuntimeError {
    crate::build_runtime_error(detail)
        .with_builtin("waitfor")
        .with_identifier("RunMat:waitfor:StoredPropertyUnavailable")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

/// Only immutable, shallow-clone host owners cross the collector observer
/// boundary. No retained managed Value, handle, callback or resident token.
#[derive(Clone)]
enum HostValue {
    Real(f64),
    Integer(IntValue),
    Logical(bool),
    Complex(f64, f64),
    Dense(Tensor),
    LogicalArray(LogicalArray),
    ComplexArray(ComplexTensor),
    Characters(CharArray),
    String(StringElement),
    Strings(StringArray),
}

impl HostValue {
    fn supported(value: &Value) -> bool {
        match value {
            Value::Num(_)
            | Value::Int(_)
            | Value::Bool(_)
            | Value::Complex(..)
            | Value::Tensor(_)
            | Value::LogicalArray(_)
            | Value::ComplexTensor(_)
            | Value::String(_) => true,
            Value::CharArray(value) => value.data_owner().is_shallow_clone(),
            Value::StringArray(value) => value.data_owner().is_shallow_clone(),
            _ => false,
        }
    }

    fn capture(value: &Value) -> Option<Self> {
        if !Self::supported(value) {
            return None;
        }
        Some(match value {
            Value::Num(value) => Self::Real(*value),
            Value::Int(value) => Self::Integer(value.clone()),
            Value::Bool(value) => Self::Logical(*value),
            Value::Complex(real, imag) => Self::Complex(*real, *imag),
            Value::Tensor(value) => Self::Dense(value.clone()),
            Value::LogicalArray(value) => Self::LogicalArray(value.clone()),
            Value::ComplexTensor(value) => Self::ComplexArray(value.clone()),
            Value::CharArray(value) => Self::Characters(value.clone()),
            Value::String(value) => Self::String(value.clone()),
            Value::StringArray(value) => Self::Strings(value.clone()),
            _ => unreachable!("supported host structures"),
        })
    }

    fn matches(&self, value: &Value) -> bool {
        let expected = match self.clone() {
            Self::Real(value) => Value::Num(value),
            Self::Integer(value) => Value::Int(value),
            Self::Logical(value) => Value::Bool(value),
            Self::Complex(real, imag) => Value::Complex(real, imag),
            Self::Dense(value) => Value::Tensor(value),
            Self::LogicalArray(value) => Value::LogicalArray(value),
            Self::ComplexArray(value) => Value::ComplexTensor(value),
            Self::Characters(value) => Value::CharArray(value),
            Self::String(value) => Value::String(value),
            Self::Strings(value) => Value::StringArray(value),
        };
        values_equal(&expected, value, false)
    }
}

/// Keep structural payloads independent of GC and executor-local Values.
/// Immutable host leaves retain their physical owners; only the aggregate
/// shape/field traversal is projected, once, before acquiring the read guard.
enum HostStructural {
    Leaf(HostValue),
    Cell(SharedShape, Vec<HostStructural>),
    Struct(Vec<(String, HostStructural)>),
    StructArray(SharedShape, Vec<(String, Vec<HostStructural>)>),
}

// Keep comparator recursion small enough for a native/Wasm execution stack
// while the collector's borrowing gate is held.
const MAX_STRUCTURAL_NESTING: usize = 64;

impl HostStructural {
    fn capture(value: &Value, remaining: usize) -> Option<Self> {
        if let Some(leaf) = HostValue::capture(value) {
            return Some(Self::Leaf(leaf));
        }
        let child = remaining.checked_sub(1)?;
        let sequence = |items: &[Value]| {
            items
                .iter()
                .map(|item| Self::capture(item, child))
                .collect::<Option<Vec<_>>>()
        };
        match value {
            Value::Cell(cell) => Some(Self::Cell(cell.shape.clone(), sequence(cell.data())?)),
            Value::Struct(record) => record
                .fields
                .iter()
                .map(|(name, item)| Some((name.to_owned(), Self::capture(item, child)?)))
                .collect::<Option<Vec<_>>>()
                .map(Self::Struct),
            Value::StructArray(records) => Some(Self::StructArray(
                records.shape_owner().clone(),
                records
                    .field_names()
                    .map(|name| Some((name.to_owned(), sequence(records.field_values(name)?)?)))
                    .collect::<Option<Vec<_>>>()?,
            )),
            _ => None,
        }
    }

    fn supports(value: &Value, remaining: usize) -> bool {
        if HostValue::supported(value) {
            return true;
        }
        let Some(child) = remaining.checked_sub(1) else {
            return false;
        };
        let sequence = |items: &[Value]| items.iter().all(|item| Self::supports(item, child));
        match value {
            Value::Cell(cell) => sequence(cell.data()),
            Value::Struct(record) => record
                .fields
                .values()
                .all(|item| Self::supports(item, child)),
            Value::StructArray(records) => records
                .field_names()
                .all(|name| records.field_values(name).is_some_and(sequence)),
            _ => false,
        }
    }

    fn matches(&self, value: &Value) -> bool {
        match (self, value) {
            (Self::Leaf(leaf), value) if HostValue::supported(value) => leaf.matches(value),
            (Self::Cell(shape, values), Value::Cell(cell)) => {
                array_shapes_equal(shape.as_slice(), cell.shape.as_slice())
                    && equal_sequence(values, cell.data(), Self::matches)
            }
            (Self::Struct(fields), Value::Struct(record)) => equal_structure_fields(
                fields.iter().map(|(name, value)| (name.as_str(), value)),
                record.fields.len(),
                |name| record.fields.get(name),
                Self::matches,
            ),
            (Self::StructArray(shape, fields), Value::StructArray(records)) => {
                array_shapes_equal(shape.as_slice(), records.shape())
                    && equal_structure_fields(
                        fields.iter().map(|(name, values)| (name.as_str(), values)),
                        records.field_names().len(),
                        |name| records.field_values(name),
                        |values, actual| equal_sequence(values, actual, Self::matches),
                    )
            }
            _ => false,
        }
    }
}

#[derive(Clone)]
pub(super) struct PropertyCondition {
    name: Arc<str>,
    expected: Option<Arc<HostStructural>>,
}

#[derive(Clone, Copy)]
enum Declaration {
    Stored,
    Dynamic,
}

impl PropertyCondition {
    pub(super) fn prepare(arguments: &BuiltinArguments) -> Result<Option<Self>, RuntimeError> {
        let Some(property) = arguments.get(1) else {
            return Ok(None);
        };
        let name: Option<Arc<str>> = match property {
            Value::String(text) => text.as_str().map(Arc::from),
            Value::StringArray(values) if values.data().len() == 1 => {
                values.data()[0].as_str().map(Arc::from)
            }
            Value::CharArray(text) => text.try_row_string().ok().flatten().map(Arc::from),
            _ => None,
        };
        let name = name
            .filter(|name| !name.is_empty())
            .ok_or_else(|| unavailable("waitfor: expected an exact, nonempty property name"))?;
        super::handle_validity::require_language_property(&name)?;
        let expected = arguments
            .get(2)
            .map(|value| {
                HostStructural::capture(value, MAX_STRUCTURAL_NESTING)
                    .map(Arc::new)
                    .ok_or_else(|| {
                        unavailable(
                            "waitfor: comparison value needs immutable host data without handles",
                        )
                    })
            })
            .transpose()?;
        Ok(Some(Self { name, expected }))
    }

    pub(super) fn name(&self) -> &str {
        &self.name
    }

    pub(super) fn has_expected(&self) -> bool {
        self.expected.is_some()
    }

    /// The getter result of a dependent property already equals the target.
    pub(super) fn expected_matches(&self, value: &Value) -> bool {
        self.expected
            .as_ref()
            .is_some_and(|expected| expected.matches(value))
    }

    /// `Ok(None)`: the stored value already equals the target. A name that
    /// is not a public property follows waitfor.html: "If the specified
    /// property name is invalid, execution remains blocked" (deletion and
    /// cancellation still end the wait).
    pub(super) fn register(
        &self,
        target: &runmat_gc::GcValueRef<'_>,
        object: &ObjectInstance,
        selected: Option<&SelectedReceiverView>,
    ) -> Result<Option<PropertyWait>, RuntimeError> {
        let selected = selected.ok_or_else(|| {
            unavailable("waitfor: the property needs an exact selected class definition")
        })?;
        let declaration = match selected
            .receiver_property(object.class_name(), &self.name.as_ref().into())
        {
            Some((entry, _))
                if !entry.is_static
                    && !entry.is_constant
                    && entry.get_access == MemberAccess::Public =>
            {
                if entry.is_dependent {
                    return self.register_dependent(target);
                }
                Declaration::Stored
            }
            None if public_dynamic_definition(object, &self.name).is_some() => Declaration::Dynamic,
            None if object.dynamic_property(&self.name).is_some_and(|entry| {
                entry.dependent && entry.get_access == MemberAccess::Public
            }) =>
            {
                return self.register_dependent(target);
            }
            _ => return Ok(Some(PropertyWait::Blocked)),
        };
        let initial = object
            .property(&self.name)
            .filter(|value| HostStructural::supports(value, MAX_STRUCTURAL_NESTING))
            .ok_or_else(|| {
                unavailable(
                    "waitfor: the stored property needs immutable host data without handles",
                )
            })?;
        if self
            .expected
            .as_ref()
            .is_some_and(|expected| expected.matches(initial))
        {
            return Ok(None);
        }
        let watcher = Arc::new(StoredPropertyWatch {
            condition: self.clone(),
            declaration,
            terminal: AtomicU8::new(StoredPropertyWatch::PENDING),
            waker: AtomicWaker::new(),
        });
        let observer: Arc<dyn runmat_gc::GcValueCommitObserver> = watcher.clone();
        target.observe_commits(&observer).map_err(|_| {
            unavailable("waitfor: the original property allocation is no longer available")
        })?;
        Ok(Some(PropertyWait::Stored(watcher)))
    }

    fn register_dependent(
        &self,
        target: &runmat_gc::GcValueRef<'_>,
    ) -> Result<Option<PropertyWait>, RuntimeError> {
        let commits = Arc::new(ObjectCommits::default());
        let observer: Arc<dyn runmat_gc::GcValueCommitObserver> = commits.clone();
        target.observe_commits(&observer).map_err(|_| {
            unavailable("waitfor: the original property allocation is no longer available")
        })?;
        Ok(Some(PropertyWait::Dependent(commits)))
    }
}

/// How an admitted property condition is observed.
pub(super) enum PropertyWait {
    /// Public stored or dynamic data, compared in the commit observer.
    Stored(Arc<StoredPropertyWatch>),
    /// A dependent property: the wait re-runs its getter after each commit
    /// to the object (the observer cannot run user code).
    Dependent(Arc<ObjectCommits>),
    /// An invalid property name: only deletion or cancellation ends it.
    Blocked,
}

/// Counts committed stores to the original object.
#[derive(Default)]
pub(super) struct ObjectCommits {
    count: std::sync::atomic::AtomicU64,
    waker: AtomicWaker,
}

impl ObjectCommits {
    pub(super) fn count(&self) -> u64 {
        self.count.load(Ordering::Acquire)
    }

    /// Resolve with the new count once a commit after `seen` has published.
    pub(super) async fn after(&self, seen: u64) -> u64 {
        poll_fn(|cx| {
            self.waker.register(cx.waker());
            let count = self.count();
            if count != seen {
                Poll::Ready(count)
            } else {
                Poll::Pending
            }
        })
        .await
    }
}

impl runmat_gc::GcValueCommitObserver for ObjectCommits {
    fn latch(&self, _: &Value, _: &Value) -> bool {
        self.count.fetch_add(1, Ordering::AcqRel);
        true
    }

    fn wake(&self) {
        self.waker.wake();
    }
}

fn public_dynamic_definition<'a>(
    object: &'a ObjectInstance,
    name: &str,
) -> Option<&'a runmat_value::DynamicPropertyDef> {
    object.dynamic_property(name).filter(|entry| {
        !entry.dependent
            && entry.get_access == MemberAccess::Public
            && entry.metadata_handle.is_some()
    })
}

pub(super) struct StoredPropertyWatch {
    condition: PropertyCondition,
    declaration: Declaration,
    terminal: AtomicU8,
    waker: AtomicWaker,
}

impl StoredPropertyWatch {
    const PENDING: u8 = 0;
    const MATCHED: u8 = 1;
    const UNAVAILABLE: u8 = 2;

    pub(super) async fn result(&self) -> Result<(), RuntimeError> {
        poll_fn(|cx| {
            self.waker.register(cx.waker());
            match self.terminal.load(Ordering::Acquire) {
                Self::MATCHED => Poll::Ready(Ok(())),
                Self::UNAVAILABLE => Poll::Ready(Err(unavailable(
                    "waitfor: the original stored property is no longer observable",
                ))),
                _ => Poll::Pending,
            }
        })
        .await
    }

    fn compare(&self, before: &Value, after: &Value) -> u8 {
        let (Value::Object(before), Value::Object(after)) = (before, after) else {
            return Self::UNAVAILABLE;
        };
        let name = &self.condition.name;
        if matches!(self.declaration, Declaration::Dynamic)
            && !public_dynamic_definition(before, name)
                .zip(public_dynamic_definition(after, name))
                .is_some_and(|(before, after)| before.metadata_handle == after.metadata_handle)
        {
            return Self::UNAVAILABLE;
        }
        let Some((before, after)) = before.property(name).zip(after.property(name)) else {
            return Self::UNAVAILABLE;
        };
        if !HostStructural::supports(before, MAX_STRUCTURAL_NESTING)
            || !HostStructural::supports(after, MAX_STRUCTURAL_NESTING)
        {
            return Self::UNAVAILABLE;
        }
        // Unchanged missing/NaN values do not count as a transition. The
        // explicit target uses the same ordinary equality as isequal.
        if !values_equal(before, after, true)
            && self
                .condition
                .expected
                .as_ref()
                .is_none_or(|expected| expected.matches(after))
        {
            Self::MATCHED
        } else {
            Self::PENDING
        }
    }
}

impl runmat_gc::GcValueCommitObserver for StoredPropertyWatch {
    fn latch(&self, before: &Value, after: &Value) -> bool {
        if self.terminal.load(Ordering::Relaxed) != Self::PENDING {
            return false;
        }
        let result = self.compare(before, after);
        result != Self::PENDING
            && self
                .terminal
                .compare_exchange(Self::PENDING, result, Ordering::Release, Ordering::Relaxed)
                .is_ok()
    }

    fn wake(&self) {
        self.waker.wake();
    }
}
