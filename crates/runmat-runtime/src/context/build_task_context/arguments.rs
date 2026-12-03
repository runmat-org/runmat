//! Root the caller's task arguments and project one admitted group at a time.

use super::{check_cancellation, RuntimeContext};
use crate::call::BuiltinArguments;
use crate::context::RuntimeContextLocalId;
use crate::execution::{RootedValue, RootedValues};
use crate::RuntimeError;
use runmat_value::{CellArray, Value};

#[doc(hidden)]
pub struct RuntimeBuildTaskArguments {
    values: RootedValue,
    session: RuntimeContextLocalId,
    task_count: usize,
    grouped: bool,
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct RuntimeBuildTaskArgumentGroup<'a> {
    values: &'a CellArray,
    session: RuntimeContextLocalId,
}

impl<'a> RuntimeBuildTaskArgumentGroup<'a> {
    pub fn is_empty(self) -> bool {
        self.values.data().is_empty()
    }

    /// The task names a `CleanTask` invocation receives: `None` with no
    /// argument, else its one argument as a string array, character vector
    /// or cell array of character vectors (`buildtool clean("mex")`).
    pub fn clean_task_names(self, clean: &str) -> Result<Option<Vec<String>>, RuntimeError> {
        match self.values.data() {
            [] => Ok(None),
            [names] => super::decode_task_names(names, &format!("the argument of task '{clean}'"))
                .map(Some),
            _ => Err(crate::build_runtime_error(format!(
                "task '{clean}' takes one argument, the names of the tasks to clean"
            ))
            .with_identifier("RunMat:buildplan:InvalidRunInput")
            .build()),
        }
    }
}

impl RuntimeBuildTaskArguments {
    /// A nonempty outer vector containing only cell arrays is grouped.
    /// Other vectors directly contain the shared user arguments.
    pub fn retain(
        runtime: &RuntimeContext,
        value: &Value,
        task_count: usize,
    ) -> Result<Self, RuntimeError> {
        check_cancellation(runtime)?;
        super::super::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "selected build task arguments",
            "retaining build task arguments requires unrestricted workspace",
        )?;
        if task_count == 0 {
            return Err(invalid("taskArgs requires explicitly named tasks"));
        }
        let outer = vector(value)?;
        let mut grouped = !outer.data().is_empty();
        for value in outer.iter_column_major() {
            check_cancellation(runtime)?;
            if !matches!(value, Value::Cell(_)) {
                grouped = false;
                break;
            }
        }
        if grouped {
            if outer.data().len() != task_count {
                return Err(invalid("taskArgs requires one cell vector per named task"));
            }
            for group in outer.iter_column_major() {
                check_cancellation(runtime)?;
                vector(group)?;
            }
        }
        let values = RootedValue::in_context(value.clone(), runtime)?;
        check_cancellation(runtime)?;
        Ok(Self {
            values,
            session: runtime.local_identity(),
            task_count,
            grouped,
        })
    }

    pub fn check_runtime(&self, runtime: &RuntimeContext) -> Result<(), RuntimeError> {
        check_session(self.session, runtime)
    }

    pub fn task_count(&self) -> usize {
        self.task_count
    }

    pub fn is_grouped(&self) -> bool {
        self.grouped
    }

    pub fn for_task(
        &self,
        requested_index: usize,
    ) -> Result<RuntimeBuildTaskArgumentGroup<'_>, RuntimeError> {
        let Value::Cell(outer) = self.values.value() else {
            unreachable!("issued task arguments always retain an outer cell vector");
        };
        if requested_index >= self.task_count {
            return Err(invalid(
                "task argument index exceeds the original selection",
            ));
        }
        let group = if self.grouped {
            let Some(Value::Cell(group)) = outer.get_column_major(requested_index) else {
                return Err(invalid(
                    "task argument group differs from the original selection",
                ));
            };
            group
        } else {
            outer
        };
        Ok(RuntimeBuildTaskArgumentGroup {
            values: group,
            session: self.session,
        })
    }
}

/// Prepare the normal authored callback input frame. The existing selected
/// task runner holds both input roots while the new slots are initialized.
#[doc(hidden)]
pub fn prepare_build_task_invocation_arguments(
    runtime: &RuntimeContext,
    context: &RootedValue,
    group: Option<RuntimeBuildTaskArgumentGroup<'_>>,
) -> Result<BuiltinArguments, RuntimeError> {
    let Some(RuntimeBuildTaskArgumentGroup {
        values: group,
        session,
    }) = group
    else {
        return BuiltinArguments::from_borrowed(
            std::slice::from_ref(context.value()),
            Some(runtime),
        );
    };
    check_session(session, runtime)?;
    let count = group
        .data()
        .len()
        .checked_add(1)
        .ok_or_else(|| invalid("task invocation input count exceeds platform limits"))?;
    RootedValues::try_initialize_in_context(count, runtime, |index| {
        check_cancellation(runtime)?;
        if index == 0 {
            return Ok(context.value().clone());
        }
        group
            .get_column_major(index - 1)
            .cloned()
            .ok_or_else(|| invalid("task input differs from the retained argument vector"))
    })
    .map(Into::into)
}

fn check_session(
    session: RuntimeContextLocalId,
    runtime: &RuntimeContext,
) -> Result<(), RuntimeError> {
    check_cancellation(runtime)?;
    if session != runtime.local_identity() {
        return Err(invalid("task arguments belong to another session"));
    }
    Ok(())
}

fn vector(value: &Value) -> Result<&CellArray, RuntimeError> {
    let Value::Cell(cell) = value else {
        return Err(invalid(
            "taskArgs and its argument groups must be cell vectors",
        ));
    };
    if !matches!(cell.shape(), [1, _] | [_, 1] | [0, 0]) || cell.validate_layout().is_err() {
        return Err(invalid(
            "taskArgs and its argument groups must be cell vectors",
        ));
    }
    Ok(cell)
}

fn invalid(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:buildplan:InvalidRunInput")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}
