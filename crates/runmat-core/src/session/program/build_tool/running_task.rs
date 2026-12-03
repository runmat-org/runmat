//! `matlab.buildtool.Plan.load` from inside a running task action.
//!
//! A task action runs in the BuildFile's child interpreter, which the
//! foreground BuildTool frame does not admit, so it cannot capture and compile
//! a BuildFile itself. MATLAB lets an action load the Plan of the BuildFile
//! that is running. That Plan is the one `context.Plan` holds: the build
//! loaded it from the same BuildFile in this session, and loading a BuildFile
//! produces a value-class Plan, so the action receives an equal value.

use std::path::{Component, Path, PathBuf};
use std::rc::Rc;

use runmat_runtime::context::{RuntimeContext, RuntimeContextLocalId};
use runmat_runtime::execution::RootedValue;
use runmat_runtime::RuntimeError;
use runmat_value::Value;

use super::SessionProgramService;

/// The Plan of one task whose actions are running.
pub(in crate::session) struct RunningTaskPlan {
    session: RuntimeContextLocalId,
    root: PathBuf,
    plan: RootedValue,
}

/// Keeps a running task's Plan readable until its actions finish.
pub(super) struct RunningTaskPlanGuard {
    service: Rc<SessionProgramService>,
}

impl Drop for RunningTaskPlanGuard {
    fn drop(&mut self) {
        self.service.running_task_plans.borrow_mut().pop();
    }
}

impl SessionProgramService {
    /// Record the Plan from a task's `TaskContext` while its actions run.
    pub(super) fn enter_running_task(
        self: &Rc<Self>,
        runtime: &RuntimeContext,
        root: Option<&Path>,
        context: &Value,
    ) -> Result<Option<RunningTaskPlanGuard>, RuntimeError> {
        let (Some(root), Some(plan)) = (root, task_context_plan(context)) else {
            return Ok(None);
        };
        let plan = RootedValue::in_context(plan, runtime)?;
        self.running_task_plans.borrow_mut().push(RunningTaskPlan {
            session: runtime.local_identity(),
            root: root.to_path_buf(),
            plan,
        });
        Ok(Some(RunningTaskPlanGuard {
            service: Rc::clone(self),
        }))
    }

    /// The running task's Plan, when `runtime` belongs to a task action of
    /// this session and the request names that task's BuildFile or its folder.
    /// Requests from the foreground interpreter, and requests for another
    /// BuildFile, return `None`.
    pub(super) fn running_task_plan(
        &self,
        runtime: &RuntimeContext,
        file_or_folder: Option<&Path>,
    ) -> Result<Option<RootedValue>, RuntimeError> {
        let foreground = self
            .build_tool_frame
            .borrow()
            .as_ref()
            .is_some_and(|frame| frame.admits(runtime));
        if foreground {
            return Ok(None);
        }
        let running = self.running_task_plans.borrow();
        let Some(task) = running.last() else {
            return Ok(None);
        };
        if task.session != runtime.local_identity() {
            return Ok(None);
        }
        let requested = match file_or_folder {
            None => task.root.clone(),
            Some(path) => normalize(&task.root.join(path)),
        };
        let root = normalize(&task.root);
        if requested != root && requested != root.join("buildfile.m") {
            return Ok(None);
        }
        RootedValue::in_context(task.plan.value().clone(), runtime).map(Some)
    }
}

fn task_context_plan(context: &Value) -> Option<Value> {
    let Value::HandleObject(handle) = context else {
        return None;
    };
    runmat_gc::gc_with_value(&handle.target, |value| match value {
        Value::Object(object) => object.property("Plan").cloned(),
        _ => None,
    })
    .ok()
    .flatten()
}

/// Lexical `.` and `..` removal; the selected filesystem is not consulted.
fn normalize(path: &Path) -> PathBuf {
    let mut output = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                output.pop();
            }
            other => output.push(other.as_os_str()),
        }
    }
    output
}
