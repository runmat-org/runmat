//! Named result data borrows its decoded graph owner during one existing
//! whole-workspace completion. It carries no target or mutation authority.
use crate::context::{RuntimeContext, RuntimeContextLocalId};
use crate::execution::{ExecutionServiceError, RootedValues};
use crate::workspace::{
    DynamicWorkspaceTargetCapture, WorkspaceCompletionAction, WorkspaceCompletionSource,
    WorkspaceCompletionValue,
};
use runmat_value::{StructValue, Value};

pub struct RootedNamedWorkspace {
    values: RootedValues,
    context: RuntimeContextLocalId,
}

impl RootedNamedWorkspace {
    pub fn apply_to_completion_in_context(
        &self,
        runtime: &RuntimeContext,
        service: &dyn crate::context::RuntimeWorkspaceService,
        identity: crate::workspace::WorkspaceCompletionIdentity,
    ) -> Result<(), crate::RuntimeError> {
        self.check_context(runtime)?;
        service.apply_workspace_completion_with_context(runtime, identity, self)
    }

    pub fn first_output_in_context(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<crate::execution::RootedValue, crate::RuntimeError> {
        self.check_context(runtime)?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            "load",
            "named job output root storage requires unrestricted workspace",
        )?;
        crate::execution::RootedValue::new(self.values.values()[0].clone())
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))
    }

    /// Validate the issuing context before a borrowed selection. This grants
    /// neither a new root owner nor a workspace completion target.
    pub(crate) fn check_context(
        &self,
        runtime: &RuntimeContext,
    ) -> Result<(), crate::RuntimeError> {
        if self.context != runtime.local_identity() {
            return Err(
                ExecutionServiceError::ForeignScope.into_runtime_error_in_context(Some(runtime))
            );
        }
        Ok(())
    }
    /// Language-name admission belongs to the selected program's decoder.
    /// This constructor checks only decoded shape and canonical field order.
    pub fn from_rooted_struct_in_context(
        values: RootedValues,
        runtime: &RuntimeContext,
    ) -> Result<Self, ExecutionServiceError> {
        let [Value::Struct(fields)] = values.values() else {
            return Err(ExecutionServiceError::InvalidOutputContract);
        };
        let mut previous = None;
        for name in fields.field_names() {
            if name.is_empty() || name.contains('\0') || previous.is_some_and(|prior| prior >= name)
            {
                return Err(ExecutionServiceError::InvalidOutputContract);
            }
            previous = Some(name);
        }
        Ok(Self {
            values,
            context: runtime.local_identity(),
        })
    }

    fn structure(&self) -> &StructValue {
        let Value::Struct(value) = &self.values.values()[0] else {
            unreachable!("validated named result")
        };
        value
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.structure().fields.get(name)
    }

    /// Expose the already-rooted collection to ownership/alias observation.
    /// This grants neither a workspace target nor mutation authority.
    pub fn visit_retained_values(
        &self,
        visitor: &mut dyn FnMut(&Value) -> Option<()>,
    ) -> Option<()> {
        for value in self.values.values() {
            visitor(value)?;
        }
        Some(())
    }

    /// A load supplies its own current completion target. Decoding a job
    /// result never grants mutation rights over the original caller frame.
    pub fn apply_to_target_in_context(
        &self,
        runtime: &RuntimeContext,
        target: &DynamicWorkspaceTargetCapture,
    ) -> Result<(), crate::RuntimeError> {
        if self.context != runtime.local_identity() || target.context() != self.context {
            return Err(
                ExecutionServiceError::ForeignScope.into_runtime_error_in_context(Some(runtime))
            );
        }
        target
            .issuer()
            .apply_workspace_completion_with_context(runtime, target.identity(), self)
    }
}

impl WorkspaceCompletionSource for RootedNamedWorkspace {
    fn len(&self) -> usize {
        self.structure().fields.len()
    }

    fn action(&self, index: usize) -> Option<WorkspaceCompletionAction<'_>> {
        let (name, value) = self.structure().fields.get_index(index)?;
        Some(WorkspaceCompletionAction::AssignLocal {
            name,
            value: WorkspaceCompletionValue::Borrowed(value),
        })
    }
}
