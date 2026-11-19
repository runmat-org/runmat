use super::super::{save_workspace_flow, MatDeferredPreflight};
use crate::execution::{RootedValueChildren, RootedValueLease};
use crate::{workspace, BuiltinResult};
use runmat_value::Value;

pub(in crate::builtins::io::mat::save) struct WorkspaceReadSet<'a> {
    target: WorkspaceReadTarget<'a>,
    preflight: &'a MatDeferredPreflight,
    roots: RootedValueChildren<'a>,
}

enum WorkspaceReadTarget<'a> {
    Service {
        service: std::rc::Rc<dyn crate::context::RuntimeWorkspaceService>,
        runtime: &'a crate::context::RuntimeContext,
    },
    Facade,
}

impl<'a> WorkspaceReadSet<'a> {
    pub(in crate::builtins::io::mat::save) fn capture(
        runtime: Option<&'a crate::context::RuntimeContext>,
        preflight: &'a MatDeferredPreflight,
    ) -> BuiltinResult<Self> {
        let target = match runtime.and_then(|runtime| {
            runtime
                .service_ports()
                .workspace()
                .map(|service| (runtime, service))
        }) {
            Some((runtime, service)) => {
                service
                    .ensure_effect_authority_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                WorkspaceReadTarget::Service {
                    service: service.clone(),
                    runtime,
                }
            }
            None => WorkspaceReadTarget::Facade,
        };
        Ok(Self {
            target,
            preflight,
            roots: preflight.root_group()?,
        })
    }

    pub(in crate::builtins::io::mat::save) fn liveness_service(
        &self,
    ) -> Option<std::rc::Rc<dyn crate::context::RuntimeWorkspaceService>> {
        match &self.target {
            WorkspaceReadTarget::Service { service, .. } => Some(service.clone()),
            WorkspaceReadTarget::Facade => None,
        }
    }

    pub(in crate::builtins::io::mat::save) fn snapshot(
        &self,
    ) -> BuiltinResult<Option<Vec<(String, Value)>>> {
        match &self.target {
            WorkspaceReadTarget::Service { service, runtime } => {
                service
                    .ensure_effect_authority_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                let snapshot = service
                    .try_snapshot_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                service
                    .ensure_effect_authority_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                Ok(Some(snapshot))
            }
            WorkspaceReadTarget::Facade => workspace::try_snapshot().map_err(save_workspace_flow),
        }
    }

    pub(in crate::builtins::io::mat::save) fn lookup(
        &self,
        name: &str,
    ) -> BuiltinResult<Option<Value>> {
        match &self.target {
            WorkspaceReadTarget::Service { service, runtime } => {
                service
                    .ensure_effect_authority_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                let value = service
                    .try_lookup_with_context(runtime, name)
                    .map_err(save_workspace_flow)?;
                service
                    .ensure_effect_authority_with_context(runtime)
                    .map_err(save_workspace_flow)?;
                Ok(value)
            }
            WorkspaceReadTarget::Facade => workspace::try_lookup(name).map_err(save_workspace_flow),
        }
    }

    pub(in crate::builtins::io::mat::save) fn retain_values<'value>(
        &mut self,
        values: impl Iterator<Item = &'value Value> + Clone,
    ) -> BuiltinResult<()> {
        let roots = self.preflight.retain_batch(values)?;
        self.retain_lease(roots)
    }

    pub(in crate::builtins::io::mat::save) fn retain_lease(
        &mut self,
        lease: RootedValueLease,
    ) -> BuiltinResult<()> {
        self.preflight.keep_lease(&mut self.roots, lease)
    }
}
