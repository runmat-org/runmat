//! Developer admission for the staged compiled-call fixture. The scope can
//! neither install global declarations nor substitute another builtin service.

use super::{authored_fields, invocation, RuntimeContext, RuntimeError, Value};
use crate::builtin::RuntimeBuiltinBinding;
use crate::call::BuiltinArguments;
use crate::context::RuntimeBuiltinService;
use crate::execution::RootedValueSequence;
use runmat_builtins::{BuiltinCatalogIdentity, PortfolioCall};
use runmat_execution::cancellation::CancellationToken;
use runmat_types::{standard, CallableFallbackPolicy, MemberAccess, MethodName};
use std::rc::{Rc, Weak};

pub struct PortfolioQualification {
    session: std::sync::Weak<()>,
    cancellation: CancellationToken,
    issuer: Weak<Self>,
}

impl PortfolioQualification {
    fn permits(&self, runtime: &RuntimeContext) -> bool {
        self.session.ptr_eq(&runtime.session_lease())
            && self.cancellation.same_generation(&runtime.cancellation())
            && !self.cancellation.is_cancelled()
            && runtime.execution_assignment().is_none()
    }

    fn selected(runtime: &RuntimeContext) -> Option<&Rc<dyn RuntimeBuiltinService>> {
        let port = runtime.service_ports().builtin()?;
        let grant = port.portfolio_qualification()?;
        let issuer: Weak<dyn RuntimeBuiltinService> = grant.issuer.clone();
        (Weak::ptr_eq(&issuer, &Rc::downgrade(port)) && grant.permits(runtime)).then_some(port)
    }

    pub(crate) fn active(runtime: &RuntimeContext) -> bool {
        Self::selected(runtime).is_some()
    }
}

impl RuntimeBuiltinService for PortfolioQualification {
    fn bindings_by_name(&self, name: &str) -> Vec<RuntimeBuiltinBinding> {
        [
            PortfolioCall::Constructor,
            PortfolioCall::GetBudget,
            PortfolioCall::GetAssetMoments,
        ]
        .into_iter()
        .filter(|call| call.identity().name == name)
        .map(invocation::staged_binding)
        .collect()
    }

    fn portfolio_qualification(&self) -> Option<&Self> {
        Some(self)
    }
}

fn stale() -> RuntimeError {
    crate::runtime_error::semantic_error(
        "RunMat:Portfolio:QualificationScope",
        "staged Portfolio requires the originally admitted local invocation",
    )
}

pub fn qualify_portfolio(runtime: &RuntimeContext) -> Result<RuntimeContext, RuntimeError> {
    if runtime.is_cancelled()
        || runtime.execution_assignment().is_some()
        || runtime.service_ports().builtin().is_some()
    {
        return Err(stale());
    }
    let grant = Rc::new_cyclic(|issuer| PortfolioQualification {
        session: runtime.session_lease(),
        cancellation: runtime.cancellation(),
        issuer: issuer.clone(),
    });
    let ports = runtime.service_ports().clone().with_builtin(grant);
    Ok(runtime.clone().with_service_ports(ports))
}

pub fn portfolio_qualification_bare_calls(
    runtime: &RuntimeContext,
) -> &'static [BuiltinCatalogIdentity] {
    if PortfolioQualification::active(runtime) {
        const BARE: &[BuiltinCatalogIdentity] = &[PortfolioCall::Constructor.identity()];
        BARE
    } else {
        &[]
    }
}

#[derive(Clone)]
pub struct SelectedPortfolioMethod {
    call: PortfolioCall,
    port: Weak<dyn RuntimeBuiltinService>,
}

impl std::fmt::Debug for SelectedPortfolioMethod {
    fn fmt(&self, format: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        format
            .debug_struct("SelectedPortfolioMethod")
            .field("call", &self.call)
            .finish_non_exhaustive()
    }
}

impl PartialEq for SelectedPortfolioMethod {
    fn eq(&self, other: &Self) -> bool {
        self.call == other.call && Weak::ptr_eq(&self.port, &other.port)
    }
}

impl Eq for SelectedPortfolioMethod {}

impl SelectedPortfolioMethod {
    pub(crate) fn resolve(
        receiver: &Value,
        member: &MethodName,
    ) -> Result<Option<crate::object::protocol::ResolvedObjectMethod>, RuntimeError> {
        use crate::object::protocol::{
            ObjectProtocolCallingConvention, ResolvedObjectMethod, ResolvedObjectMethodTarget,
        };
        let call = match member.display_name() {
            "getBudget" => PortfolioCall::GetBudget,
            "getAssetMoments" => PortfolioCall::GetAssetMoments,
            _ => return Ok(None),
        };
        let Some(runtime) = crate::context::legacy::active() else {
            return Ok(None);
        };
        let Some(port) = PortfolioQualification::selected(&runtime) else {
            return Ok(None);
        };
        let Value::Object(object) = receiver else {
            return Ok(None);
        };
        authored_fields(object)?;
        Ok(Some(ResolvedObjectMethod {
            registry_generation: None,
            class: standard::PORTFOLIO.owned(),
            declaring_class: standard::PORTFOLIO.owned(),
            method: member.clone(),
            target: ResolvedObjectMethodTarget::PortfolioQualification(Self {
                call,
                port: Rc::downgrade(port),
            }),
            fallback: CallableFallbackPolicy::None,
            convention: ObjectProtocolCallingConvention::DirectArguments,
            access: MemberAccess::Public,
        }))
    }

    pub(crate) fn is_current(&self, runtime: &RuntimeContext) -> bool {
        PortfolioQualification::selected(runtime)
            .is_some_and(|port| Weak::ptr_eq(&self.port, &Rc::downgrade(port)))
    }

    pub(crate) async fn invoke(
        &self,
        runtime: Option<&RuntimeContext>,
        arguments: BuiltinArguments,
        requested_outputs: usize,
    ) -> Result<RootedValueSequence, RuntimeError> {
        let runtime = runtime
            .filter(|runtime| self.is_current(runtime))
            .ok_or_else(stale)?;
        let Some(Value::Object(object)) = arguments.first() else {
            return Err(super::invalid(
                "Portfolio method requires an authored receiver",
            ));
        };
        authored_fields(object)?;
        let binding = self
            .port
            .upgrade()
            .and_then(|port| port.bindings_by_name(self.call.identity().name).pop())
            .ok_or_else(stale)?;
        // Use the same originally selected binding, retained arguments and
        // output admission as an ordinary selected builtin invocation.
        crate::dispatcher::call_selected_retained_builtin_async_with_outputs(
            binding,
            arguments,
            requested_outputs,
            Some(runtime.clone()),
        )
        .await
    }
}
