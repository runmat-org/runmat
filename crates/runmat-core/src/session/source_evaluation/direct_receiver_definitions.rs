//! Private issuances for receivers that escape a direct executable. Direct
//! invocations never publish their classes or methods to the session's name
//! registry. An escaped receiver still needs its complete original view.

use std::cell::{Cell, RefCell};

use runmat_execution::resource::ExactShared;
use runmat_runtime::context::host_allocation::{
    host_allocation_runtime_error, HostAllocationError, HostAllocationPlan, HostAllocationReceipt,
};
use runmat_runtime::context::RuntimeContext;
use runmat_runtime::RuntimeError;
use runmat_types::ClassMethodRole;
use runmat_value::{
    BoundFunctionBinding, ExactHostAllocationClaim, ExactHostNumericAllocationError,
};
use runmat_vm::{FunctionBytecode, FunctionRegistry};

use super::SessionSourceEvaluator;

#[derive(Default)]
pub(super) struct DirectReceiverDefinitions(RefCell<Option<ExactShared<Issuance>>>);

struct Issuance {
    registry: FunctionRegistry,
    active: Cell<bool>,
    next: RefCell<Option<ExactShared<Issuance>>>,
    _claim: Option<ExactHostAllocationClaim>,
}

pub(in crate::session) struct DirectReceiverScope<'a> {
    owner: &'a DirectReceiverDefinitions,
    issuance: ExactShared<Issuance>,
}

fn is_direct_constructor(body: &FunctionBytecode) -> bool {
    body.selected_class_product.is_some()
        && body
            .class_method_owner
            .as_ref()
            .is_some_and(|owner| owner.role == ClassMethodRole::Constructor && !owner.is_static)
}

impl SessionSourceEvaluator {
    pub(in crate::session) fn retain_direct_receiver_definitions(
        &self,
        runtime: &RuntimeContext,
        registry: &FunctionRegistry,
    ) -> Result<Option<DirectReceiverScope<'_>>, RuntimeError> {
        self.ensure_runtime_owner(runtime)?;
        self.direct_receiver_definitions.prune();
        if !registry.functions.values().any(is_direct_constructor) {
            return Ok(None);
        }
        let admit = |cause| {
            host_allocation_runtime_error(
                Some(runtime),
                "RunMat:BoundFunction:DefinitionRetention",
                "could not retain the selected receiver definition owner",
                cause,
            )
        };
        let bytes = ExactShared::<Issuance>::requested_bytes();
        let retained = HostAllocationPlan::retained_exact_output_bytes(
            u64::try_from(bytes).map_err(|_| admit(HostAllocationError::Overflow))?,
            1,
        )
        .map_err(admit)?;
        let plan = HostAllocationPlan::new(0, retained).map_err(admit)?;
        let receipt = HostAllocationReceipt::admit(Some(runtime), plan).map_err(admit)?;
        // Share immutable bodies and the original source/class products. Only
        // the private index node is allocated here, before user code runs.
        let make = |claim| {
            ExactShared::try_new(Issuance {
                registry: registry.current_view(),
                active: Cell::new(true),
                next: RefCell::new(None),
                _claim: claim,
            })
            .map_err(|_| ExactHostNumericAllocationError::AllocationFailed)
        };
        let issuance = match &receipt {
            Some(receipt) => receipt
                .with_output_allocation(runtime, |permit| {
                    make(Some(permit.reserve_exact_claim(bytes)?))
                })
                .map_err(admit)?,
            None => make(None).map_err(|cause| admit(cause.into()))?,
        };
        let owner = &self.direct_receiver_definitions;
        let mut head = owner.0.borrow_mut();
        drop(issuance.get().next.replace(head.take()));
        *head = Some(issuance.clone());
        Ok(Some(DirectReceiverScope { owner, issuance }))
    }

    /// Open a whole original view, never mix a method at a reused numeric ID
    /// with the constructor from another source issuance. Ordinary names and
    /// portable lookup cannot see this index.
    pub(super) fn direct_receiver_view(
        &self,
        runtime: &RuntimeContext,
        binding: &BoundFunctionBinding,
    ) -> Result<Option<FunctionRegistry>, RuntimeError> {
        let Some(root) = binding.authority.local_definition() else {
            return Ok(None);
        };
        if !binding.authority.admits_local(&runtime.session_lease()) {
            return Ok(None);
        }
        let owner = &self.direct_receiver_definitions;
        owner.prune();
        let mut cursor = owner.0.borrow().clone();
        while let Some(node) = cursor {
            let issuance = node.get();
            let matching_root = issuance
                .registry
                .get_current(runmat_hir::FunctionId(root.function()))
                .is_some_and(|body| {
                    root.matches(&body.definition_owner)
                        && is_direct_constructor(body)
                        && body
                            .selected_source_owner
                            .as_ref()
                            .is_some_and(|source| source.is_issued_in(runtime))
                });
            if matching_root {
                return issuance
                    .registry
                    .owned_view(runmat_hir::FunctionId(binding.function), &binding.authority)
                    .map(Some)
                    .ok_or_else(|| {
                        super::callable_artifacts::unavailable_binding(binding.function)
                    });
            }
            cursor = issuance.next.borrow().clone();
        }
        Ok(None)
    }
}

impl DirectReceiverDefinitions {
    fn prune(&self) {
        let mut cursor = self.0.borrow().clone();
        let mut previous: Option<ExactShared<Issuance>> = None;
        while let Some(node) = cursor {
            let issuance = node.get();
            let next = issuance.next.borrow().clone();
            if issuance.active.get()
                || issuance
                    .registry
                    .functions
                    .values()
                    .any(|body| is_direct_constructor(body) && body.definition_owner.has_handles())
            {
                previous = Some(node);
            } else if let Some(previous) = &previous {
                drop(previous.get().next.replace(next.clone()));
            } else {
                drop(self.0.replace(next.clone()));
            }
            cursor = next;
        }
    }
}

impl Drop for DirectReceiverScope<'_> {
    fn drop(&mut self) {
        self.issuance.get().active.set(false);
        self.owner.prune();
    }
}

impl Drop for Issuance {
    fn drop(&mut self) {
        // Retire long chains iteratively, as with VM completion nodes.
        let mut next = self.next.get_mut().take();
        while let Some(mut node) = next {
            if !node.is_unique() {
                break;
            }
            next = node.get_mut_unique().next.get_mut().take();
        }
    }
}
