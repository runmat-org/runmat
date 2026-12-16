//! Selected clock identity is independent of generic timing injection.
use super::*;
use runmat_execution::host::{
    native_clock_service_abi, NativeClockInvocationIdentity, NativeDeploymentServiceBehavior,
    NativeDeploymentServiceKind, VerifiedNativeServiceIssuer,
};

/// One live port state; absence cannot retain or expose an ambient clock.
#[derive(Clone)]
pub(super) enum RuntimeTimingPort {
    Hosted(Rc<dyn RuntimeTimingService>),
    SelectedUnavailable,
    Selected {
        service: Rc<dyn RuntimeTimingService>,
        issuer: VerifiedNativeServiceIssuer,
        invocation: NativeClockInvocationIdentity,
    },
}

impl RuntimeServicePorts {
    /// Select physical observation from this exact port. Declared replay time
    /// cannot acquire a physical capability, even from a forwarding service.
    /// Absent Clock authority preserves the ordinary unavailable-service error.
    pub fn physical_observation_clock(
        &self,
        mode: crate::context::RuntimeObservationClockMode,
    ) -> Result<Option<crate::context::RuntimePhysicalObservationClock>, crate::RuntimeError> {
        let service = self.timing()?;
        if matches!(&self.shared.timing, RuntimeTimingPort::Selected { invocation, .. } if invocation.inputs().is_some())
        {
            return Ok(None);
        }
        Ok(service.physical_observation_clock(mode))
    }

    pub fn with_selected_timing(
        mut self,
        service: Rc<dyn RuntimeTimingService>,
        issuer: VerifiedNativeServiceIssuer,
        invocation: NativeClockInvocationIdentity,
    ) -> Result<Self, crate::RuntimeError> {
        if issuer.binding().kind
            != NativeDeploymentServiceKind::Effect(runmat_types::EffectKind::Clock)
            || issuer.binding().abi != native_clock_service_abi()
            || (issuer.binding().behavior == NativeDeploymentServiceBehavior::DeterministicDeclared)
                != invocation.inputs().is_some()
        {
            return Err(mismatch());
        }
        Rc::make_mut(&mut self.shared).timing = RuntimeTimingPort::Selected {
            service,
            issuer,
            invocation,
        };
        Ok(self)
    }

    pub fn require_selected_timing(
        &self,
        issuer: &VerifiedNativeServiceIssuer,
        invocation: &NativeClockInvocationIdentity,
    ) -> Result<&Rc<dyn RuntimeTimingService>, crate::RuntimeError> {
        match &self.shared.timing {
            RuntimeTimingPort::Selected {
                service,
                issuer: actual,
                invocation: identity,
            } if actual == issuer && identity == invocation => Ok(service),
            _ => Err(mismatch()),
        }
    }
}

fn mismatch() -> crate::RuntimeError {
    crate::build_runtime_error(
        "live clock port differs from the admitted native service/invocation inputs",
    )
    .with_identifier("RunMat:Clock:SelectedServiceMismatch")
    .build()
}

#[cfg(test)]
mod tests;
