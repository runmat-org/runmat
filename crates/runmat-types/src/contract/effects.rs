use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EffectKind {
    WorkspaceRead,
    WorkspaceWrite,
    EnvironmentRead,
    EnvironmentWrite,
    /// Reads the session's secret store (a value, a name's presence, the
    /// name listing or metadata). Nothing else in the environment is
    /// observed, so the read may run on a parallel worker whose host answers
    /// from the same store.
    SecretRead,
    FilesystemRead,
    FilesystemWrite,
    Network,
    UserInterface,
    Randomness,
    Clock,
    HostCallback,
    MaySuspend,
    MayThrow,
    Unknown,
    /// Exchange messages or named values through the owning pool's broker.
    PoolCommunication,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct EffectSet(pub BTreeSet<EffectKind>);

impl EffectKind {
    /// A deterministic local evaluation may reject its inputs without reading or
    /// changing external state. Unknown effects and suspension are not admitted.
    pub const fn is_side_effect_free(self) -> bool {
        matches!(self, Self::MayThrow)
    }

    /// An effect the analysis cannot see through: a call into interop code (a MEX function,
    /// Python, a native library, Java) or a callback whose target is not known statically. It
    /// names no clock, randomness, file, network, environment or workspace access.
    pub const fn is_opaque(self) -> bool {
        matches!(self, Self::HostCallback | Self::Unknown)
    }
}

impl EffectSet {
    pub fn is_side_effect_free(&self) -> bool {
        self.0.iter().all(|effect| effect.is_side_effect_free())
    }

    /// Whether the function calls code the analysis cannot see through
    /// ([`EffectKind::is_opaque`]), such as an `.m` wrapper that calls a MEX function.
    pub fn has_opaque_call(&self) -> bool {
        self.0.iter().any(|effect| effect.is_opaque())
    }

    /// Whether a generator under the audited opaque policy admits `effect` in this set: the
    /// effects of a pure evaluation, the opaque effects themselves, and suspension when the set
    /// has an opaque call. An opaque call suspends the caller while the interop code runs (the
    /// interpreter awaits the MEX lane, the Python host or the native library call), and the
    /// analysis cannot tell that wait from one inside the hidden callee. The suspension names
    /// no clock, file, network, environment or workspace access; the policy's double evaluation
    /// checks that the result depends on the arguments alone.
    pub fn admits_under_opaque_audit(&self, effect: EffectKind) -> bool {
        effect.is_side_effect_free()
            || effect.is_opaque()
            || (effect == EffectKind::MaySuspend && self.has_opaque_call())
    }

    /// A function the analysis treats as an opaque function of its arguments: it has an opaque
    /// call, and every effect is one the audited opaque policy admits
    /// ([`EffectSet::admits_under_opaque_audit`]). Analysis generators admit it under that
    /// policy: every realization is evaluated twice and two results that differ bit for bit
    /// fail.
    pub fn is_opaque_value_function(&self) -> bool {
        self.has_opaque_call()
            && self
                .0
                .iter()
                .all(|effect| self.admits_under_opaque_audit(*effect))
    }

    /// A deterministic function of its inputs: it may reject them or suspend while awaiting
    /// its own computation (for example an accelerator readback), but it neither observes nor
    /// changes external state. Analysis generators (signals, spectra, geometry) require this.
    pub fn is_deterministic_value_function(&self) -> bool {
        self.0
            .iter()
            .all(|effect| matches!(effect, EffectKind::MayThrow | EffectKind::MaySuspend))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_value_functions_may_suspend_but_not_observe_external_state() {
        assert!(EffectSet(BTreeSet::from([
            EffectKind::MaySuspend,
            EffectKind::MayThrow
        ]))
        .is_deterministic_value_function());
        for forbidden in [
            EffectKind::WorkspaceRead,
            EffectKind::FilesystemRead,
            EffectKind::SecretRead,
            EffectKind::PoolCommunication,
            EffectKind::Randomness,
            EffectKind::Clock,
            EffectKind::HostCallback,
            EffectKind::Unknown,
        ] {
            assert!(
                !EffectSet(BTreeSet::from([EffectKind::MaySuspend, forbidden]))
                    .is_deterministic_value_function()
            );
        }
    }

    #[test]
    fn opaque_calls_admit_their_suspension_but_no_named_effect() {
        let opaque = EffectSet(BTreeSet::from([
            EffectKind::Unknown,
            EffectKind::MaySuspend,
            EffectKind::MayThrow,
        ]));
        assert!(opaque.is_opaque_value_function());
        // Suspension alone is not opaque: without an opaque call it needs the cooperative proof.
        let suspending = EffectSet(BTreeSet::from([EffectKind::MaySuspend]));
        assert!(!suspending.admits_under_opaque_audit(EffectKind::MaySuspend));
        assert!(!suspending.is_opaque_value_function());
        for named in [
            EffectKind::Clock,
            EffectKind::Randomness,
            EffectKind::FilesystemRead,
            EffectKind::Network,
            EffectKind::WorkspaceRead,
            EffectKind::EnvironmentRead,
        ] {
            let mut effects = opaque.clone();
            effects.0.insert(named);
            assert!(!effects.is_opaque_value_function(), "{named:?}");
        }
    }

    #[test]
    fn pure_evaluation_may_throw_but_cannot_observe_or_change_external_state() {
        assert!(EffectSet::default().is_side_effect_free());
        assert!(EffectSet(BTreeSet::from([EffectKind::MayThrow])).is_side_effect_free());
        for forbidden in [
            EffectKind::WorkspaceRead,
            EffectKind::WorkspaceWrite,
            EffectKind::EnvironmentRead,
            EffectKind::EnvironmentWrite,
            EffectKind::SecretRead,
            EffectKind::PoolCommunication,
            EffectKind::FilesystemRead,
            EffectKind::FilesystemWrite,
            EffectKind::Network,
            EffectKind::UserInterface,
            EffectKind::Randomness,
            EffectKind::Clock,
            EffectKind::HostCallback,
            EffectKind::MaySuspend,
            EffectKind::Unknown,
        ] {
            assert!(!EffectSet(BTreeSet::from([forbidden])).is_side_effect_free());
            assert!(
                !EffectSet(BTreeSet::from([EffectKind::MayThrow, forbidden])).is_side_effect_free()
            );
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum CapabilityRequirement {
    HostRuntime,
    Filesystem,
    Network,
    UserInterface,
    Accelerator,
    NativeCode,
    ForeignRuntime,
    ParallelRuntime,
    DistributedRuntime,
}

#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct CapabilitySet(pub BTreeSet<CapabilityRequirement>);

/// Stack contract for code that crosses a host execution boundary.
///
/// `Process` is required by in-process runtimes that attach to, inspect, or
/// unwind through the operating-system thread stack. Portable RunMat code has
/// no such restriction and may use a VM-managed segmented stack.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize,
)]
pub enum ExecutionStackRequirement {
    #[default]
    Any,
    Process,
}
