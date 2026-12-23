use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;

#[derive(Debug, Default)]
struct ReleaseCounter(AtomicUsize);

impl ForeignHostRelease for ReleaseCounter {
    fn release(&self, _key: &ForeignResourceKey) {
        self.0.fetch_add(1, Ordering::SeqCst);
    }
}

impl ForeignResourceRelease for ReleaseCounter {
    fn release(&self, key: &ForeignResourceKey) {
        ForeignHostRelease::release(self, key);
    }
}

fn metadata() -> ForeignResourceMetadata {
    ForeignResourceMetadata {
        type_identity: ForeignTypeIdentity {
            family: "test".into(),
            name: "test.Widget".into(),
            version: 1,
        },
        ownership: ForeignOwnership::Shared,
        affinity: ForeignAffinity::OriginProcess,
        lifetime: ForeignLifetime::Session,
    }
}

fn registry(release: Arc<ReleaseCounter>) -> ForeignHandleRegistry {
    let registry = ForeignHandleRegistry::default();
    registry
        .register_host(ForeignHostRegistration {
            identity: "host-a".into(),
            adapter: "test".into(),
            session_identity: "session-a".into(),
            capabilities: BTreeSet::from([ForeignCapability::Invoke, ForeignCapability::Read]),
            policy: ForeignExecutionPolicy::trusted_in_process(),
            release,
        })
        .unwrap();
    registry
}

#[test]
fn clones_release_the_registered_resource_exactly_once() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let reference = registry.register_resource("host-a", metadata()).unwrap();
    let clone = reference.clone();
    drop(reference);
    assert_eq!(releases.0.load(Ordering::SeqCst), 0);
    drop(clone);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn restart_fences_existing_handles_and_does_not_double_release() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let reference = registry.register_resource("host-a", metadata()).unwrap();
    assert!(registry
        .resolve(&reference, ForeignCapability::Invoke)
        .is_ok());
    assert_eq!(registry.restart_host("host-a").unwrap(), 2);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
    let error = registry
        .resolve(&reference, ForeignCapability::Invoke)
        .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:Foreign:StaleHandle"));
    drop(reference);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn abandoned_host_fences_both_kinds_of_reference_without_double_release() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let resource = registry.register_resource("host-a", metadata()).unwrap();
    let control = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    registry.abandon_host_sync("host-a");
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        registry
            .resolve(&resource, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert_eq!(
        registry
            .resolve_host_control(&control, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    registry
        .register_host_control("host-a", metadata())
        .unwrap();
    registry.abandon_host_sync("host-a");
    drop(resource);
    drop(control);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn abandoned_exhausted_host_keeps_identity_tombstone() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    {
        let mut state = registry.state.lock().unwrap();
        let host = state.hosts.get_mut("host-a").unwrap();
        host.generation = u64::MAX;
        host.control_generation = u64::MAX;
    }
    let resource = registry.register_resource("host-a", metadata()).unwrap();
    let control = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    registry.abandon_host_sync("host-a");
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        registry
            .resolve(&resource, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert!(registry
        .resolve_host_control(&control, &metadata())
        .is_err());
    assert!(registry.register_resource("host-a", metadata()).is_err());
    assert!(registry
        .register_host_control("host-a", metadata())
        .is_err());
    assert!(registry.unregister_host("host-a").is_err());
    let registration = ForeignHostRegistration {
        identity: "host-a".into(),
        adapter: "test".into(),
        session_identity: "session-b".into(),
        capabilities: BTreeSet::new(),
        policy: ForeignExecutionPolicy::trusted_in_process(),
        release: releases,
    };
    assert_eq!(
        registry
            .register_host(registration)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HostAlreadyRegistered")
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn abandoned_host_revokes_even_after_registry_mutex_poison() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let resource = registry.register_resource("host-a", metadata()).unwrap();
    let control = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    let state = Arc::clone(&registry.state);
    let _ = std::thread::spawn(move || {
        let _lock = state.lock().unwrap();
        panic!("poison registry for abandonment test");
    })
    .join();
    registry.abandon_host_sync("host-a");
    let state = registry
        .state
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let host = state.hosts.get("host-a").unwrap();
    assert!(host.resources.is_empty());
    assert!(host.controls.is_empty());
    drop(state);
    drop(resource);
    drop(control);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn metadata_and_capability_tampering_are_rejected() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(releases);
    let reference = registry.register_resource("host-a", metadata()).unwrap();
    let mut forged_type = reference.type_identity.clone();
    forged_type.name = "test.Other".into();
    let forged = runmat_value::ForeignRef::detached(
        reference.resource_key(),
        forged_type,
        reference.ownership,
        reference.affinity,
        reference.lifetime,
    );
    assert_eq!(
        registry
            .resolve(&forged, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HandleMetadataMismatch")
    );
    assert_eq!(
        registry
            .resolve(&reference, ForeignCapability::Write)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:CapabilityUnavailable")
    );
}

#[test]
#[cfg(not(target_arch = "wasm32"))]
fn origin_thread_affinity_is_enforced() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(releases);
    let mut resource_metadata = metadata();
    resource_metadata.affinity = ForeignAffinity::OriginThread;
    let reference = registry
        .register_resource("host-a", resource_metadata)
        .unwrap();
    let error = std::thread::spawn(move || {
        registry
            .resolve(&reference, ForeignCapability::Invoke)
            .unwrap_err()
    })
    .join()
    .unwrap();
    assert_eq!(error.identifier(), Some("RunMat:Foreign:AffinityViolation"));
}

#[test]
fn unregister_releases_resources_and_fences_remaining_references() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let reference = registry.register_resource("host-a", metadata()).unwrap();
    registry.unregister_host("host-a").unwrap();
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
    assert_eq!(
        registry
            .resolve(&reference, ForeignCapability::Invoke)
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HostUnavailable")
    );
    drop(reference);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn host_controls_require_the_exact_issuing_lease_and_registry() {
    let releases = Arc::new(ReleaseCounter::default());
    let first = registry(Arc::clone(&releases));
    let second = registry(Arc::clone(&releases));
    let issued = first.register_host_control("host-a", metadata()).unwrap();
    let other = second.register_host_control("host-a", metadata()).unwrap();
    assert_eq!(issued.resource_key(), other.resource_key());
    first
        .resolve_host_control(&issued.clone(), &metadata())
        .unwrap();
    assert_eq!(
        second
            .resolve_host_control(&issued, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HandleMetadataMismatch")
    );
    let detached = ForeignRef::detached(
        issued.resource_key(),
        issued.type_identity.clone(),
        issued.ownership,
        issued.affinity,
        issued.lifetime,
    );
    assert_eq!(
        first
            .resolve_host_control(&detached, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HandleMetadataMismatch")
    );
    let forged = ForeignRef::managed(
        issued.resource_key(),
        issued.type_identity.clone(),
        issued.ownership,
        issued.affinity,
        issued.lifetime,
        Arc::new(ReleaseCounter::default()),
    );
    assert_eq!(
        first
            .resolve_host_control(&forged, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:HandleMetadataMismatch")
    );
    drop(issued);
    drop(other);
    drop(forged);
    assert_eq!(releases.0.load(Ordering::SeqCst), 0);
}

#[test]
fn control_revocation_preserves_real_resource_policy_and_restart_fences_both() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    let old = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    registry
        .set_host_policy("host-a", ForeignExecutionPolicy::trusted_in_process())
        .unwrap();
    registry.revoke_host_controls("host-a").unwrap();
    assert_eq!(
        registry
            .resolve_host_control(&old, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    let fresh = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    let resource = registry.register_resource("host-a", metadata()).unwrap();
    assert_eq!(
        registry
            .set_host_policy("host-a", ForeignExecutionPolicy::trusted_in_process())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    registry.restart_host("host-a").unwrap();
    assert_eq!(
        registry
            .resolve_host_control(&fresh, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
    drop(resource);
    drop(fresh);
    drop(old);
    assert_eq!(releases.0.load(Ordering::SeqCst), 1);
}

#[test]
fn grouped_policy_admission_rejects_late_resource_without_partial_change() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(Arc::clone(&releases));
    registry
        .register_host(ForeignHostRegistration {
            identity: "host-b".into(),
            adapter: "test".into(),
            session_identity: "session-b".into(),
            capabilities: BTreeSet::new(),
            policy: ForeignExecutionPolicy::trusted_in_process(),
            release: releases,
        })
        .unwrap();
    let control = registry
        .register_host_control("host-b", metadata())
        .unwrap();
    let resource = registry.register_resource("host-b", metadata()).unwrap();
    let isolated = ForeignExecutionPolicy {
        trust: crate::foreign::ForeignTrust::Untrusted,
        isolation: crate::foreign::ForeignIsolation::IsolatedProcess,
    };
    let changes = [
        HostPolicyChange::Set {
            host_identity: "host-a",
            policy: isolated,
        },
        HostPolicyChange::Reconfigure {
            host_identity: "host-b",
            policy: isolated,
        },
    ];
    assert_eq!(
        registry
            .prepare_host_policy_changes(&changes)
            .err()
            .unwrap()
            .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    {
        let state = registry.state.lock().unwrap();
        assert_eq!(
            state.hosts.get("host-a").unwrap().policy,
            ForeignExecutionPolicy::trusted_in_process()
        );
        assert_eq!(
            state.hosts.get("host-b").unwrap().policy,
            ForeignExecutionPolicy::trusted_in_process()
        );
    }
    drop(resource);
    registry
        .prepare_host_policy_changes(&changes)
        .unwrap()
        .commit();
    assert_eq!(
        registry
            .state
            .lock()
            .unwrap()
            .hosts
            .get("host-a")
            .unwrap()
            .policy,
        isolated
    );
    assert_eq!(
        registry
            .state
            .lock()
            .unwrap()
            .hosts
            .get("host-b")
            .unwrap()
            .policy,
        isolated
    );
    assert_eq!(
        registry
            .resolve_host_control(&control, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
}

#[test]
fn project_restart_rejects_live_object_then_fences_both_generations() {
    let releases = Arc::new(ReleaseCounter::default());
    let registry = registry(releases);
    let control = registry
        .register_host_control("host-a", metadata())
        .unwrap();
    let resource = registry.register_resource("host-a", metadata()).unwrap();
    assert_eq!(
        registry
            .admit_host_restart("host-a")
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:InvalidCall")
    );
    drop(resource);
    registry.admit_host_restart("host-a").unwrap();
    let change = HostPolicyChange::Restart {
        host_identity: "host-a",
        policy: ForeignExecutionPolicy::trusted_in_process(),
    };
    let before = {
        let state = registry.state.lock().unwrap();
        let host = state.hosts.get("host-a").unwrap();
        (host.generation, host.control_generation)
    };
    registry
        .prepare_host_policy_changes(&[change])
        .unwrap()
        .commit();
    let state = registry.state.lock().unwrap();
    let host = state.hosts.get("host-a").unwrap();
    assert_eq!(host.generation, before.0 + 1);
    assert_eq!(host.control_generation, before.1 + 1);
    assert!(host.controls.is_empty());
    drop(state);
    assert_eq!(
        registry
            .resolve_host_control(&control, &metadata())
            .unwrap_err()
            .identifier(),
        Some("RunMat:Foreign:StaleHandle")
    );
}
