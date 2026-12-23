use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, Weak};
use std::thread::ThreadId;

use runmat_types::{
    ForeignAffinity, ForeignCapability, ForeignLifetime, ForeignOwnership, ForeignTypeIdentity,
};
use runmat_value::{ForeignRef, ForeignResourceKey, ForeignResourceRelease};

mod control;
use control::ControlRecord;
pub use control::{HostPolicyChange, PreparedHostPolicyChanges, PreparedHostReconfiguration};

use super::{foreign_error, ForeignErrorKind, ForeignExecutionPolicy};
use crate::RuntimeError;

pub trait ForeignHostRelease: std::fmt::Debug + Send + Sync {
    fn release(&self, key: &ForeignResourceKey);
}

#[derive(Debug, Clone)]
pub struct ForeignHostRegistration {
    pub identity: String,
    pub adapter: String,
    pub session_identity: String,
    pub capabilities: BTreeSet<ForeignCapability>,
    pub policy: ForeignExecutionPolicy,
    pub release: Arc<dyn ForeignHostRelease>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignResourceMetadata {
    pub type_identity: ForeignTypeIdentity,
    pub ownership: ForeignOwnership,
    pub affinity: ForeignAffinity,
    pub lifetime: ForeignLifetime,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ForeignResolvedResource {
    pub key: ForeignResourceKey,
    pub adapter: String,
    pub session_identity: String,
    pub metadata: ForeignResourceMetadata,
    pub policy: ForeignExecutionPolicy,
}

#[derive(Debug, Clone)]
struct ResourceRecord {
    metadata: ForeignResourceMetadata,
}

#[derive(Debug)]
struct HostRecord {
    adapter: String,
    session_identity: String,
    generation: u64,
    control_generation: u64,
    next_resource: u64,
    retired: bool,
    capabilities: BTreeSet<ForeignCapability>,
    policy: ForeignExecutionPolicy,
    origin_thread: ThreadId,
    release: Arc<dyn ForeignHostRelease>,
    resources: BTreeMap<u64, ResourceRecord>,
    controls: BTreeMap<u64, ControlRecord>,
}

#[derive(Debug, Default)]
struct RegistryState {
    hosts: BTreeMap<String, HostRecord>,
}

#[derive(Clone, Debug, Default)]
pub struct ForeignHandleRegistry {
    state: Arc<Mutex<RegistryState>>,
}

#[derive(Debug)]
struct RegistryLeaseRelease {
    state: Weak<Mutex<RegistryState>>,
}

impl ForeignResourceRelease for RegistryLeaseRelease {
    fn release(&self, key: &ForeignResourceKey) {
        let Some(state) = self.state.upgrade() else {
            return;
        };
        let release = {
            let Ok(mut state) = state.lock() else {
                return;
            };
            let Some(host) = state.hosts.get_mut(&key.host_identity) else {
                return;
            };
            if host.generation != key.generation || host.resources.remove(&key.handle).is_none() {
                return;
            }
            Arc::clone(&host.release)
        };
        release.release(key);
    }
}

impl ForeignHandleRegistry {
    pub fn set_host_policy(
        &self,
        host_identity: &str,
        policy: ForeignExecutionPolicy,
    ) -> Result<(), RuntimeError> {
        let mut state = self.state.lock().map_err(|_| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                "foreign host registry lock was poisoned",
            )
        })?;
        control::host_policy_available(&state, host_identity)?;
        let host = state
            .hosts
            .get_mut(host_identity)
            .expect("validated host remains registered under held lock");
        host.policy = policy;
        Ok(())
    }

    pub fn register_host(
        &self,
        registration: ForeignHostRegistration,
    ) -> Result<u64, RuntimeError> {
        if registration.identity.trim().is_empty()
            || registration.adapter.trim().is_empty()
            || registration.session_identity.trim().is_empty()
        {
            return Err(foreign_error(
                ForeignErrorKind::HostUnavailable,
                "foreign host identity, adapter, and session must be non-empty",
            ));
        }
        let mut state = self.state.lock().map_err(|_| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                "foreign host registry lock was poisoned",
            )
        })?;
        if state.hosts.contains_key(&registration.identity) {
            return Err(foreign_error(
                ForeignErrorKind::HostAlreadyRegistered,
                format!(
                    "foreign host {} is already registered",
                    registration.identity
                ),
            ));
        }
        state.hosts.insert(
            registration.identity,
            HostRecord {
                adapter: registration.adapter,
                session_identity: registration.session_identity,
                generation: 1,
                control_generation: 1,
                next_resource: 1,
                retired: false,
                capabilities: registration.capabilities,
                policy: registration.policy,
                origin_thread: std::thread::current().id(),
                release: registration.release,
                resources: BTreeMap::new(),
                controls: BTreeMap::new(),
            },
        );
        Ok(1)
    }

    pub fn register_resource(
        &self,
        host_identity: &str,
        metadata: ForeignResourceMetadata,
    ) -> Result<ForeignRef, RuntimeError> {
        let key = {
            let mut state = self.state.lock().map_err(|_| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    "foreign host registry lock was poisoned",
                )
            })?;
            let host = state.hosts.get_mut(host_identity).ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    format!("foreign host {host_identity} is not registered"),
                )
            })?;
            if host.retired {
                return Err(foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    "foreign host identity has been retired",
                ));
            }
            let handle = host.next_resource;
            host.next_resource = host.next_resource.checked_add(1).ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    format!("foreign host {host_identity} exhausted its handle space"),
                )
            })?;
            host.resources.insert(
                handle,
                ResourceRecord {
                    metadata: metadata.clone(),
                },
            );
            ForeignResourceKey {
                host_identity: host_identity.to_string(),
                handle,
                generation: host.generation,
            }
        };
        Ok(ForeignRef::managed(
            key,
            metadata.type_identity,
            metadata.ownership,
            metadata.affinity,
            metadata.lifetime,
            Arc::new(RegistryLeaseRelease {
                state: Arc::downgrade(&self.state),
            }),
        ))
    }

    pub fn resolve(
        &self,
        reference: &ForeignRef,
        required: ForeignCapability,
    ) -> Result<ForeignResolvedResource, RuntimeError> {
        let state = self.state.lock().map_err(|_| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                "foreign host registry lock was poisoned",
            )
        })?;
        let host = state.hosts.get(&reference.host_identity).ok_or_else(|| {
            foreign_error(
                ForeignErrorKind::HostUnavailable,
                format!("foreign host {} is not registered", reference.host_identity),
            )
        })?;
        if host.generation != reference.generation {
            return Err(foreign_error(
                ForeignErrorKind::StaleHandle,
                format!(
                    "foreign handle {} belongs to generation {}, current generation is {}",
                    reference.handle, reference.generation, host.generation
                ),
            ));
        }
        if !host.capabilities.contains(&required) {
            return Err(foreign_error(
                ForeignErrorKind::CapabilityUnavailable,
                format!(
                    "foreign host {} lacks {required:?}",
                    reference.host_identity
                ),
            ));
        }
        let resource = host.resources.get(&reference.handle).ok_or_else(|| {
            foreign_error(
                ForeignErrorKind::StaleHandle,
                format!("foreign handle {} has been released", reference.handle),
            )
        })?;
        if resource.metadata.type_identity != reference.type_identity
            || resource.metadata.ownership != reference.ownership
            || resource.metadata.affinity != reference.affinity
            || resource.metadata.lifetime != reference.lifetime
        {
            return Err(foreign_error(
                ForeignErrorKind::HandleMetadataMismatch,
                "foreign reference metadata does not match the registered resource",
            ));
        }
        if matches!(reference.affinity, ForeignAffinity::OriginThread)
            && host.origin_thread != std::thread::current().id()
        {
            return Err(foreign_error(
                ForeignErrorKind::AffinityViolation,
                "foreign resource must be used on its originating thread",
            ));
        }
        Ok(ForeignResolvedResource {
            key: reference.resource_key(),
            adapter: host.adapter.clone(),
            session_identity: host.session_identity.clone(),
            metadata: resource.metadata.clone(),
            policy: host.policy,
        })
    }

    pub fn restart_host(&self, host_identity: &str) -> Result<u64, RuntimeError> {
        let (release, keys, generation) = {
            let mut state = self.state.lock().map_err(|_| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    "foreign host registry lock was poisoned",
                )
            })?;
            let host = state.hosts.get_mut(host_identity).ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    format!("foreign host {host_identity} is not registered"),
                )
            })?;
            let previous_generation = host.generation;
            let next_generation = host.generation.checked_add(1).ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    format!("foreign host {host_identity} exhausted its generation space"),
                )
            })?;
            let next_control_generation =
                host.control_generation.checked_add(1).ok_or_else(|| {
                    foreign_error(
                        ForeignErrorKind::HostUnavailable,
                        "foreign host control generation exhausted",
                    )
                })?;
            let keys = host
                .resources
                .keys()
                .map(|handle| ForeignResourceKey {
                    host_identity: host_identity.to_string(),
                    handle: *handle,
                    generation: previous_generation,
                })
                .collect::<Vec<_>>();
            host.resources.clear();
            host.generation = next_generation;
            host.control_generation = next_control_generation;
            host.controls.clear();
            // Control and object generations can differ after reconfiguration.
            // Never recycle an ID: a previous control's public resource key
            // must not equal a newly issued ordinary object's key.
            (Arc::clone(&host.release), keys, host.generation)
        };
        for key in keys {
            release.release(&key);
        }
        Ok(generation)
    }

    /// Abandon a host whose owning asynchronous call was dropped. This must
    /// revoke authority without an async cleanup step or a fallible restart:
    /// a poisoned lock and exhausted generation must never leave old handles
    /// valid after the child has been destroyed.
    pub(crate) fn abandon_host_sync(&self, host_identity: &str) {
        let (release, keys) = {
            let mut state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let Some(host) = state.hosts.get_mut(host_identity) else {
                return;
            };
            let keys = host
                .resources
                .keys()
                .map(|handle| ForeignResourceKey {
                    host_identity: host_identity.to_owned(),
                    handle: *handle,
                    generation: host.generation,
                })
                .collect::<Vec<_>>();
            let release = Arc::clone(&host.release);
            match (
                host.generation.checked_add(1),
                host.control_generation.checked_add(1),
            ) {
                (Some(generation), Some(control_generation)) => {
                    host.resources.clear();
                    host.controls.clear();
                    host.generation = generation;
                    host.control_generation = control_generation;
                }
                _ => {
                    // Keep this identity occupied forever. Re-registering it
                    // at generation one could alias an old public resource key.
                    host.resources.clear();
                    host.controls.clear();
                    host.retired = true;
                }
            }
            (release, keys)
        };
        for key in keys {
            release.release(&key);
        }
    }

    pub fn unregister_host(&self, host_identity: &str) -> Result<(), RuntimeError> {
        let host = {
            let mut state = self.state.lock().map_err(|_| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    "foreign host registry lock was poisoned",
                )
            })?;
            if state
                .hosts
                .get(host_identity)
                .is_some_and(|host| host.retired)
            {
                return Err(foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    "retired foreign host identity cannot be recycled",
                ));
            }
            state.hosts.remove(host_identity).ok_or_else(|| {
                foreign_error(
                    ForeignErrorKind::HostUnavailable,
                    format!("foreign host {host_identity} is not registered"),
                )
            })?
        };
        for handle in host.resources.keys() {
            host.release.release(&ForeignResourceKey {
                host_identity: host_identity.to_string(),
                handle: *handle,
                generation: host.generation,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
