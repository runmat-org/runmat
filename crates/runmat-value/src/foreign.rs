use runmat_types::{ForeignAffinity, ForeignLifetime, ForeignOwnership, ForeignTypeIdentity};
use std::sync::{Arc, Weak};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ForeignResourceKey {
    pub host_identity: String,
    pub handle: u64,
    pub generation: u64,
}

/// Release sink owned by the runtime foreign registry. The value layer knows
/// only how to notify the owner when the final reference disappears.
pub trait ForeignResourceRelease: std::fmt::Debug + Send + Sync {
    fn release(&self, key: &ForeignResourceKey);
}

#[derive(Debug)]
struct ForeignLease {
    key: ForeignResourceKey,
    // Immutable geometry belongs to the live resource. It is neither part of
    // its identity nor reconstructable from a detached handle.
    column_length: Option<usize>,
    release: Arc<dyn ForeignResourceRelease>,
}

impl Drop for ForeignLease {
    fn drop(&mut self) {
        self.release.release(&self.key);
    }
}

/// Opaque live foreign-runtime reference. The host registry owns the actual
/// resource; the generation fences stale handles after host/session restart.
#[derive(Debug, Clone)]
pub struct ForeignRefData {
    pub host_identity: String,
    pub handle: u64,
    pub generation: u64,
    pub type_identity: ForeignTypeIdentity,
    pub ownership: ForeignOwnership,
    pub affinity: ForeignAffinity,
    pub lifetime: ForeignLifetime,
}

#[derive(Debug, Clone)]
pub struct ForeignRef {
    data: crate::immutable_metadata::ImmutableMetadata<ForeignRefData>,
    lease: Option<Arc<ForeignLease>>,
}

impl std::ops::Deref for ForeignRef {
    type Target = ForeignRefData;
    fn deref(&self) -> &Self::Target {
        self.data.get()
    }
}

/// Non-owning identity for an existing managed foreign reference.
///
/// Adapters use this to preserve handle identity without keeping the foreign
/// resource alive. Upgrading shares the original lease, so dropping any one
/// clone cannot release a resource that another clone still owns.
#[derive(Debug, Clone)]
pub struct WeakForeignRef {
    data: crate::immutable_metadata::ImmutableMetadata<ForeignRefData>,
    lease: Weak<ForeignLease>,
}

impl ForeignRef {
    pub fn detached(
        key: ForeignResourceKey,
        type_identity: ForeignTypeIdentity,
        ownership: ForeignOwnership,
        affinity: ForeignAffinity,
        lifetime: ForeignLifetime,
    ) -> Self {
        Self::from_parts(key, type_identity, ownership, affinity, lifetime, None)
    }

    pub fn managed(
        key: ForeignResourceKey,
        type_identity: ForeignTypeIdentity,
        ownership: ForeignOwnership,
        affinity: ForeignAffinity,
        lifetime: ForeignLifetime,
        release: Arc<dyn ForeignResourceRelease>,
    ) -> Self {
        Self::managed_with_column_length(
            key,
            type_identity,
            ownership,
            affinity,
            lifetime,
            release,
            None,
        )
    }

    /// Register a fixed-length column at lease creation. Clones and upgraded
    /// weak references see the same length without consulting the host.
    pub fn managed_with_column_length(
        key: ForeignResourceKey,
        type_identity: ForeignTypeIdentity,
        ownership: ForeignOwnership,
        affinity: ForeignAffinity,
        lifetime: ForeignLifetime,
        release: Arc<dyn ForeignResourceRelease>,
        column_length: Option<usize>,
    ) -> Self {
        let lease = Arc::new(ForeignLease {
            key: key.clone(),
            column_length,
            release,
        });
        Self::from_parts(
            key,
            type_identity,
            ownership,
            affinity,
            lifetime,
            Some(lease),
        )
    }

    fn from_parts(
        key: ForeignResourceKey,
        type_identity: ForeignTypeIdentity,
        ownership: ForeignOwnership,
        affinity: ForeignAffinity,
        lifetime: ForeignLifetime,
        lease: Option<Arc<ForeignLease>>,
    ) -> Self {
        Self {
            data: crate::immutable_metadata::ImmutableMetadata::new(ForeignRefData {
                host_identity: key.host_identity,
                handle: key.handle,
                generation: key.generation,
                type_identity,
                ownership,
                affinity,
                lifetime,
            }),
            lease,
        }
    }

    pub fn resource_key(&self) -> ForeignResourceKey {
        ForeignResourceKey {
            host_identity: self.host_identity.clone(),
            handle: self.handle,
            generation: self.generation,
        }
    }

    pub fn column_length(&self) -> Option<usize> {
        self.lease.as_ref()?.column_length
    }

    pub fn is_managed(&self) -> bool {
        self.lease.is_some()
    }

    /// Prove that two references share the same registry-issued lease, not
    /// merely the same public host/handle/generation fields.
    pub fn shares_managed_lease(&self, other: &Self) -> bool {
        match (&self.lease, &other.lease) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            _ => false,
        }
    }

    pub fn is_same_resource(&self, other: &Self) -> bool {
        self.host_identity == other.host_identity
            && self.handle == other.handle
            && self.generation == other.generation
    }

    pub fn downgrade(&self) -> Option<WeakForeignRef> {
        Some(WeakForeignRef {
            data: self.data.clone(),
            lease: Arc::downgrade(self.lease.as_ref()?),
        })
    }

    fn payload_bytes(
        data: &ForeignRefData,
    ) -> Result<usize, crate::ExactHostNumericAllocationError> {
        data.host_identity
            .capacity()
            .checked_add(data.type_identity.family.capacity())
            .and_then(|bytes| bytes.checked_add(data.type_identity.name.capacity()))
            .ok_or(crate::ExactHostNumericAllocationError::LayoutOverflow)
    }
    /// Exact metadata only: the registry's independent lease/release authority
    /// is not certified by this claim and remains owned by that registry.
    pub fn metadata_unclaimed_bytes(
        &self,
    ) -> Result<Option<usize>, crate::ExactHostNumericAllocationError> {
        self.data.unclaimed_bytes(Self::payload_bytes)
    }
    pub fn try_promote_metadata(
        &self,
        permit: &dyn crate::ExactHostAllocationPermit,
    ) -> Result<(), crate::ExactHostNumericAllocationError> {
        self.data.promote(permit, Self::payload_bytes)
    }
}

impl WeakForeignRef {
    pub fn upgrade(&self) -> Option<ForeignRef> {
        Some(ForeignRef {
            data: self.data.clone(),
            lease: Some(self.lease.upgrade()?),
        })
    }
}

impl PartialEq for ForeignRef {
    fn eq(&self, other: &Self) -> bool {
        self.is_same_resource(other)
            && self.type_identity == other.type_identity
            && self.ownership == other.ownership
            && self.affinity == other.affinity
            && self.lifetime == other.lifetime
    }
}

impl Eq for ForeignRef {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[derive(Debug)]
    struct NoopRelease;

    impl ForeignResourceRelease for NoopRelease {
        fn release(&self, _key: &ForeignResourceKey) {}
    }

    #[derive(Debug)]
    struct CountingRelease(AtomicUsize);

    impl ForeignResourceRelease for CountingRelease {
        fn release(&self, _key: &ForeignResourceKey) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn reference(generation: u64) -> ForeignRef {
        ForeignRef::managed(
            ForeignResourceKey {
                host_identity: "host-a".into(),
                handle: 17,
                generation,
            },
            ForeignTypeIdentity {
                family: "java".into(),
                name: "java.lang.StringBuilder".into(),
                version: 1,
            },
            ForeignOwnership::Shared,
            ForeignAffinity::OriginProcess,
            ForeignLifetime::Session,
            Arc::new(NoopRelease),
        )
    }

    #[test]
    fn resource_identity_includes_host_handle_and_generation() {
        let current = reference(3);
        assert!(current.is_same_resource(&current.clone()));
        assert!(!current.is_same_resource(&reference(4)));

        let different_host = ForeignRef::detached(
            ForeignResourceKey {
                host_identity: "host-b".into(),
                handle: current.handle,
                generation: current.generation,
            },
            current.type_identity.clone(),
            current.ownership,
            current.affinity,
            current.lifetime,
        );
        assert!(!current.is_same_resource(&different_host));
    }

    #[test]
    fn weak_upgrade_shares_one_managed_lease() {
        let release = Arc::new(CountingRelease(AtomicUsize::new(0)));
        let reference = ForeignRef::managed_with_column_length(
            ForeignResourceKey {
                host_identity: "host-a".into(),
                handle: 19,
                generation: 1,
            },
            ForeignTypeIdentity {
                family: "native-ffi".into(),
                name: "lib.pointer".into(),
                version: 1,
            },
            ForeignOwnership::Owned,
            ForeignAffinity::OriginProcess,
            ForeignLifetime::Session,
            release.clone(),
            Some(3),
        );
        let weak = reference.downgrade().unwrap();
        let upgraded = weak.upgrade().unwrap();
        assert!(reference.shares_managed_lease(&upgraded));
        assert_eq!(upgraded.column_length(), Some(3));
        assert_eq!(
            reference.host_identity.as_ptr(),
            upgraded.host_identity.as_ptr()
        );
        assert_eq!(
            reference.type_identity.family.as_ptr(),
            upgraded.type_identity.family.as_ptr()
        );
        assert_eq!(
            reference.type_identity.name.as_ptr(),
            upgraded.type_identity.name.as_ptr()
        );
        drop(reference);
        assert_eq!(release.0.load(Ordering::Relaxed), 0);
        drop(upgraded);
        assert_eq!(release.0.load(Ordering::Relaxed), 1);
        assert!(weak.upgrade().is_none());
    }
}
