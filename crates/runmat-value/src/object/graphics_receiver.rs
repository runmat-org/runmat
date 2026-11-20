//! Opaque identity carried by a live native graphics object.
//!
//! The plot registry issues one shared lease for each selected object. A
//! numeric route and generation are diagnostic coordinates only; consumers
//! must compare this exact lease against the current registry owner before
//! reading or mutating a graphics object.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub enum GraphicsReceiverKind {
    Figure {
        figure: u32,
    },
    Axes {
        figure: u32,
        index: usize,
    },
    UiTable {
        figure: u32,
        id: u32,
    },
    AppControl {
        figure: u32,
        slot: u32,
    },
    /// The layout property of an exact live app child, never a separate scene node.
    GridLayoutOptions {
        figure: u32,
        slot: u32,
    },
    /// The numeric child key is a diagnostic coordinate, not object authority.
    PlotChild {
        id: u64,
    },
}

#[derive(Debug)]
struct Lease {
    kind: GraphicsReceiverKind,
    generation: u64,
    lifetime: Option<IssuedLifetime>,
}

#[derive(Debug)]
struct IssuedLifetime {
    issuer: Arc<()>,
    retired: AtomicBool,
}

/// A registry's private authority to issue and recognize retired receivers.
#[derive(Debug, Default)]
pub struct GraphicsReceiverIssuer(Arc<()>);

/// Kept only in the owning entry. Unlike receiver references, this is linear:
/// removing the owner retires the exact lease, even if language values keep it.
pub struct GraphicsReceiverOwner(Arc<Lease>);

impl Drop for GraphicsReceiverOwner {
    fn drop(&mut self) {
        if let Some(lifetime) = &self.0.lifetime {
            lifetime.retired.store(true, Ordering::Release);
        }
    }
}

impl GraphicsReceiverIssuer {
    pub fn issue(
        &self,
        kind: GraphicsReceiverKind,
        generation: u64,
    ) -> (GraphicsReceiverRef, GraphicsReceiverOwner) {
        let lease = Arc::new(Lease {
            kind,
            generation,
            lifetime: Some(IssuedLifetime {
                issuer: self.0.clone(),
                retired: AtomicBool::new(false),
            }),
        });
        (
            GraphicsReceiverRef(lease.clone()),
            GraphicsReceiverOwner(lease),
        )
    }

    pub fn is_retired(&self, receiver: &GraphicsReceiverRef) -> bool {
        receiver.0.lifetime.as_ref().is_some_and(|lifetime| {
            Arc::ptr_eq(&self.0, &lifetime.issuer) && lifetime.retired.load(Ordering::Acquire)
        })
    }
}

#[derive(Clone, Debug)]
pub struct GraphicsReceiverRef(Arc<Lease>);

impl PartialEq for GraphicsReceiverRef {
    fn eq(&self, other: &Self) -> bool {
        self.shares_lease(other)
    }
}

impl Eq for GraphicsReceiverRef {}

impl GraphicsReceiverRef {
    /// A detached receiver has no retirement authority. For live authority a
    /// registry must retain the matching lease and compare pointer identity.
    pub fn issued(kind: GraphicsReceiverKind, generation: u64) -> Self {
        Self(Arc::new(Lease {
            kind,
            generation,
            lifetime: None,
        }))
    }

    pub fn kind(&self) -> GraphicsReceiverKind {
        self.0.kind
    }

    pub fn generation(&self) -> u64 {
        self.0.generation
    }

    pub fn shares_lease(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_coordinates_do_not_transfer_graphics_object_authority() {
        let kind = GraphicsReceiverKind::Figure { figure: 7 };
        let selected = GraphicsReceiverRef::issued(kind, 11);
        assert!(selected.shares_lease(&selected.clone()));
        assert!(!selected.shares_lease(&GraphicsReceiverRef::issued(kind, 11)));
        assert_eq!(selected.generation(), 11);
        let issuer = GraphicsReceiverIssuer::default();
        let other_issuer = GraphicsReceiverIssuer::default();
        let (owned, owner) = issuer.issue(kind, 11);
        assert!(!issuer.is_retired(&owned));
        drop(owner);
        assert!(issuer.is_retired(&owned.clone()));
        assert!(!other_issuer.is_retired(&owned));
        assert!(!issuer.is_retired(&selected));
    }
}
