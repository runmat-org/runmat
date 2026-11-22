//! Opaque identity carried by a live native graphics object.
//!
//! The plot registry issues one shared lease for each selected object. A
//! numeric route and generation are diagnostic coordinates only; consumers
//! must compare this exact lease against the current registry owner before
//! reading or mutating a graphics object.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum GraphicsGridChild {
    AppControl(u32),
    UiTable(u32),
    UiAxes(usize),
}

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
    /// Stable menu identity. The owning Figure and paint slot can change.
    Menu,
    /// The layout property of an exact live app child, never a separate scene node.
    GridLayoutOptions {
        figure: u32,
        child: GraphicsGridChild,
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
    menu_figure: Option<AtomicU32>,
}

/// A registry's private authority to issue and recognize retired receivers.
#[derive(Debug, Default)]
pub struct GraphicsReceiverIssuer(Arc<()>);

/// Kept only in the owning entry. Unlike receiver references, this is linear:
/// removing the owner retires the exact lease, even if language values keep it.
pub struct GraphicsReceiverOwner(Arc<Lease>);

/// Linear lifetime and lookup-route authority for the registry's menu entry.
pub struct GraphicsMenuReceiverOwner(GraphicsReceiverOwner);

impl GraphicsMenuReceiverOwner {
    /// The menu's registry calls this only inside its validated publication
    /// transaction. This coordinate is a lookup route, not receiver authority.
    pub fn move_menu(&mut self, figure: u32) {
        let GraphicsReceiverOwner(lease) = &self.0;
        lease
            .lifetime
            .as_ref()
            .and_then(|lifetime| lifetime.menu_figure.as_ref())
            .expect("owned menu receiver")
            .store(figure, Ordering::Release);
    }
}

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
        self.issue_with_menu_figure(kind, generation, None)
    }

    pub fn issue_menu(
        &self,
        generation: u64,
        figure: u32,
    ) -> (GraphicsReceiverRef, GraphicsMenuReceiverOwner) {
        let (receiver, owner) =
            self.issue_with_menu_figure(GraphicsReceiverKind::Menu, generation, Some(figure));
        (receiver, GraphicsMenuReceiverOwner(owner))
    }

    fn issue_with_menu_figure(
        &self,
        kind: GraphicsReceiverKind,
        generation: u64,
        menu_figure: Option<u32>,
    ) -> (GraphicsReceiverRef, GraphicsReceiverOwner) {
        let lease = Arc::new(Lease {
            kind,
            generation,
            lifetime: Some(IssuedLifetime {
                issuer: self.0.clone(),
                retired: AtomicBool::new(false),
                menu_figure: menu_figure.map(AtomicU32::new),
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

    /// Resolve the candidate Figure for a live menu. The registry must still
    /// match the exact receiver, owner and requested scene.
    pub fn menu_figure(&self) -> Option<u32> {
        let lifetime = self.0.lifetime.as_ref()?;
        if lifetime.retired.load(Ordering::Acquire) {
            return None;
        }
        Some(lifetime.menu_figure.as_ref()?.load(Ordering::Acquire))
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

        let (menu, mut menu_owner) = issuer.issue_menu(12, 7);
        let original = menu.clone();
        assert_eq!(menu.menu_figure(), Some(7));
        menu_owner.move_menu(9);
        assert_eq!(original.menu_figure(), Some(9));
        assert!(menu.shares_lease(&original));
        let fake = GraphicsReceiverRef::issued(GraphicsReceiverKind::Menu, menu.generation());
        assert_eq!(fake.menu_figure(), None);
        assert!(!menu.shares_lease(&fake));
        drop(menu_owner);
        assert!(issuer.is_retired(&original));
        assert_eq!(menu.menu_figure(), None);
    }
}
