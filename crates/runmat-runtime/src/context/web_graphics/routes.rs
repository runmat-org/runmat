//! Per-session Browser routes. A provisional route owns a slot but is not
//! visible to input, Figure updates, or a newer reservation.

use std::{
    collections::BTreeMap,
    rc::{Rc, Weak},
};

pub(crate) const MAX_WEB_APP_SURFACES: usize = 16;

pub(crate) struct SurfaceRoutes<T> {
    live: BTreeMap<u32, Rc<T>>,
    opening: Weak<()>,
    provisional: Option<(u32, Rc<T>)>,
}

impl<T> SurfaceRoutes<T> {
    pub(crate) fn new(initial: Option<(u32, Rc<T>)>) -> Self {
        Self {
            live: initial.into_iter().collect(),
            opening: Weak::new(),
            provisional: None,
        }
    }

    pub(crate) fn begin_opening(&mut self) -> Option<Rc<()>> {
        if self.live.len() >= MAX_WEB_APP_SURFACES
            || self.is_opening()
            || self.provisional.is_some()
        {
            return None;
        }
        let token = Rc::new(());
        self.opening = Rc::downgrade(&token);
        Some(token)
    }

    pub(crate) fn is_opening(&self) -> bool {
        self.opening.strong_count() != 0
    }

    pub(crate) fn install_provisional(&mut self, token: &Rc<()>, id: u32, route: Rc<T>) -> bool {
        if !self.owns_opening(token) || self.provisional.is_some() || self.live.contains_key(&id) {
            return false;
        }
        self.provisional = Some((id, route));
        true
    }

    pub(crate) fn owns_provisional(&self, token: &Rc<()>, expected: &Rc<T>) -> bool {
        self.owns_opening(token)
            && self
                .provisional
                .as_ref()
                .is_some_and(|(_, route)| Rc::ptr_eq(route, expected))
    }

    pub(crate) fn publish(&mut self, token: &Rc<()>, expected: &Rc<T>) -> bool {
        if !self.owns_provisional(token, expected) {
            return false;
        }
        let (id, route) = self.provisional.take().expect("checked provisional route");
        self.opening = Weak::new();
        debug_assert!(!self.live.contains_key(&id));
        self.live.insert(id, route);
        true
    }

    /// Extract a retired route before calling any host cleanup.
    pub(crate) fn abandon_opening(&mut self, token: &Rc<()>) -> Option<Rc<T>> {
        if !self.owns_opening(token) {
            return None;
        }
        self.opening = Weak::new();
        self.provisional.take().map(|(_, route)| route)
    }

    pub(crate) fn provisional(&self) -> Option<&Rc<T>> {
        self.provisional.as_ref().map(|(_, route)| route)
    }

    pub(crate) fn live(&self, id: u32) -> Option<&Rc<T>> {
        self.live.get(&id)
    }

    pub(crate) fn live_routes(&self) -> impl Iterator<Item = &Rc<T>> {
        self.live.values()
    }

    pub(crate) fn remove_live(&mut self, id: u32, expected: &Rc<T>) -> Option<Rc<T>> {
        if !self
            .live(id)
            .is_some_and(|route| Rc::ptr_eq(route, expected))
        {
            return None;
        }
        self.live.remove(&id)
    }

    pub(crate) fn remove_provisional(&mut self, expected: &Rc<T>) -> Option<Rc<T>> {
        if !self
            .provisional()
            .is_some_and(|route| Rc::ptr_eq(route, expected))
        {
            return None;
        }
        self.opening = Weak::new();
        self.provisional.take().map(|(_, route)| route)
    }

    pub(crate) fn drain(&mut self) -> impl Iterator<Item = Rc<T>> {
        self.opening = Weak::new();
        std::mem::take(&mut self.live)
            .into_values()
            .chain(self.provisional.take().map(|(_, route)| route))
    }

    fn owns_opening(&self, token: &Rc<()>) -> bool {
        Weak::ptr_eq(&self.opening, &Rc::downgrade(token))
    }
}
