/// Monotonic identity for one committed base-workspace state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WorkspaceRevision(u64);

impl WorkspaceRevision {
    pub const INITIAL: Self = Self(0);

    pub const fn get(self) -> u64 {
        self.0
    }

    pub(super) fn next(self) -> Option<Self> {
        self.0.checked_add(1).map(Self)
    }

    #[cfg(test)]
    pub(super) const fn from_raw(value: u64) -> Self {
        Self(value)
    }
}

/// Producer-side identity of everything a publishing executor frame can
/// observe through one invocation projection: the canonical owner's committed
/// revision and the projection's own write counter. The counter advances on
/// every exclusive access to the projection, so any writer other than the
/// frame that recorded a stamp (a callback, `assignin`, `evalin`, a debugger
/// or a worker publication) changes the stamp before that frame compares it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct WorkspaceEffectStamp {
    canonical: WorkspaceRevision,
    writes: u64,
}

impl WorkspaceEffectStamp {
    pub(super) const fn new(canonical: WorkspaceRevision, writes: u64) -> Self {
        Self { canonical, writes }
    }

    pub const fn canonical(self) -> WorkspaceRevision {
        self.canonical
    }

    pub const fn writes(self) -> u64 {
        self.writes
    }
}
