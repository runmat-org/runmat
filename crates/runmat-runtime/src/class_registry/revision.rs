/// Registry identity used by method, protocol, event, and name admissions.
/// A selected immutable class product can never collide with a mutable
/// session generation, even if either counter wraps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ClassRegistryRevision {
    Current(u64),
    Selected(u64),
}

#[cfg(test)]
mod tests;
