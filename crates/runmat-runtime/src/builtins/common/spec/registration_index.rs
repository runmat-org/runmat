//! Borrowed index over the spec owner's existing physical registrations.
use super::FusionSpecRegistration;

#[cfg(not(target_arch = "wasm32"))]
static INDEX: std::sync::LazyLock<Vec<FusionSpecRegistration>> = std::sync::LazyLock::new(|| {
    let mut entries: Vec<_> = super::builtin_fusion_spec_registrations().collect();
    entries.sort_by_key(|entry| entry.builtin_path);
    entries
});

pub(super) fn with_registrations<R>(
    owner: &str,
    visit: impl FnOnce(&[FusionSpecRegistration]) -> R,
) -> R {
    #[cfg(not(target_arch = "wasm32"))]
    {
        visit(matching(&INDEX, owner))
    }
    #[cfg(target_arch = "wasm32")]
    {
        super::wasm_registry::with_fusion_index(|entries| visit(matching(entries, owner)))
    }
}

fn matching<'a>(
    entries: &'a [FusionSpecRegistration],
    owner: &str,
) -> &'a [FusionSpecRegistration] {
    let first = entries.partition_point(|entry| entry.builtin_path < owner);
    let count = entries[first..].partition_point(|entry| entry.builtin_path == owner);
    &entries[first..first + count]
}

#[cfg(any(test, target_arch = "wasm32"))]
pub(super) fn insert(
    entries: &mut Vec<FusionSpecRegistration>,
    registration: FusionSpecRegistration,
) {
    let at = entries.partition_point(|entry| entry.builtin_path <= registration.builtin_path);
    entries.insert(at, registration);
}

#[cfg(all(test, not(target_arch = "wasm32")))]
thread_local! {
    pub(super) static INVENTORY_TRAVERSALS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests;
