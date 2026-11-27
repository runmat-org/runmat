//! Mutator threads and the stop-the-world safepoint handshake.
//!
//! Roots are thread-owned: stack and variable roots point into a thread's own
//! frames, and external providers keep per-thread state. A collection or a
//! reachability snapshot on one thread therefore runs only while every other
//! attached mutator thread is stopped at a safepoint, where it has published
//! its own roots as handles. A thread computes and publishes its roots on its
//! own thread, so no root storage is read across threads.
//!
//! A thread attaches when it first allocates or registers a thread-local root
//! and detaches when it exits. Safepoints are the points where the thread
//! could collect by itself (allocation entry, collection entry, the slot after
//! a rooted allocation), plus explicit [`gc_safepoint`] polls. Crates that
//! cannot depend on this one poll through `runmat_gc_api::safepoint_poll`,
//! which shares the stop flag and calls [`gc_safepoint`]. A thread that
//! blocks without polling should wrap the wait in [`GcSafeRegion`].
//!
//! The stop is bounded: when another thread does not reach a safepoint in
//! time, the caller defers its collection rather than miss that thread's roots.

use crate::GcHandle;
use parking_lot::{Condvar, Mutex};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread::ThreadId;
use std::time::Duration;

/// How long an explicit collection waits for other threads to stop.
pub(crate) const EXPLICIT_STOP_WAIT: Duration = Duration::from_millis(250);
/// How long an allocation-triggered collection waits for other threads to stop.
pub(crate) const AUTOMATIC_STOP_WAIT: Duration = Duration::from_millis(10);
/// After an automatic stop times out, automatic collections defer without
/// requesting a stop for this long, so running threads are not stalled again.
const AUTOMATIC_STOP_BACKOFF: Duration = Duration::from_millis(50);

/// `complete: false` means the thread could not read its roots, so no
/// collection may run until it resumes. Published roots live in
/// `GarbageCollector::published_roots`.
enum MutatorState {
    /// Running mutator code; its roots are unknown to other threads.
    Running,
    /// Stopped at a safepoint for stop `generation`, with published roots.
    /// When that stop ends the thread runs to its next safepoint before it
    /// counts as stopped again, so back-to-back stops cannot starve it.
    Parked { complete: bool, generation: u64 },
    /// Inside a blocking wait that does not touch GC values.
    SafeRegion { complete: bool },
    /// Leaving a safe region while a stop is active; it runs once that stop
    /// ends, so later stops must wait for it like a running thread.
    Leaving,
}

/// Store this thread's published roots; called with the world lock held.
fn publish(me: ThreadId, roots: Option<Vec<GcHandle>>) -> bool {
    let mut published = crate::GC.published_roots.lock();
    match roots {
        Some(roots) => {
            published.insert(me, roots);
            true
        }
        None => {
            published.remove(&me);
            false
        }
    }
}

/// Drop this thread's published roots when it runs again or detaches; called
/// with the world lock held.
fn unpublish(me: ThreadId) {
    crate::GC.published_roots.lock().remove(&me);
}

struct Mutator {
    state: MutatorState,
    registered_roots: usize,
    external_roots: bool,
}

#[derive(Default)]
struct World {
    mutators: HashMap<ThreadId, Mutator>,
    stop_owner: Option<ThreadId>,
    /// Nesting depth of the owner's stop.
    stop_depth: usize,
    /// Incremented when a stop begins.
    stop_generation: u64,
}

static WORLD: once_cell::sync::Lazy<Mutex<World>> =
    once_cell::sync::Lazy::new(|| Mutex::new(World::default()));
static WORLD_CHANGED: Condvar = Condvar::new();
/// Milliseconds since `BACKOFF_ORIGIN` before which automatic stops are skipped.
static AUTOMATIC_BACKOFF_UNTIL: AtomicU64 = AtomicU64::new(0);
static BACKOFF_ORIGIN: once_cell::sync::Lazy<runmat_time::Instant> =
    once_cell::sync::Lazy::new(runmat_time::Instant::now);

struct Attachment;

impl Drop for Attachment {
    fn drop(&mut self) {
        let me = std::thread::current().id();
        let mut world = WORLD.lock();
        world.mutators.remove(&me);
        unpublish(me);
        drop(world);
        WORLD_CHANGED.notify_all();
    }
}

thread_local! {
    static ATTACHED: Cell<bool> = const { Cell::new(false) };
    static ATTACHMENT: Attachment = const { Attachment };
    static SAFE_REGION_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Ask the other attached threads to stop. Their polls through
/// `runmat_gc_api::safepoint_poll` reach [`gc_safepoint`].
fn request_stop() {
    runmat_gc_api::install_safepoint_handler(gc_safepoint);
    runmat_gc_api::set_stop_requested(true);
}

fn is_attached() -> bool {
    ATTACHED.try_with(Cell::get).unwrap_or(false)
}

/// Wait until the stop another thread owns now has ended. A thread entering
/// or resuming mutator work must not run while that stop relies on its
/// absence; a stop that begins later counts it as running.
fn wait_out_current_stop(world: &mut parking_lot::MutexGuard<'_, World>, me: ThreadId) {
    let generation = world.stop_generation;
    while world.stop_owner.is_some_and(|owner| owner != me) && world.stop_generation == generation {
        WORLD_CHANGED.wait(world);
    }
}

/// Attach the current thread as a mutator. Collections on other threads then
/// wait for it to publish its roots at a safepoint. Threads that are being torn
/// down stay detached.
pub fn gc_attach_current_thread() {
    if is_attached() {
        return;
    }
    if ATTACHMENT.try_with(|_| ()).is_err() {
        return;
    }
    let me = std::thread::current().id();
    let mut world = WORLD.lock();
    wait_out_current_stop(&mut world, me);
    world.mutators.entry(me).or_insert(Mutator {
        state: MutatorState::Running,
        registered_roots: 0,
        external_roots: false,
    });
    drop(world);
    let _ = ATTACHED.try_with(|attached| attached.set(true));
}

/// Record that this thread keeps GC roots in an external provider's
/// thread-local state (for example class static values).
pub fn gc_note_external_roots_on_current_thread() {
    gc_attach_current_thread();
    if let Some(mutator) = WORLD.lock().mutators.get_mut(&std::thread::current().id()) {
        mutator.external_roots = true;
    }
}

pub(crate) fn note_registered_roots(added: usize, removed: usize) {
    if added != 0 {
        gc_attach_current_thread();
    }
    if added == removed {
        return;
    }
    if let Some(mutator) = WORLD.lock().mutators.get_mut(&std::thread::current().id()) {
        mutator.registered_roots = (mutator.registered_roots + added).saturating_sub(removed);
    }
}

/// Whether another thread holds registered or external roots, whose Values
/// this thread cannot visit.
pub(crate) fn other_threads_hold_roots() -> bool {
    let me = std::thread::current().id();
    WORLD
        .lock()
        .mutators
        .iter()
        .any(|(id, mutator)| *id != me && (mutator.registered_roots != 0 || mutator.external_roots))
}

/// Whether a thread other than the caller holds registered roots or keeps
/// roots in an external provider's thread-local state. Visitors that need
/// every live Value (not handles) answer "unavailable" while this is true.
pub fn gc_other_threads_hold_roots() -> bool {
    other_threads_hold_roots()
}

/// Stop at a safepoint if another thread requested a stop. `extra` names
/// handles this thread holds outside its roots at this point (for example the
/// children of a value it is about to allocate); they are published with its
/// roots.
pub(crate) fn poll(extra: impl FnOnce() -> Vec<GcHandle>) {
    poll_inner(extra, true);
}

/// `park_when_incomplete: false` makes this an optional safepoint: when the
/// thread cannot read its own roots here (for example while its class state
/// is mutably borrowed), it keeps running and stops at a later safepoint.
/// Parking with incomplete roots would make the stop's collection or
/// reachability query give up at once.
fn poll_inner(extra: impl FnOnce() -> Vec<GcHandle>, park_when_incomplete: bool) {
    if !runmat_gc_api::stop_requested() || !is_attached() {
        return;
    }
    let me = std::thread::current().id();
    {
        let world = WORLD.lock();
        if world.stop_owner.is_none_or(|owner| owner == me) {
            return;
        }
    }
    let published = crate::current_thread_roots().map(|mut roots| {
        roots.extend(extra());
        roots
    });
    if published.is_none() && !park_when_incomplete {
        return;
    }
    let mut world = WORLD.lock();
    if world.stop_owner.is_none_or(|owner| owner == me) {
        return;
    }
    let complete = publish(me, published);
    let generation = world.stop_generation;
    if let Some(mutator) = world.mutators.get_mut(&me) {
        mutator.state = MutatorState::Parked {
            complete,
            generation,
        };
    }
    WORLD_CHANGED.notify_all();
    wait_out_current_stop(&mut world, me);
    if let Some(mutator) = world.mutators.get_mut(&me) {
        mutator.state = MutatorState::Running;
    }
    unpublish(me);
}

/// Stop at a safepoint if another thread requested a stop. Call this only
/// where every GC handle the thread still needs is rooted. The thread stops
/// only when it can read its own roots; otherwise it keeps running and stops
/// at a later safepoint. Long loops that allocate no GC values (compiler
/// passes, code generation, artifact decoding) call this through
/// `runmat_gc_api::safepoint_poll`, so a stop does not wait for them.
pub fn gc_safepoint() {
    poll_inner(Vec::new, false);
}

/// Marks a blocking wait during which the thread neither touches GC values
/// nor changes its roots. Its roots are published on entry, so collections on
/// other threads need not wait for it. Leaving the region waits for a running
/// collection to finish. Do not hold a GC value borrow across the region.
pub struct GcSafeRegion {
    entered: bool,
}

impl GcSafeRegion {
    pub fn enter() -> Self {
        if !is_attached() {
            return Self { entered: false };
        }
        let depth = SAFE_REGION_DEPTH.with(|depth| {
            let current = depth.get();
            depth.set(current + 1);
            current
        });
        if depth == 0 {
            let published = crate::current_thread_roots();
            let me = std::thread::current().id();
            let mut world = WORLD.lock();
            let complete = publish(me, published);
            if let Some(mutator) = world.mutators.get_mut(&me) {
                mutator.state = MutatorState::SafeRegion { complete };
            }
            drop(world);
            WORLD_CHANGED.notify_all();
        }
        Self { entered: true }
    }
}

impl Drop for GcSafeRegion {
    fn drop(&mut self) {
        if !self.entered {
            return;
        }
        let outermost = SAFE_REGION_DEPTH.with(|depth| {
            let current = depth.get().saturating_sub(1);
            depth.set(current);
            current == 0
        });
        if outermost {
            let me = std::thread::current().id();
            let mut world = WORLD.lock();
            if let Some(mutator) = world.mutators.get_mut(&me) {
                mutator.state = MutatorState::Leaving;
            }
            wait_out_current_stop(&mut world, me);
            if let Some(mutator) = world.mutators.get_mut(&me) {
                mutator.state = MutatorState::Running;
            }
            unpublish(me);
        }
    }
}

/// Run `f` inside a [`GcSafeRegion`].
pub fn gc_safe_region<R>(f: impl FnOnce() -> R) -> R {
    let _region = GcSafeRegion::enter();
    f()
}

/// A stopped world. Every other attached thread is parked or in a safe region
/// until this guard drops.
pub(crate) struct StoppedWorld {
    /// Roots published by the other threads, or `None` when one of them could
    /// not publish its roots.
    pub(crate) foreign_roots: Option<Vec<GcHandle>>,
}

impl Drop for StoppedWorld {
    fn drop(&mut self) {
        let mut world = WORLD.lock();
        world.stop_depth = world.stop_depth.saturating_sub(1);
        if world.stop_depth == 0 {
            world.stop_owner = None;
            runmat_gc_api::set_stop_requested(false);
        }
        drop(world);
        WORLD_CHANGED.notify_all();
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum StopKind {
    Automatic,
    Explicit,
}

fn now_millis() -> u64 {
    BACKOFF_ORIGIN.elapsed().as_millis() as u64
}

/// `None` while another attached thread runs; otherwise the other threads'
/// published roots, or `Some(None)` when one of them could not publish.
fn foreign_roots(world: &World, me: ThreadId) -> Option<Option<Vec<GcHandle>>> {
    let mut complete = true;
    for (id, mutator) in &world.mutators {
        if *id == me {
            continue;
        }
        match mutator.state {
            MutatorState::Running | MutatorState::Leaving => return None,
            MutatorState::Parked {
                complete: published,
                generation,
            } => {
                if generation != world.stop_generation {
                    return None;
                }
                complete &= published;
            }
            MutatorState::SafeRegion {
                complete: published,
            } => complete &= published,
        }
    }
    if !complete {
        return Some(None);
    }
    let published = crate::GC.published_roots.lock();
    let roots = world
        .mutators
        .keys()
        .filter(|id| **id != me)
        .filter_map(|id| published.get(id))
        .flat_map(|roots| roots.iter().copied())
        .collect();
    Some(Some(roots))
}

/// Stop every other attached thread at a safepoint. Returns `None` when
/// another thread owns a stop (the caller should poll and defer) or when a
/// thread did not reach a safepoint in time (the caller defers).
pub(crate) fn stop_the_world(kind: StopKind) -> Option<StoppedWorld> {
    let me = std::thread::current().id();
    let mut world = WORLD.lock();
    if world.stop_owner == Some(me) {
        world.stop_depth += 1;
        let foreign = foreign_roots(&world, me).unwrap_or(None);
        return Some(StoppedWorld {
            foreign_roots: foreign,
        });
    }
    if world.stop_owner.is_some() {
        return None;
    }
    world.stop_generation += 1;
    if let Some(foreign) = foreign_roots(&world, me) {
        // Nobody else is running: no request is needed.
        world.stop_owner = Some(me);
        world.stop_depth = 1;
        request_stop();
        return Some(StoppedWorld {
            foreign_roots: foreign,
        });
    }
    if kind == StopKind::Automatic && now_millis() < AUTOMATIC_BACKOFF_UNTIL.load(Ordering::Acquire)
    {
        return None;
    }
    let wait = match kind {
        StopKind::Automatic => AUTOMATIC_STOP_WAIT,
        StopKind::Explicit => EXPLICIT_STOP_WAIT,
    };
    world.stop_owner = Some(me);
    world.stop_depth = 1;
    request_stop();
    let started = runmat_time::Instant::now();
    loop {
        if let Some(foreign) = foreign_roots(&world, me) {
            return Some(StoppedWorld {
                foreign_roots: foreign,
            });
        }
        let elapsed = started.elapsed();
        if elapsed >= wait {
            world.stop_owner = None;
            world.stop_depth = 0;
            runmat_gc_api::set_stop_requested(false);
            drop(world);
            WORLD_CHANGED.notify_all();
            if kind == StopKind::Automatic {
                AUTOMATIC_BACKOFF_UNTIL.store(
                    now_millis() + AUTOMATIC_STOP_BACKOFF.as_millis() as u64,
                    Ordering::Release,
                );
            }
            return None;
        }
        WORLD_CHANGED.wait_for(&mut world, wait - elapsed);
    }
}

/// Whether another thread currently owns a stop. Only the native collection
/// deferral check asks; wasm32 has one thread.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn foreign_stop_active() -> bool {
    runmat_gc_api::stop_requested()
        && WORLD
            .lock()
            .stop_owner
            .is_some_and(|owner| owner != std::thread::current().id())
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests;
