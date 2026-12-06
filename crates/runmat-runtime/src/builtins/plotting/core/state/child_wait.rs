//! Waits on plot child graphics objects (line, surface, text, patch, image
//! and the other plot children) and on uitable Data.
//!
//! The registry guard latches each committed edit in the same pass as the
//! Axes waits: a plot child gets a snapshot of its state and the committed
//! Figure when either was replaced; a uitable gets its Data token when the
//! token was replaced. The wait reads the property from those commits in
//! order, the way `get` reads it, so a value that matches only briefly still
//! ends the wait. Deleting the object, or closing its Figure, ends the wait.

use super::callbacks::GraphicsValueToken;
use super::receiver_wait::FigureWaitOutcome;
use super::PlotRegistry;
use super::{registry, GraphicsPropertySelection, GraphicsPropertySnapshot};
use crate::builtins::logical::rel::isequal::values_equal;
use crate::context::RuntimeContext;
use crate::execution::{await_cancellable_with_token, ExecutionServiceError};
use crate::{BuiltinResult, RuntimeError, Value};
use futures::task::AtomicWaker;
use runmat_execution::CancellationToken;
use runmat_value::{GraphicsReceiverKind, GraphicsReceiverRef, GraphicsSceneLease};
use std::collections::VecDeque;
use std::future::poll_fn;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::task::{Context, Poll};

const NAME: &str = "waitfor";

/// One committed value source for the waited property.
enum Commit {
    Child(GraphicsPropertySnapshot),
    TableData(GraphicsValueToken),
}

#[derive(Default)]
struct Latched {
    commits: VecDeque<Commit>,
    /// The table Data token of the last latched commit.
    table_data: Option<GraphicsValueToken>,
    /// The child state and committed Figure of the last latched commit.
    /// While a snapshot is held, any scene edit copies the Figure, so a new
    /// owner identity marks a commit.
    child: Option<(
        Arc<super::PlotChildHandleState>,
        super::shared_figure::FigureOwner,
    )>,
    retired: bool,
}

pub(super) struct Watch {
    selection: GraphicsPropertySelection,
    /// False when only deletion ends the wait (no property, or an invalid
    /// property name): commits are then not latched.
    values: bool,
    latched: Mutex<Latched>,
    /// Read by the Browser canvas-loss probe.
    #[cfg_attr(not(runmat_surface_host), allow(dead_code))]
    matched: AtomicBool,
    waker: AtomicWaker,
}

impl Watch {
    fn latched(&self) -> std::sync::MutexGuard<'_, Latched> {
        self.latched
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    #[cfg(runmat_surface_host)]
    fn settled(&self) -> bool {
        self.matched.load(Ordering::Acquire) || self.latched().retired
    }

    /// The next latched commit, or `None` once the object is deleted and
    /// every earlier commit has been read.
    fn next(&self, cx: &mut Context<'_>) -> Poll<Option<Commit>> {
        self.waker.register(cx.waker());
        let mut latched = self.latched();
        if let Some(commit) = latched.commits.pop_front() {
            return Poll::Ready(Some(commit));
        }
        if latched.retired {
            Poll::Ready(None)
        } else {
            Poll::Pending
        }
    }
}

#[derive(Default)]
pub(super) struct Waiters(Vec<Weak<Watch>>);

impl Waiters {
    pub(super) fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// Latched under the scene transaction lock; woken after it is released.
#[derive(Default)]
pub(super) struct Wakeups(Vec<Arc<Watch>>);

impl Wakeups {
    pub(super) fn latch(&mut self, registry: &mut PlotRegistry) {
        let mut waiters = std::mem::take(&mut registry.child_waiters.0);
        let shared: &PlotRegistry = registry;
        let (plot_children, figures) = (&shared.plot_children, &shared.figures);
        waiters.retain(|waiting| {
            let Some(watch) = waiting.upgrade() else {
                return false;
            };
            let receiver = watch.selection.receiver();
            let state = figures.get(&watch.selection.figure_handle());
            // The same liveness that isgraphics and the waitfor router use.
            let live =
                super::graphics_receiver::graphics_receiver_class_in_registry(shared, receiver)
                    .is_some();
            let commit = if !live {
                None
            } else {
                match receiver.kind() {
                    GraphicsReceiverKind::PlotChild { id } => plot_children
                        .entries
                        .get(&id)
                        .filter(|entry| {
                            entry
                                .receiver
                                .as_ref()
                                .is_some_and(|current| current.shares_lease(receiver))
                        })
                        .zip(state)
                        .map(|(entry, state)| {
                            let mut latched = watch.latched();
                            let figure = state.figure.snapshot();
                            let same = latched.child.as_ref().is_some_and(|(child, last)| {
                                Arc::ptr_eq(child, &entry.state)
                                    && super::shared_figure::FigureOwner::ptr_eq(last, &figure)
                            });
                            (!same).then(|| {
                                latched.child = Some((entry.state.clone(), figure.clone()));
                                Commit::Child(GraphicsPropertySnapshot {
                                    child: entry.state.clone(),
                                    figure,
                                    selection: watch.selection.clone(),
                                })
                            })
                        }),
                    GraphicsReceiverKind::UiTable { id, .. } => state
                        .and_then(|state| state.ui_table_receivers.get(&id))
                        .filter(|entry| entry.receiver.shares_lease(receiver))
                        .map(|entry| {
                            let mut latched = watch.latched();
                            let replaced = latched
                                .table_data
                                .as_ref()
                                .is_some_and(|last| !last.same_value(&entry.data));
                            replaced.then(|| {
                                latched.table_data = Some(entry.data.clone());
                                Commit::TableData(entry.data.clone())
                            })
                        }),
                    _ => None,
                }
            };
            match commit {
                Some(commit) => {
                    if let Some(commit) = commit.filter(|_| watch.values) {
                        watch.latched().commits.push_back(commit);
                        self.0.push(watch);
                    }
                    true
                }
                None => {
                    watch.latched().retired = true;
                    self.0.push(watch);
                    false
                }
            }
        });
        // Live waits stay registered for the next commit.
        waiters.append(&mut registry.child_waiters.0);
        registry.child_waiters.0 = waiters;
    }
}

impl Drop for Wakeups {
    fn drop(&mut self) {
        for watch in self.0.drain(..) {
            watch.waker.wake();
        }
    }
}

/// Observe one plot child or uitable through its parent window.
#[doc(hidden)]
pub struct ChildWaitRequest {
    runtime: crate::context::RuntimeContextLocalId,
    generation: CancellationToken,
    selection: GraphicsPropertySelection,
    property: Option<String>,
    arguments: crate::call::BuiltinArguments,
}

fn child_error(message: &'static str) -> RuntimeError {
    crate::build_runtime_error(format!("waitfor: {message}"))
        .with_builtin(NAME)
        .with_identifier("RunMat:waitfor:SelectedObjectRequired")
        .with_gpu_gather_retry(crate::GpuGatherRetry::Never)
        .build()
}

impl ChildWaitRequest {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        selection: GraphicsPropertySelection,
        arguments: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Self> {
        if !matches!(
            selection.receiver().kind(),
            GraphicsReceiverKind::PlotChild { .. } | GraphicsReceiverKind::UiTable { .. }
        ) {
            return Err(child_error("expected a plot child or uitable"));
        }
        let property = arguments
            .get(1)
            .map(|name| crate::builtins::plotting::properties::property_name_text(name, NAME))
            .transpose()?;
        let request = Self {
            runtime: runtime.local_identity(),
            generation: runtime.cancellation(),
            selection,
            property,
            arguments,
        };
        request.check(runtime)?;
        Ok(request)
    }

    pub(crate) fn parent_scene(&self) -> (&GraphicsReceiverRef, &GraphicsSceneLease) {
        (
            self.selection.figure_receiver(),
            self.selection.scene_lease(),
        )
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) fn generation(&self) -> &CancellationToken {
        &self.generation
    }

    pub(crate) fn check(&self, runtime: &RuntimeContext) -> BuiltinResult<()> {
        if self.generation.is_cancelled()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(
                ExecutionServiceError::Cancelled.into_runtime_error_in_context(Some(runtime))
            );
        }
        if runtime.execution_assignment().is_some() || self.runtime != runtime.local_identity() {
            return Err(child_error(
                "the original object wait invocation is no longer selected",
            ));
        }
        crate::context::host_allocation::require_unbounded_workspace(
            Some(runtime),
            NAME,
            "waiting for a graphics object requires an unbounded workspace",
        )
    }

    fn table(&self) -> bool {
        matches!(
            self.selection.receiver().kind(),
            GraphicsReceiverKind::UiTable { .. }
        )
    }

    /// The retirement signal of the waited language handle. `Ok(None)`: the
    /// argument has no observable handle allocation; `Err(())`: the handle
    /// is already deleted.
    fn handle_retirement(&self) -> Result<Option<runmat_gc::GcValueRetirement>, ()> {
        let Some(Value::HandleObject(handle)) = self.arguments.first() else {
            return Ok(None);
        };
        if !crate::is_handle_valid(handle) {
            return Err(());
        }
        let Ok(target) = runmat_gc::gc_read_value(&handle.target) else {
            return Ok(None);
        };
        match target.observe_retirement() {
            Ok(Some(retirement)) => Ok(Some(retirement)),
            Ok(None) => Err(()),
            Err(_) => Ok(None),
        }
    }

    /// Register under one registry guard with the admitted value source.
    /// `Ok(None)`: the object is already deleted.
    fn subscribe(&self, runtime: &RuntimeContext) -> BuiltinResult<Option<(Arc<Watch>, Commit)>> {
        self.check(runtime)?;
        // uitable: only Data changes through this owner; other names wait
        // for deletion. A plot child checks its name against get below.
        let values = self
            .property
            .as_ref()
            .is_some_and(|name| !self.table() || name.eq_ignore_ascii_case("Data"));
        let mut guard = registry();
        let Ok(state) = self.selection.validate(&guard) else {
            return Ok(None);
        };
        let receiver = self.selection.receiver();
        let initial = match receiver.kind() {
            GraphicsReceiverKind::PlotChild { id } => {
                let Some(entry) = guard.plot_children.entries.get(&id) else {
                    return Ok(None);
                };
                Commit::Child(GraphicsPropertySnapshot {
                    child: entry.state.clone(),
                    figure: state.figure.snapshot(),
                    selection: self.selection.clone(),
                })
            }
            GraphicsReceiverKind::UiTable { id, .. } => {
                let Some(entry) = state.ui_table_receivers.get(&id) else {
                    return Ok(None);
                };
                Commit::TableData(entry.data.clone())
            }
            _ => return Err(child_error("expected a plot child or uitable")),
        };
        // Native callback threads share the watch. On wasm32 latched values can
        // hold WebGPU handles that are not Send or Sync, and there is one thread.
        #[cfg_attr(target_arch = "wasm32", allow(clippy::arc_with_non_send_sync))]
        let watch = Arc::new(Watch {
            selection: self.selection.clone(),
            values,
            latched: Mutex::new(Latched {
                table_data: match &initial {
                    Commit::TableData(token) => Some(token.clone()),
                    Commit::Child(_) => None,
                },
                child: match &initial {
                    Commit::Child(snapshot) => {
                        Some((snapshot.child.clone(), snapshot.figure.clone()))
                    }
                    Commit::TableData(_) => None,
                },
                ..Latched::default()
            }),
            matched: AtomicBool::new(false),
            waker: AtomicWaker::new(),
        });
        let waiters = &mut guard.child_waiters.0;
        waiters.retain(|waiting| waiting.strong_count() != 0);
        waiters.push(Arc::downgrade(&watch));
        Ok(Some((watch, initial)))
    }

    async fn read(&self, runtime: &RuntimeContext, commit: &Commit) -> BuiltinResult<Value> {
        match commit {
            Commit::Child(snapshot) => {
                crate::builtins::plotting::properties::get_child_property_from_snapshot(
                    snapshot,
                    self.property.as_deref(),
                    NAME,
                )
                .await
            }
            Commit::TableData(token) => token
                .resolve_in_context(Some(runtime))
                .ok_or_else(|| child_error("the uitable Data belongs to another runtime")),
        }
    }

    /// waitfor.html: "If the specified property name is invalid, execution
    /// remains blocked." A plot child property is valid when `get` reads it
    /// or lists it.
    async fn initial_value(
        &self,
        runtime: &RuntimeContext,
        initial: &Commit,
    ) -> BuiltinResult<Option<Value>> {
        let error = match self.read(runtime, initial).await {
            Ok(value) => return Ok(Some(value)),
            Err(error) => error,
        };
        let (Commit::Child(snapshot), Some(name)) = (initial, self.property.as_deref()) else {
            return Err(error);
        };
        // Only a complete property listing without the name proves it invalid.
        match crate::builtins::plotting::properties::get_child_property_from_snapshot(
            snapshot, None, NAME,
        )
        .await
        {
            Ok(Value::Struct(fields))
                if !fields
                    .field_names()
                    .any(|field| field.eq_ignore_ascii_case(name.trim())) =>
            {
                Ok(None)
            }
            _ => Err(error),
        }
    }

    async fn condition(
        &self,
        runtime: &RuntimeContext,
        watch: &Watch,
        initial: Commit,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let retired = || async {
            while poll_fn(|cx| watch.next(cx)).await.is_some() {}
            Ok::<_, RuntimeError>(FigureWaitOutcome::Retired)
        };
        if !watch.values {
            return retired().await;
        }
        let Some(initial) = self.initial_value(runtime, &initial).await? else {
            return retired().await;
        };
        let expected = self.arguments.get(2);
        if expected.is_some_and(|expected| values_equal(expected, &initial, false)) {
            watch.matched.store(true, Ordering::Release);
            return Ok(FigureWaitOutcome::PropertySatisfied);
        }
        while let Some(commit) = poll_fn(|cx| watch.next(cx)).await {
            let current = self.read(runtime, &commit).await?;
            let matched = match expected {
                Some(expected) => values_equal(expected, &current, false),
                None => !values_equal(&initial, &current, true),
            };
            if matched {
                watch.matched.store(true, Ordering::Release);
                return Ok(FigureWaitOutcome::PropertySatisfied);
            }
        }
        Ok(FigureWaitOutcome::Retired)
    }

    async fn observe_prepared(
        self,
        runtime: &RuntimeContext,
        subscription: Option<(Arc<Watch>, Commit)>,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let Some((watch, initial)) = subscription else {
            return Ok(FigureWaitOutcome::Retired);
        };
        // `delete(obj)` retires the language handle; the wait ends then too.
        let retirement = match self.handle_retirement() {
            Ok(retirement) => retirement,
            Err(()) => return Ok(FigureWaitOutcome::Retired),
        };
        let observed = async {
            let condition = std::pin::pin!(self.condition(runtime, &watch, initial));
            match &retirement {
                Some(retirement) => {
                    let retired = std::pin::pin!(retirement.retired());
                    match futures::future::select(condition, retired).await {
                        futures::future::Either::Left((outcome, _)) => outcome,
                        futures::future::Either::Right(((), _)) => {
                            watch.latched().retired = true;
                            Ok(FigureWaitOutcome::Retired)
                        }
                    }
                }
                None => condition.await,
            }
        };
        let outcome = await_cancellable_with_token(&self.generation, observed)
            .await
            .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        self.check(runtime)?;
        // The original language receiver stays rooted until the wait ends.
        drop(self.arguments);
        outcome
    }

    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
    pub(crate) async fn observe(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<FigureWaitOutcome> {
        let subscription = self.subscribe(runtime)?;
        self.observe_prepared(runtime, subscription).await
    }

    #[cfg(runmat_surface_host)]
    pub(crate) fn prepare_browser(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<(
        impl std::future::Future<Output = super::receiver_wait::FigureWaitResult> + '_,
        super::receiver_wait::FigureWaitCompleted,
    )> {
        let subscription = self.subscribe(runtime)?;
        let complete: Box<dyn Fn() -> bool> = match &subscription {
            None => Box::new(|| true),
            Some((watch, _)) => {
                let watch = watch.clone();
                Box::new(move || watch.settled())
            }
        };
        Ok((self.observe_prepared(runtime, subscription), complete))
    }
}
