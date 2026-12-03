//! Observe the original app-control entry across committed scene successors.

use super::super::receiver_wait::FigureWaitOutcome;
use super::edit_field::EditFieldValue;
use super::*;
use crate::execution::await_cancellable_with_token;
use futures::future::poll_fn;
use futures::task::AtomicWaker;
use runmat_execution::cancellation::CancellationToken;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Weak};
use std::task::Poll;

const NAME: &str = "waitfor";

#[derive(Clone, Copy)]
enum Property {
    Value,
    Visible,
    Enable,
    Tag,
    HandleVisibility,
    Text,
    Limits,
    /// Classic `uicontrol` String; app components use Text.
    String,
}

impl Property {
    /// `Ok(None)`: not an observable control property name. waitfor.html:
    /// an invalid property name keeps execution blocked until the control
    /// is deleted or the wait is cancelled.
    fn parse(value: &Value) -> BuiltinResult<Option<Self>> {
        // waitfor.html property names: case and surrounding spaces are
        // ignored, as for the Figure and Axes forms.
        let name = language::text(value, 64, NAME)?;
        let name = name.trim();
        if name.eq_ignore_ascii_case("Value") {
            Ok(Some(Self::Value))
        } else if name.eq_ignore_ascii_case("Visible") {
            Ok(Some(Self::Visible))
        } else if name.eq_ignore_ascii_case("Enable") {
            Ok(Some(Self::Enable))
        } else if name.eq_ignore_ascii_case("Tag") {
            Ok(Some(Self::Tag))
        } else if name.eq_ignore_ascii_case("HandleVisibility") {
            Ok(Some(Self::HandleVisibility))
        } else if name.eq_ignore_ascii_case("Text") {
            Ok(Some(Self::Text))
        } else if name.eq_ignore_ascii_case("Limits") {
            Ok(Some(Self::Limits))
        } else if name.eq_ignore_ascii_case("String") {
            Ok(Some(Self::String))
        } else {
            Ok(None)
        }
    }

    fn parse_target(self, value: &Value) -> BuiltinResult<Target> {
        match self {
            Self::Tag => language::text(
                value,
                runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES,
                NAME,
            )
            .map(Target::Tag),
            Self::HandleVisibility => {
                language::handle_visibility(value, NAME).map(Target::HandleVisibility)
            }
            Self::Text | Self::String => language::text(
                value,
                runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES,
                NAME,
            )
            .map(Target::Text),
            Self::Limits => super::edit_field::limit_pair(value).map(Target::Limits),
            // A toggle's Value is logical, a text field's Value is text and a
            // numeric field's Value is a number or []. The control kind is
            // read under the registry lock, so keep every reading that parses.
            Self::Value => {
                let boolean = language::on_off(value, NAME).ok();
                let text = matches!(value, Value::CharArray(_) | Value::String(_))
                    .then(|| {
                        language::text(
                            value,
                            runmat_plot::plots::app_control::MAX_APP_CONTROL_TEXT_BYTES,
                            NAME,
                        )
                    })
                    .transpose()?;
                let number = match value {
                    Value::Tensor(tensor) if tensor.is_empty() => Some(None),
                    Value::CharArray(_) | Value::String(_) => None,
                    _ => language::number(value, NAME).ok().map(Some),
                };
                if boolean.is_none() && text.is_none() && number.is_none() {
                    return Err(failure(
                        NAME,
                        "Value must be logical, text, a number, or []",
                    ));
                }
                Ok(Target::Value {
                    boolean,
                    text,
                    number,
                })
            }
            Self::Visible | Self::Enable => language::on_off(value, NAME).map(Target::Boolean),
        }
    }

    fn read<'a>(self, state: Observed<'a>) -> Option<PropertyValue<'a>> {
        let frame = state.frame;
        // Classic uicontrol: Value is the numeric Min/Max endpoint of a
        // toggle (as get reports it) and String holds the label or the
        // committed edit text. A classic edit has no Value (get refuses it).
        if state.classic {
            // A classic control keeps a stored range only after Min/Max
            // change; get reports the 0/1 defaults otherwise.
            let range = state.classic_range.unwrap_or_default();
            match (self, frame.kind) {
                (Self::Value, kind) => {
                    return kind
                        .value()
                        .map(|checked| PropertyValue::Number(range.value(checked)))
                }
                // A classic edit keeps no modern editor state: its String
                // is the committed frame text, which user input and set
                // both advance in the same commit.
                (Self::String, _) => return Some(PropertyValue::Text(&frame.text)),
                (Self::Text, _) => return None,
                _ => {}
            }
        } else if matches!(self, Self::String) {
            return None;
        }
        match (self, frame.kind) {
            (Self::Value, AppControlKind::TextEditField | AppControlKind::NumericEditField) => {
                state
                    .edit_field
                    .map(|field| PropertyValue::Edit(field.value()))
            }
            (Self::Value, kind) => kind.value().map(PropertyValue::Boolean),
            (
                Self::Text,
                AppControlKind::Label
                | AppControlKind::PushButton
                | AppControlKind::StateButton { .. }
                | AppControlKind::CheckBox { .. },
            ) => Some(PropertyValue::Text(&frame.text)),
            (Self::Limits, AppControlKind::NumericEditField) => state
                .edit_field
                .and_then(|field| field.numeric_limits())
                .map(PropertyValue::Limits),
            (Self::Visible, kind) if kind != AppControlKind::Tab => {
                Some(PropertyValue::Boolean(frame.visible))
            }
            (Self::Enable, kind) if kind.is_pressable() || kind == AppControlKind::Label => {
                Some(PropertyValue::Boolean(frame.enabled))
            }
            (Self::Tag, _) => Some(PropertyValue::Tag(state.tag)),
            (Self::HandleVisibility, _) => {
                Some(PropertyValue::HandleVisibility(state.handle_visibility))
            }
            _ => None,
        }
    }
}

/// The value named by the three-argument form, parsed once at admission.
#[derive(Clone)]
enum Target {
    Boolean(bool),
    Tag(String),
    HandleVisibility(GraphicsHandleVisibility),
    Text(String),
    Limits([f64; 2]),
    Value {
        boolean: Option<bool>,
        text: Option<String>,
        number: Option<Option<f64>>,
    },
}

impl Target {
    fn matches(&self, current: &PropertyValue<'_>) -> bool {
        match (self, current) {
            (Self::Boolean(expected), PropertyValue::Boolean(value)) => expected == value,
            (Self::Tag(expected), PropertyValue::Tag(value)) => expected == value,
            (Self::HandleVisibility(expected), PropertyValue::HandleVisibility(value)) => {
                expected == value
            }
            (Self::Text(expected), PropertyValue::Text(value)) => expected == value,
            (Self::Text(expected), PropertyValue::Edit(EditFieldValue::Text(value))) => {
                expected == value
            }
            (
                Self::Value {
                    number, boolean, ..
                },
                PropertyValue::Number(value),
            ) => match number {
                Some(Some(expected)) => expected == value,
                _ => boolean.is_some_and(|expected| f64::from(u8::from(expected)) == *value),
            },
            (Self::Limits(expected), PropertyValue::Limits(value)) => expected == value,
            (Self::Value { boolean, .. }, PropertyValue::Boolean(value)) => {
                boolean.as_ref() == Some(value)
            }
            (Self::Value { text, .. }, PropertyValue::Edit(EditFieldValue::Text(value))) => {
                text.as_ref() == Some(value)
            }
            (Self::Value { number, .. }, PropertyValue::Edit(EditFieldValue::Numeric(value))) => {
                number.as_ref() == Some(value)
            }
            _ => false,
        }
    }
}

#[derive(PartialEq)]
enum PropertyValue<'a> {
    Boolean(bool),
    Tag(&'a str),
    HandleVisibility(GraphicsHandleVisibility),
    Text(&'a str),
    Limits([f64; 2]),
    Edit(EditFieldValue),
    Number(f64),
}

/// Language properties of the control before a commit replaces them. Only
/// captured while the control has waiters.
pub(super) struct LanguageSnapshot {
    tag: Option<String>,
    handle_visibility: GraphicsHandleVisibility,
    edit_field: Option<super::edit_field::EditFieldState>,
    classic_range: Option<super::classic::ControlRange>,
}

/// One committed view of the control: its scene frame and language entry.
#[derive(Clone, Copy)]
struct Observed<'a> {
    frame: &'a AppControlFrame,
    tag: &'a str,
    handle_visibility: GraphicsHandleVisibility,
    edit_field: Option<&'a super::edit_field::EditFieldState>,
    classic_range: Option<super::classic::ControlRange>,
    /// The control's class is uicontrol (class never changes).
    classic: bool,
}

impl<'a> Observed<'a> {
    fn current(
        frame: &'a AppControlFrame,
        properties: &'a ControlProperties,
        classic: bool,
    ) -> Self {
        Self {
            classic,
            frame,
            tag: properties.tag.as_deref().unwrap_or_default(),
            handle_visibility: properties.handle_visibility(),
            edit_field: properties.edit_field.as_ref(),
            classic_range: properties.classic_range,
        }
    }

    fn before(frame: &'a AppControlFrame, snapshot: &'a LanguageSnapshot, classic: bool) -> Self {
        Self {
            classic,
            frame,
            tag: snapshot.tag.as_deref().unwrap_or_default(),
            handle_visibility: snapshot.handle_visibility,
            edit_field: snapshot.edit_field.as_ref(),
            classic_range: snapshot.classic_range,
        }
    }
}

struct Watch {
    condition: Option<(Property, Option<Target>)>,
    terminal: AtomicU8,
    waker: AtomicWaker,
}

impl Watch {
    const PENDING: u8 = 0;
    const MATCHED: u8 = 1;
    const RETIRED: u8 = 2;

    fn latch(&self, terminal: u8) -> bool {
        self.terminal
            .compare_exchange(
                Self::PENDING,
                terminal,
                Ordering::Release,
                Ordering::Relaxed,
            )
            .is_ok()
    }

    fn matches(&self, before: Observed<'_>, after: Observed<'_>) -> bool {
        let Some((property, expected)) = &self.condition else {
            return false;
        };
        let (Some(old), Some(new)) = (property.read(before), property.read(after)) else {
            return false;
        };
        old != new
            && expected
                .as_ref()
                .is_none_or(|expected| expected.matches(&new))
    }
}

pub(super) struct ControlWakeups(Vec<Arc<Watch>>);

impl ControlWakeups {
    pub(super) fn wake(self) {
        for watch in self.0 {
            watch.waker.wake();
        }
    }
}

/// This list belongs to the actual control, not a Figure/slot identifier.
/// Only the active waiter owns its subscription. A later wait or write
/// discards dead entries without retaining the disposed future or its roots.
#[derive(Default)]
pub(super) struct ControlWaiters(Vec<Weak<Watch>>);

impl ControlWaiters {
    /// Capture the language properties a commit may replace, only when a
    /// waiter could observe them.
    pub(super) fn capture_language(
        &self,
        properties: &ControlProperties,
    ) -> Option<LanguageSnapshot> {
        self.has_waiters().then(|| LanguageSnapshot {
            tag: properties.tag.clone(),
            handle_visibility: properties.handle_visibility(),
            edit_field: properties.edit_field.clone(),
            classic_range: properties.classic_range,
        })
    }

    pub(super) fn latch_commit(
        &mut self,
        before: &AppControlFrame,
        language_before: &LanguageSnapshot,
        after: &AppControlFrame,
        properties_after: &ControlProperties,
        classic: bool,
    ) -> ControlWakeups {
        let before = Observed::before(before, language_before, classic);
        let after = Observed::current(after, properties_after, classic);
        let mut ready = Vec::new();
        self.0.retain(|waiter| {
            let Some(watch) = waiter.upgrade() else {
                return false;
            };
            if watch.matches(before, after) && watch.latch(Watch::MATCHED) {
                ready.push(watch);
                return false;
            }
            true
        });
        ControlWakeups(ready)
    }

    pub(super) fn has_waiters(&self) -> bool {
        !self.0.is_empty()
    }
}

impl Drop for ControlWaiters {
    fn drop(&mut self) {
        // Registry mutations retire removed entries after unlocking.
        for watch in self.0.drain(..).filter_map(|watch| watch.upgrade()) {
            if watch.latch(Watch::RETIRED) {
                watch.waker.wake();
            }
        }
    }
}

/// Root the exact original language handle while the selected host verifies
/// its parent presentation and drives this invocation. This request is not a
/// grant to enact callbacks on the app's numeric Figure or slot.
#[doc(hidden)]
pub struct AppControlWaitRequest {
    runtime: RuntimeContextLocalId,
    generation: CancellationToken,
    selection: GraphicsPropertySelection,
    condition: Option<(Property, Option<Target>)>,
    arguments: crate::call::BuiltinArguments,
}

enum Observation {
    Settled(FigureWaitOutcome),
    Pending(Arc<Watch>),
}

fn issued_control_retired(runtime: &RuntimeContext, value: &Value) -> bool {
    let Value::HandleObject(handle) = value else {
        return false;
    };
    runmat_gc::gc_with_value(&handle.target, |target| {
        let Value::Object(object) = target else {
            return false;
        };
        object.class_name() == handle.class_name.as_identity()
            && object.graphics_receiver().is_some_and(|receiver| {
                matches!(receiver.kind(), GraphicsReceiverKind::AppControl { .. })
                    && runtime.app_control_receivers().is_retired(receiver)
            })
    })
    .unwrap_or(false)
}

impl AppControlWaitRequest {
    pub(crate) fn prepare(
        runtime: &RuntimeContext,
        arguments: crate::call::BuiltinArguments,
    ) -> BuiltinResult<Option<Self>> {
        if !(1..=3).contains(&arguments.len()) {
            return Err(failure(
                NAME,
                "expected a control and optional property and value",
            ));
        }
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        if issued_control_retired(runtime, &arguments[0]) {
            work.check()?;
            return Ok(None);
        }
        let generation = runtime.cancellation();
        let selection =
            crate::builtins::plotting::properties::select_graphics_property(&arguments[0], NAME)?
                .filter(|selected| {
                    matches!(
                        selected.receiver().kind(),
                        GraphicsReceiverKind::AppControl { .. }
                    )
                })
                .ok_or_else(|| failure(NAME, "requires an exact live app control"))?;
        let condition = arguments
            .get(1)
            .map(|property| {
                let Some(property) = Property::parse(property)? else {
                    return Ok(None);
                };
                Ok::<_, RuntimeError>(Some((
                    property,
                    arguments
                        .get(2)
                        .map(|value| property.parse_target(value))
                        .transpose()?,
                )))
            })
            .transpose()?
            .flatten();
        {
            let guard = registry();
            let state = selection
                .validate(&guard)
                .map_err(|source| map_figure_error(NAME, source))?;
            owned_slot(runtime, &selection, state, NAME)?;
            work.check()?;
        }
        Ok(Some(Self {
            runtime: runtime.local_identity(),
            generation,
            selection,
            condition,
            arguments,
        }))
    }

    #[cfg(any(
        all(feature = "gui", not(target_arch = "wasm32")),
        all(feature = "plot-web", target_arch = "wasm32")
    ))]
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
        if self.runtime != runtime.local_identity()
            || !self.generation.same_generation(&runtime.cancellation())
        {
            return Err(failure(
                NAME,
                "the original app wait invocation is no longer selected",
            ));
        }
        if self.generation.is_cancelled() {
            return Err(crate::execution::ExecutionServiceError::Cancelled
                .into_runtime_error_in_context(Some(runtime)));
        }
        Ok(())
    }

    fn subscribe(
        &self,
        runtime: &RuntimeContext,
        work: &CoordinateWork<'_>,
    ) -> BuiltinResult<Observation> {
        let selection = &self.selection;
        let mut condition = self.condition.clone();
        let watch = {
            let mut guard = registry();
            let state = match selection.validate(&guard) {
                Ok(state) => state,
                Err(_)
                    if runtime
                        .app_control_receivers()
                        .is_retired(selection.receiver()) =>
                {
                    work.check()?;
                    return Ok(Observation::Settled(FigureWaitOutcome::Retired));
                }
                Err(source) => return Err(map_figure_error(NAME, source)),
            };
            let slot = owned_slot(runtime, selection, state, NAME)?;
            work.check()?;
            if let Some((property, expected)) = &condition {
                let control = HierarchyControl::at(state, runtime.local_identity(), slot, NAME)?;
                let current = property.read(Observed::current(
                    control.frame,
                    &control.entry.properties,
                    control.entry.class == runmat_types::standard::UI_CONTROL,
                ));
                match current {
                    Some(current)
                        if expected
                            .as_ref()
                            .is_some_and(|expected| expected.matches(&current)) =>
                    {
                        return Ok(Observation::Settled(FigureWaitOutcome::PropertySatisfied));
                    }
                    Some(_) => {}
                    // This control does not have the property (for example
                    // Value on a classic edit): the name is invalid for it,
                    // so only deletion or cancellation ends the wait.
                    None => condition = None,
                }
            }
            let entry = guard
                .figures
                .get_mut(&selection.figure_handle())
                .expect("selected figure under registry guard")
                .app_controls
                .get_mut(&slot)
                .expect("selected control under registry guard");
            let watch = Arc::new(Watch {
                condition,
                terminal: AtomicU8::new(Watch::PENDING),
                waker: AtomicWaker::new(),
            });
            entry
                .waiters
                .0
                .retain(|watcher| watcher.strong_count() != 0);
            entry.waiters.0.push(Arc::downgrade(&watch));
            watch
        };
        Ok(Observation::Pending(watch))
    }

    #[cfg(any(test, all(feature = "gui", not(target_arch = "wasm32"))))]
    pub(crate) async fn observe(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<FigureWaitOutcome> {
        self.check(runtime)?;
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        let observation = self.subscribe(runtime, &work)?;
        self.observe_prepared(runtime, work, observation).await
    }

    #[cfg(all(feature = "plot-web", target_arch = "wasm32"))]
    pub(crate) fn prepare_browser(
        self,
        runtime: &RuntimeContext,
    ) -> BuiltinResult<(
        impl std::future::Future<Output = BuiltinResult<FigureWaitOutcome>> + '_,
        Box<dyn Fn() -> bool>,
    )> {
        self.check(runtime)?;
        let work = CoordinateWork::admit(Some(runtime), NAME)?;
        let observation = self.subscribe(runtime, &work)?;
        let complete: Box<dyn Fn() -> bool> = match &observation {
            Observation::Settled(_) => Box::new(|| true),
            Observation::Pending(watch) => {
                let watch = watch.clone();
                Box::new(move || watch.terminal.load(Ordering::Acquire) != Watch::PENDING)
            }
        };
        Ok((self.observe_prepared(runtime, work, observation), complete))
    }

    async fn observe_prepared(
        self,
        runtime: &RuntimeContext,
        work: CoordinateWork<'_>,
        observation: Observation,
    ) -> BuiltinResult<FigureWaitOutcome> {
        self.check(runtime)?;
        let watch = match observation {
            Observation::Settled(outcome) => return Ok(outcome),
            Observation::Pending(watch) => watch,
        };
        let Self {
            arguments,
            selection,
            generation,
            ..
        } = self;
        // Leave the registry and admission scene behind. Only the control entry
        // can publish a result; normal scene successors do not cancel this wait.
        drop(selection);
        let outcome = await_cancellable_with_token(
            &generation,
            poll_fn(|cx| {
                watch.waker.register(cx.waker());
                match watch.terminal.load(Ordering::Acquire) {
                    Watch::MATCHED => Poll::Ready(FigureWaitOutcome::PropertySatisfied),
                    Watch::RETIRED => Poll::Ready(FigureWaitOutcome::Retired),
                    _ => Poll::Pending,
                }
            }),
        )
        .await
        .map_err(|error| error.into_runtime_error_in_context(Some(runtime)))?;
        work.check()?;
        drop(arguments);
        Ok(outcome)
    }
}
