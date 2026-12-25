//! Application data belongs to exact object entries, outside scene snapshots.

use super::callbacks::{
    graphics_allocation_error, retain_value_in_context, GraphicsValueToken, PreparedGraphicsValue,
};
use super::graphics_receiver::graphics_receiver_class_in_registry;
use super::{registry, FigureHandle, GraphicsReceiverKind, GraphicsReceiverRef, PlotRegistry};
use crate::context::{
    host_allocation::{CapturedHostAllocation, HostAllocationError, HostAllocationPlan},
    GraphicsAppDataState, RuntimeContext, RuntimeContextLocalId,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_execution::resource::ExactShared;
use runmat_value::{
    ExactArrayStorage, ExactHostAllocationClaim, ExactHostAllocationPermit, StructValue, Utf8Text,
    Value,
};

type Entry = (Utf8Text, GraphicsValueToken);
type Link = Option<ExactShared<Field>>;

#[derive(Debug)]
struct Field {
    entry: Entry,
    next: Link,
    _claim: Option<ExactHostAllocationClaim>,
}

#[derive(Debug, Default)]
pub(super) struct AppData {
    // Uniquely linked fields retain insertion order. Each field pays for
    // its own node, so another session can retire without rewriting or
    // releasing the surviving session's table.
    head: Link,
    revision: u64,
}

impl AppData {
    fn entries(&self) -> impl Iterator<Item = &Entry> {
        std::iter::successors(self.head.as_ref().map(ExactShared::get), |field| {
            field.next.as_ref().map(ExactShared::get)
        })
        .map(|field| &field.entry)
    }

    fn publish(
        &mut self,
        revision: u64,
        replace: Option<usize>,
        mut field: ExactShared<Field>,
    ) -> Link {
        let mut link = &mut self.head;
        let mut index = 0;
        while link.is_some() && Some(index) != replace {
            link = &mut link.as_mut().expect("existing field").get_mut_unique().next;
            index += 1;
        }
        let mut displaced = link.take();
        field.get_mut_unique().next = displaced
            .as_mut()
            .and_then(|old| old.get_mut_unique().next.take());
        *link = Some(field);
        self.revision = revision;
        displaced
    }

    fn extract(
        &mut self,
        mut matches: impl FnMut(&GraphicsValueToken) -> bool,
        extracted: &mut AppData,
    ) {
        let mut changed = false;
        let mut link = &mut self.head;
        while let Some(field) = link.as_ref() {
            if matches(&field.get().entry.1) {
                let mut retired = link.take().expect("owned field");
                let retired_field = retired.get_mut_unique();
                *link = retired_field.next.take();
                retired_field.next = extracted.head.take();
                extracted.head = Some(retired);
                changed = true;
            } else {
                link = &mut link.as_mut().expect("existing field").get_mut_unique().next;
            }
        }
        if changed {
            self.revision = self.revision.saturating_add(1);
        }
    }
}

impl Drop for AppData {
    fn drop(&mut self) {
        while let Some(mut field) = self.head.take() {
            // A large application-data inventory must not recursively drop
            // one stack frame per key.
            self.head = field.get_mut_unique().next.take();
        }
    }
}

pub(super) struct AxesReceiverEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) alias: Option<u64>,
    pub(super) value: Option<GraphicsValueToken>,
    pub(super) layout: Option<super::app_control::LayoutEntry>,
    #[cfg(any(
        test,
        all(feature = "gui", not(target_arch = "wasm32")),
        runmat_surface_host
    ))]
    pub(super) context: super::app_menu::AxesContextState,
    /// Tag, UserData and the ButtonDownFcn/CreateFcn/DeleteFcn values.
    pub(super) language: super::axes_language::AxesLanguage,
    app_data: AppData,
    owner: Option<runmat_value::GraphicsReceiverOwner>,
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    retirement: Option<runmat_execution::CancellationSource>,
    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    pub(super) property_waiters: super::axes_wait_property::Waiters,
}

impl AxesReceiverEntry {
    pub(super) fn new(
        receiver: GraphicsReceiverRef,
        owner: runmat_value::GraphicsReceiverOwner,
    ) -> Self {
        Self {
            receiver,
            alias: None,
            value: None,
            layout: None,
            #[cfg(any(
                test,
                all(feature = "gui", not(target_arch = "wasm32")),
                runmat_surface_host
            ))]
            context: super::app_menu::AxesContextState::default(),
            language: Default::default(),
            app_data: AppData::default(),
            owner: Some(owner),
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            retirement: None,
            #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
            property_waiters: super::axes_wait_property::Waiters::default(),
        }
    }

    pub(super) fn with_value(
        receiver: GraphicsReceiverRef,
        owner: runmat_value::GraphicsReceiverOwner,
        value: GraphicsValueToken,
    ) -> Self {
        let mut entry = Self::new(receiver, owner);
        entry.value = Some(value);
        entry
    }

    #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
    pub(super) fn retirement_token(&mut self) -> runmat_execution::CancellationToken {
        self.retirement
            .get_or_insert_with(runmat_execution::CancellationSource::new)
            .token()
    }
}

impl Drop for AxesReceiverEntry {
    fn drop(&mut self) {
        // Registry removal defers entry drop until after unlocking.
        drop(self.owner.take());
        #[cfg(any(all(feature = "gui", not(target_arch = "wasm32")), runmat_surface_host))]
        if let Some(retirement) = self.retirement.take() {
            retirement.cancel(runmat_execution::CancellationReason::Shutdown);
        }
    }
}

fn retired(builtin: &'static str) -> RuntimeError {
    crate::build_runtime_error("graphics object is retired")
        .with_builtin(builtin)
        .with_identifier("RunMat:graphics:ReceiverRetired")
        .build()
}

fn foreign_value(builtin: &'static str) -> RuntimeError {
    crate::build_runtime_error("application data belongs to another graphics session")
        .with_builtin(builtin)
        .with_identifier("RunMat:graphics:AppDataOwnerMismatch")
        .build()
}

pub(crate) fn check_session(
    runtime: Option<&RuntimeContext>,
    builtin: &'static str,
) -> BuiltinResult<()> {
    if runtime.is_some_and(|runtime| {
        runtime.state().graphics_app_data.get() == GraphicsAppDataState::Retired
    }) {
        return Err(
            crate::build_runtime_error("the session's application data owner has retired")
                .with_builtin(builtin)
                .with_identifier("RunMat:graphics:AppDataOwnerRetired")
                .build(),
        );
    }
    Ok(())
}

impl PlotRegistry {
    fn app_data(&self, receiver: &GraphicsReceiverRef) -> Option<&AppData> {
        graphics_receiver_class_in_registry(self, receiver)?;
        match receiver.kind() {
            GraphicsReceiverKind::Figure { figure } => self
                .figures
                .get(&FigureHandle::from(figure))
                .map(|state| &state.figure_app_data),
            GraphicsReceiverKind::Axes { figure, index } => self
                .figures
                .get(&FigureHandle::from(figure))?
                .axes_receivers
                .get(&index)
                .map(|entry| &entry.app_data),
            GraphicsReceiverKind::UiTable { figure, id } => self
                .figures
                .get(&FigureHandle::from(figure))?
                .ui_table_receivers
                .get(&id)
                .map(|entry| &entry.app_data),
            GraphicsReceiverKind::PlotChild { id } => self
                .plot_children
                .entries
                .get(&id)
                .map(|entry| &entry.app_data),
            GraphicsReceiverKind::AppControl { figure, slot } => self
                .figures
                .get(&FigureHandle::from(figure))?
                .app_controls
                .get(&slot)
                .map(|entry| &entry.app_data),
            GraphicsReceiverKind::Menu => self
                .figures
                .values()
                .find_map(|state| state.app_menus.entry(receiver))
                .map(|entry| &entry.app_data),
            GraphicsReceiverKind::GridLayoutOptions { .. } => None,
        }
    }

    fn app_data_mut(&mut self, receiver: &GraphicsReceiverRef) -> Option<&mut AppData> {
        graphics_receiver_class_in_registry(self, receiver)?;
        match receiver.kind() {
            GraphicsReceiverKind::Figure { figure } => self
                .figures
                .get_mut(&FigureHandle::from(figure))
                .map(|state| &mut state.figure_app_data),
            GraphicsReceiverKind::Axes { figure, index } => self
                .figures
                .get_mut(&FigureHandle::from(figure))?
                .axes_receivers
                .get_mut(&index)
                .map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::UiTable { figure, id } => self
                .figures
                .get_mut(&FigureHandle::from(figure))?
                .ui_table_receivers
                .get_mut(&id)
                .map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::PlotChild { id } => self
                .plot_children
                .entries
                .get_mut(&id)
                .map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::AppControl { figure, slot } => self
                .figures
                .get_mut(&FigureHandle::from(figure))?
                .app_controls
                .get_mut(&slot)
                .map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::Menu => self
                .figures
                .values_mut()
                .find_map(|state| state.app_menus.entry_mut(receiver))
                .map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::GridLayoutOptions { .. } => None,
        }
    }
}

/// Detach only this session's fields from the existing graphics objects.
/// Admission and provider calls are forbidden here: this path is also used
/// while disposing a cancelled session. Destructors run after unlocking.
pub(crate) fn retire_session(owner: RuntimeContextLocalId) {
    let mut retired = AppData::default();
    let mut reg = registry();
    let owned = |token: &GraphicsValueToken| token.is_owned_by(owner);
    reg.root_app_data.extract(owned, &mut retired);
    for figure in reg.figures.values_mut() {
        figure.figure_app_data.extract(owned, &mut retired);
        for axes in figure.axes_receivers.values_mut() {
            axes.app_data.extract(owned, &mut retired);
        }
        for table in figure.ui_table_receivers.values_mut() {
            table.app_data.extract(owned, &mut retired);
        }
        for control in figure.app_controls.values_mut() {
            control.app_data.extract(owned, &mut retired);
        }
        for menu in figure.app_menus.app_data_mut() {
            menu.extract(owned, &mut retired);
        }
    }
    for child in reg.plot_children.entries.values_mut() {
        child.app_data.extract(owned, &mut retired);
    }
    drop(reg);
    drop(retired);
}

pub(crate) fn store(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: Utf8Text,
    value: Value,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "setappdata";
    check_session(runtime, BUILTIN)?;
    // Declare before the new token: failed publication must also revoke and
    // retire that unpublished root after the registry borrow has ended.
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(runtime);
    let token = retain_value_in_context(runtime, value, BUILTIN)?;
    retirement.arm();
    let field = ExactShared::new(Field {
        entry: (name, token),
        next: None,
        _claim: None,
    });
    let mut revoked = AppData::default();
    let displaced = {
        let mut reg = registry();
        check_session(runtime, BUILTIN)?;
        let data = match receiver {
            Some(receiver) => reg.app_data_mut(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &mut reg.root_app_data,
        };
        let selected = replacement_index(
            data,
            runtime,
            receiver.is_some(),
            field.get().entry.0.as_str(),
        )?;
        let revision = next_revision(data.revision)?;
        let displaced = data.publish(revision, selected, field);
        if let Some(runtime) = runtime {
            runtime
                .state()
                .graphics_app_data
                .set(GraphicsAppDataState::Populated);
        }
        data.extract(|token| !token.is_live(), &mut revoked);
        displaced
    };
    drop(displaced);
    drop(revoked);
    Ok(())
}

fn replacement_index(
    data: &AppData,
    runtime: Option<&RuntimeContext>,
    receiver_local: bool,
    name: &str,
) -> BuiltinResult<Option<usize>> {
    let entry = data.entries().enumerate().find(|(_, (key, token))| {
        key.as_str() == name && (receiver_local || token.is_visible_to(runtime))
    });
    if matches!(entry, Some((_, (_, token))) if token.is_live() && !token.is_visible_to(runtime)) {
        return Err(foreign_value("setappdata"));
    }
    Ok(entry.map(|(index, _)| index))
}

fn next_revision(revision: u64) -> BuiltinResult<u64> {
    revision.checked_add(1).ok_or_else(|| {
        crate::build_runtime_error("graphics application-data identity space exhausted")
            .with_identifier("RunMat:graphics:AppDataOwnerMismatch")
            .build()
    })
}

pub(crate) fn store_managed(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    receiver: Option<&GraphicsReceiverRef>,
    name: Utf8Text,
    value: &Value,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "setappdata";
    check_session(Some(runtime), BUILTIN)?;
    let error = |cause| graphics_allocation_error(runtime, BUILTIN, cause);
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (revision, selected) = {
        let reg = registry();
        let data = app_data_of(&reg, receiver, BUILTIN)?;
        (
            data.revision,
            replacement_index(data, Some(runtime), receiver.is_some(), name.as_str())?,
        )
    };
    let successor = next_revision(revision)?;
    let prepared = PreparedGraphicsValue::new(runtime, captured, value.clone(), None, BUILTIN)?;
    let raw = ExactShared::<Field>::requested_bytes();
    let bytes = u64::try_from(raw).map_err(|_| error(HostAllocationError::Overflow))?;
    let receipt = exact_receipt(runtime, captured, bytes, true, BUILTIN)?;
    let permit = receipt.output_permit(runtime).map_err(error)?;
    let claim = permit
        .reserve_exact_claim(raw)
        .map_err(|cause| error(cause.into()))?;
    let field = ExactShared::try_new(Field {
        entry: (name, prepared.token().clone()),
        next: None,
        _claim: Some(claim),
    })
    .map_err(|_| {
        error(HostAllocationError::Numeric(
            runmat_value::ExactHostNumericAllocationError::AllocationFailed,
        ))
    })?;
    captured.check(runtime).map_err(error)?;
    let mut revoked = AppData::default();
    let committed = {
        let mut reg = registry();
        let data = match receiver {
            Some(receiver) => reg.app_data_mut(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &mut reg.root_app_data,
        };
        if data.revision != revision {
            return Err(error(HostAllocationError::StaleAuthority));
        }
        captured.check_local_commit(runtime).map_err(error)?;
        check_session(Some(runtime), BUILTIN)?;
        // Do not move the prepared field into a Result combinator. On a
        // failed root commit its destructor must remain outside the lock.
        match prepared.commit(runtime) {
            Ok(token) => {
                let displaced = data.publish(successor, selected, field);
                runtime
                    .state()
                    .graphics_app_data
                    .set(GraphicsAppDataState::Populated);
                data.extract(|token| !token.is_live(), &mut revoked);
                Ok((token, displaced))
            }
            Err(root) => Err(root),
        }
    };
    retirement.arm();
    drop(revoked);
    // Never run a resource finalizer under either owning borrow.
    match committed {
        Ok((token, displaced)) => {
            drop(displaced);
            drop(token);
            Ok(())
        }
        Err(root) => {
            drop(root);
            Err(error(HostAllocationError::StaleAuthority))
        }
    }
}

fn exact_receipt(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    raw: u64,
    allocate: bool,
    builtin: &'static str,
) -> BuiltinResult<crate::context::host_allocation::HostAllocationReceipt> {
    let error = |cause| graphics_allocation_error(runtime, builtin, cause);
    let bytes = HostAllocationPlan::retained_exact_output_bytes(raw, usize::from(allocate))
        .map_err(error)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(error)?;
    captured
        .admit(runtime, plan)
        .map_err(error)?
        .ok_or_else(|| error(HostAllocationError::StaleAuthority))
}

fn app_data_of<'a>(
    registry: &'a PlotRegistry,
    receiver: Option<&GraphicsReceiverRef>,
    builtin: &'static str,
) -> BuiltinResult<&'a AppData> {
    match receiver {
        Some(receiver) => registry.app_data(receiver).ok_or_else(|| retired(builtin)),
        None => Ok(&registry.root_app_data),
    }
}

pub(crate) fn contains(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<bool> {
    check_session(runtime, "isappdata")?;
    let reg = registry();
    let data = app_data_of(&reg, receiver, "isappdata")?;
    let found = data
        .entries()
        .any(|(key, token)| key.as_str() == name && token.is_visible_to(runtime));
    Ok(found)
}

pub(crate) fn remove(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "rmappdata";
    check_session(runtime, BUILTIN)?;
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(runtime);
    let displaced = {
        let mut reg = registry();
        check_session(runtime, BUILTIN)?;
        let data = match receiver {
            Some(receiver) => reg.app_data_mut(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &mut reg.root_app_data,
        };
        let revision = next_revision(data.revision)?;
        let mut link = &mut data.head;
        loop {
            let Some(field) = link.as_ref() else {
                return Err(
                    crate::build_runtime_error("no application data with this name")
                        .with_identifier("RunMat:graphics:AppDataNotFound")
                        .with_builtin(BUILTIN)
                        .build(),
                );
            };
            let (key, token) = &field.get().entry;
            if key.as_str() == name && token.is_visible_to(runtime) {
                let mut removed = link.take().expect("matched field");
                *link = removed.get_mut_unique().next.take();
                data.revision = revision;
                break removed;
            }
            link = &mut link.as_mut().expect("existing field").get_mut_unique().next;
        }
    };
    // Revocation can reenter graphics code. Release the registry borrow first.
    retirement.arm();
    drop(displaced);
    Ok(())
}

pub(crate) fn load_named(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<Option<Value>> {
    let token = named_token(runtime, receiver, name)?;
    Ok(token.and_then(|token| token.resolve_in_context(runtime)))
}

fn named_token(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<Option<GraphicsValueToken>> {
    const BUILTIN: &str = "getappdata";
    check_session(runtime, BUILTIN)?;
    let reg = registry();
    let token = app_data_of(&reg, receiver, BUILTIN)?
        .entries()
        .find(|(key, token)| key.as_ref() == name && token.is_visible_to(runtime))
        .map(|(_, token)| token.clone());
    Ok(token)
}

pub(crate) fn load_named_managed(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<Option<crate::execution::RootedValue>> {
    const BUILTIN: &str = "getappdata";
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let Some(token) = named_token(Some(runtime), receiver, name)? else {
        return Ok(None);
    };
    retirement.arm();
    let value = {
        let roots = runtime.state().graphics_values.borrow();
        token
            .value_from_roots(&roots, runtime)
            .cloned()
            .ok_or_else(|| foreign_value(BUILTIN))?
    };
    let rooted = crate::execution::RootedValue::in_captured_context(value, runtime, captured)?;
    check_session(Some(runtime), BUILTIN)?;
    Ok(Some(rooted))
}

pub(crate) fn load_all(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
) -> BuiltinResult<StructValue> {
    const BUILTIN: &str = "getappdata";
    check_session(runtime, BUILTIN)?;
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(runtime);
    let entries: Vec<_> = {
        let reg = registry();
        let entries = app_data_of(&reg, receiver, BUILTIN)?
            .entries()
            .cloned()
            .collect();
        entries
    };
    retirement.arm();
    GraphicsValueToken::resolve_named_snapshot(entries.as_slice(), runtime).ok_or_else(|| {
        crate::build_runtime_error(
            "application data snapshot no longer has its captured value owner",
        )
        .with_builtin(BUILTIN)
        .with_identifier("RunMat:graphics:AppDataOwnerMismatch")
        .build()
    })
}

pub(crate) fn load_all_managed(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    receiver: Option<&GraphicsReceiverRef>,
) -> BuiltinResult<crate::execution::RootedValue> {
    const BUILTIN: &str = "getappdata";
    check_session(Some(runtime), BUILTIN)?;
    let error = |cause| graphics_allocation_error(runtime, BUILTIN, cause);
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (revision, capacity) = {
        let reg = registry();
        let data = app_data_of(&reg, receiver, BUILTIN)?;
        let capacity = data
            .entries()
            .filter(|(_, token)| token.is_visible_to(Some(runtime)))
            .count();
        (data.revision, capacity)
    };
    retirement.arm();
    type SnapshotField = (Utf8Text, Value, GraphicsValueToken);
    let raw = ExactArrayStorage::<SnapshotField>::requested_bytes(capacity)
        .map_err(|cause| error(cause.into()))?;
    let raw = u64::try_from(raw).map_err(|_| error(HostAllocationError::Overflow))?;
    let receipt = exact_receipt(runtime, captured, raw, capacity != 0, BUILTIN)?;
    let permit = receipt.output_permit(runtime).map_err(error)?;
    let mut values =
        ExactArrayStorage::try_begin(capacity, &permit).map_err(|cause| error(cause.into()))?;
    {
        captured.check(runtime).map_err(error)?;
        let reg = registry();
        let data = app_data_of(&reg, receiver, BUILTIN)?;
        if revision == u64::MAX || data.revision != revision {
            return Err(error(HostAllocationError::StaleAuthority));
        }
        captured.check_local_commit(runtime).map_err(error)?;
        check_session(Some(runtime), BUILTIN)?;
        let roots = runtime.state().graphics_values.borrow();
        for (key, token) in data.entries() {
            if token.is_visible_to(Some(runtime)) {
                let value = token
                    .value_from_roots(&roots, runtime)
                    .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
                values
                    .try_push((key.clone(), value.clone(), token.clone()))
                    .map_err(|_| error(HostAllocationError::Overflow))?;
            }
        }
    }
    let values = values.finish_initialized();
    let result = crate::execution::structure::construct_struct_from_fields_in_captured_context(
        runtime,
        captured,
        values
            .as_slice()
            .iter()
            .map(|(name, value, _)| (name.as_str(), value)),
    )?;
    captured.check(runtime).map_err(error)?;
    check_session(Some(runtime), BUILTIN)?;
    Ok(result)
}
