//! Application data belongs to exact object entries, outside scene snapshots.

use super::callbacks::{
    graphics_allocation_error, retain_value_in_context, GraphicsValueToken, PreparedGraphicsValue,
};
use super::graphics_receiver::graphics_receiver_class_in_registry;
use super::{registry, FigureHandle, GraphicsReceiverKind, GraphicsReceiverRef, PlotRegistry};
use crate::context::{
    host_allocation::{CapturedHostAllocation, HostAllocationError, HostAllocationPlan},
    RuntimeContext,
};
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{ExactArrayStorage, StructValue, Utf8Text, Value};

type Entry = (Utf8Text, GraphicsValueToken);
type Entries = ExactArrayStorage<Entry>;

#[derive(Debug)]
pub(super) struct AppData {
    // Preserve field order when returning all data for one object.
    entries: Entries,
    revision: u64,
}

impl Default for AppData {
    fn default() -> Self {
        Self {
            entries: Entries::empty(),
            revision: 0,
        }
    }
}

#[derive(Debug)]
pub(super) struct AxesReceiverEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) alias: Option<u64>,
    pub(super) value: Option<GraphicsValueToken>,
    app_data: AppData,
}

impl AxesReceiverEntry {
    pub(super) fn new(receiver: GraphicsReceiverRef) -> Self {
        Self {
            receiver,
            alias: None,
            value: None,
            app_data: AppData::default(),
        }
    }

    pub(super) fn with_value(receiver: GraphicsReceiverRef, value: GraphicsValueToken) -> Self {
        Self {
            value: Some(value),
            ..Self::new(receiver)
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
            GraphicsReceiverKind::GridLayoutOptions { .. } => None,
        }
    }
}

pub(crate) fn store(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: Utf8Text,
    value: Value,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "setappdata";
    // Declare before the new token: failed publication must also revoke and
    // retire that unpublished root after the registry borrow has ended.
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(runtime);
    let token = retain_value_in_context(runtime, value, BUILTIN)?;
    retirement.arm();
    let displaced = {
        let mut reg = registry();
        let data = match receiver {
            Some(receiver) => reg.app_data_mut(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &mut reg.root_app_data,
        };
        let mut entries = data
            .entries
            .as_slice()
            .iter()
            .filter(|(_, old)| old.is_live())
            .cloned()
            .collect::<Vec<_>>();
        let selected = replacement_index(&entries, runtime, receiver.is_some(), name.as_str())?;
        match selected {
            Some(index) => entries[index] = (name, token),
            None => entries.push((name, token)),
        }
        data.revision = next_revision(data.revision)?;
        std::mem::replace(&mut data.entries, Entries::shared_unbounded(entries))
    };
    drop(displaced);
    Ok(())
}

fn replacement_index(
    entries: &[Entry],
    runtime: Option<&RuntimeContext>,
    receiver_local: bool,
    name: &str,
) -> BuiltinResult<Option<usize>> {
    let entry = entries.iter().enumerate().find(|(_, (key, token))| {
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

fn data_snapshot(
    receiver: Option<&GraphicsReceiverRef>,
    builtin: &'static str,
) -> BuiltinResult<(u64, Entries)> {
    let reg = registry();
    let data = match receiver {
        Some(receiver) => reg.app_data(receiver).ok_or_else(|| retired(builtin))?,
        None => &reg.root_app_data,
    };
    // Published entries always share their immutable physical backing.
    Ok((data.revision, data.entries.clone()))
}

pub(crate) fn store_managed(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    receiver: Option<&GraphicsReceiverRef>,
    name: Utf8Text,
    value: &Value,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "setappdata";
    let error = |cause| graphics_allocation_error(runtime, BUILTIN, cause);
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (revision, before) = data_snapshot(receiver, BUILTIN)?;
    let successor = next_revision(revision)?;
    let selected = replacement_index(
        before.as_slice(),
        Some(runtime),
        receiver.is_some(),
        name.as_str(),
    )?;
    let count = before
        .as_slice()
        .len()
        .checked_add(usize::from(selected.is_none()))
        .ok_or_else(|| error(HostAllocationError::Overflow))?;
    let prepared = PreparedGraphicsValue::new(runtime, captured, value.clone(), None, BUILTIN)?;
    let receipt = collection_receipt::<Entry>(runtime, captured, count, BUILTIN)?;
    let permit = receipt.output_permit(runtime).map_err(error)?;
    let mut entries = Entries::try_begin(count, &permit).map_err(|cause| error(cause.into()))?;
    let mut update = Some((name, prepared.token().clone()));
    for (index, entry) in before.as_slice().iter().enumerate() {
        let entry = if Some(index) == selected {
            update.take().expect("one replacement")
        } else if !entry.1.is_live() {
            continue;
        } else {
            entry.clone()
        };
        entries
            .try_push(entry)
            .map_err(|_| error(HostAllocationError::Overflow))?;
    }
    if let Some(update) = update {
        entries
            .try_push(update)
            .map_err(|_| error(HostAllocationError::Overflow))?;
    }
    let entries = entries.finish_initialized();
    captured.check(runtime).map_err(error)?;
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
        prepared.commit(runtime).map(|token| {
            data.revision = successor;
            (token, std::mem::replace(&mut data.entries, entries))
        })
    };
    retirement.arm();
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

fn collection_receipt<T>(
    runtime: &RuntimeContext,
    captured: &CapturedHostAllocation,
    count: usize,
    builtin: &'static str,
) -> BuiltinResult<crate::context::host_allocation::HostAllocationReceipt> {
    let error = |cause| graphics_allocation_error(runtime, builtin, cause);
    let raw =
        ExactArrayStorage::<T>::requested_bytes(count).map_err(|cause| error(cause.into()))?;
    let raw = u64::try_from(raw).map_err(|_| error(HostAllocationError::Overflow))?;
    let bytes = HostAllocationPlan::retained_exact_output_bytes(raw, usize::from(count != 0))
        .map_err(error)?;
    let plan = HostAllocationPlan::new(0, bytes).map_err(error)?;
    captured
        .admit(runtime, plan)
        .map_err(error)?
        .ok_or_else(|| error(HostAllocationError::StaleAuthority))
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
    Ok({
        let reg = registry();
        let data = match receiver {
            Some(receiver) => reg.app_data(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &reg.root_app_data,
        };
        data.entries
            .as_slice()
            .iter()
            .find(|(key, token)| key.as_ref() == name && token.is_visible_to(runtime))
            .map(|(_, token)| token.clone())
    })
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
    crate::execution::RootedValue::in_captured_context(value, runtime, captured).map(Some)
}

pub(crate) fn load_all(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
) -> BuiltinResult<StructValue> {
    const BUILTIN: &str = "getappdata";
    let (_, entries) = data_snapshot(receiver, BUILTIN)?;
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
    let error = |cause| graphics_allocation_error(runtime, BUILTIN, cause);
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(Some(runtime));
    let (_, entries) = data_snapshot(receiver, BUILTIN)?;
    retirement.arm();
    let capacity = entries.as_slice().len();
    let receipt = collection_receipt::<(Utf8Text, Value)>(runtime, captured, capacity, BUILTIN)?;
    let permit = receipt.output_permit(runtime).map_err(error)?;
    let mut values =
        ExactArrayStorage::try_begin(capacity, &permit).map_err(|cause| error(cause.into()))?;
    {
        let roots = runtime.state().graphics_values.borrow();
        for (key, token) in entries.as_slice() {
            if token.is_visible_to(Some(runtime)) {
                let value = token
                    .value_from_roots(&roots, runtime)
                    .ok_or_else(|| error(HostAllocationError::StaleAuthority))?;
                values
                    .try_push((key.clone(), value.clone()))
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
            .map(|(name, value)| (name.as_str(), value)),
    )?;
    captured.check(runtime).map_err(error)?;
    Ok(result)
}
