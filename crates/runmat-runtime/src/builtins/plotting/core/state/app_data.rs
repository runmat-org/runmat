//! Application data belongs to exact object entries, outside scene snapshots.

use super::callbacks::{retain_value_in_context, GraphicsValueToken};
use super::graphics_receiver::graphics_receiver_class_in_registry;
use super::{registry, FigureHandle, GraphicsReceiverKind, GraphicsReceiverRef, PlotRegistry};
use crate::context::RuntimeContext;
use crate::{BuiltinResult, RuntimeError};
use runmat_value::{StructValue, Value};
use std::sync::Arc;

#[derive(Debug, Default)]
pub(super) struct AppData {
    // Preserve field order when returning all data for one object.
    entries: Vec<(Arc<str>, GraphicsValueToken)>,
}

#[derive(Debug)]
pub(super) struct AxesReceiverEntry {
    pub(super) receiver: GraphicsReceiverRef,
    pub(super) value: Option<GraphicsValueToken>,
    app_data: AppData,
}

impl AxesReceiverEntry {
    pub(super) fn new(receiver: GraphicsReceiverRef) -> Self {
        Self {
            receiver,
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
                .figures.get(&FigureHandle::from(figure))?
                .app_controls.get(&slot).map(|entry| &entry.app_data),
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
                .figures.get_mut(&FigureHandle::from(figure))?
                .app_controls.get_mut(&slot).map(|entry| &mut entry.app_data),
            GraphicsReceiverKind::GridLayoutOptions { .. } => None,
        }
    }
}

pub(crate) fn store(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: Arc<str>,
    value: Value,
) -> BuiltinResult<()> {
    const BUILTIN: &str = "setappdata";
    // Declare before the new token: failed publication must also revoke and
    // retire that unpublished root after the registry borrow has ended.
    let mut retirement = super::callbacks::retire_revoked_values_on_exit(runtime);
    let token = retain_value_in_context(runtime, value, BUILTIN)?;
    retirement.arm();
    let mut retired_entries = Vec::new();
    let replaced =
        {
            let mut reg = registry();
            let data = match receiver {
                Some(receiver) => reg.app_data_mut(receiver).ok_or_else(|| retired(BUILTIN))?,
                None => &mut reg.root_app_data,
            };
            retired_entries.extend(data.entries.extract_if(.., |(_, old)| !old.is_live()));
            match data.entries.iter_mut().find(|(key, old)| {
                key == &name && (receiver.is_some() || old.is_visible_to(runtime))
            }) {
                Some((_, old)) if old.is_live() && !old.is_visible_to(runtime) => {
                    return Err(foreign_value(BUILTIN));
                }
                Some((_, old)) => Some(std::mem::replace(old, token)),
                None => {
                    data.entries.push((name, token));
                    None
                }
            }
        };
    // Resolving or retiring a root can run a resource finalizer. The registry
    // guard must be gone before either operation.
    if replaced.is_none() && retired_entries.is_empty() {
        // Successful insertion displaced no token. Failed publication retains
        // the armed unwind path for its unpublished root.
        retirement.disarm();
    }
    drop(replaced);
    drop(retired_entries);
    Ok(())
}

pub(crate) fn load_named(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
    name: &str,
) -> BuiltinResult<Option<Value>> {
    const BUILTIN: &str = "getappdata";
    let token = {
        let reg = registry();
        let data = match receiver {
            Some(receiver) => reg.app_data(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &reg.root_app_data,
        };
        data.entries
            .iter()
            .find(|(key, token)| key.as_ref() == name && token.is_visible_to(runtime))
            .map(|(_, token)| token.clone())
    };
    Ok(token.and_then(|token| token.resolve_in_context(runtime)))
}

pub(crate) fn load_all(
    runtime: Option<&RuntimeContext>,
    receiver: Option<&GraphicsReceiverRef>,
) -> BuiltinResult<StructValue> {
    const BUILTIN: &str = "getappdata";
    let entries = {
        let reg = registry();
        let data = match receiver {
            Some(receiver) => reg.app_data(receiver).ok_or_else(|| retired(BUILTIN))?,
            None => &reg.root_app_data,
        };
        data.entries
            .iter()
            .filter(|(_, token)| token.is_visible_to(runtime))
            .cloned()
            .collect::<Vec<_>>()
    };
    GraphicsValueToken::resolve_named_snapshot(&entries, runtime).ok_or_else(|| {
        crate::build_runtime_error("application data snapshot no longer has its captured value owner")
            .with_builtin(BUILTIN)
            .with_identifier("RunMat:graphics:AppDataOwnerMismatch")
            .build()
    })
}
