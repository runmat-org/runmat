use super::*;
use runmat_plot::plots::menu_bar::MenuBarItem;

pub(super) fn project_rows<'a>(
    root: &'a GraphicsReceiverRef,
    entries: impl IntoIterator<Item = &'a Entry>,
    name: &'static str,
) -> BuiltinResult<Vec<MenuBarItem>> {
    project_rows_with_edit(root, entries, None, name)
}

pub(super) struct ProjectedEdit<'a> {
    pub(super) receiver: &'a GraphicsReceiverRef,
    pub(super) parent: &'a GraphicsReceiverRef,
    pub(super) fields: &'a Fields,
    pub(super) has_callback: Option<bool>,
}

pub(super) fn project_rows_with_edit<'a>(
    root: &'a GraphicsReceiverRef,
    entries: impl IntoIterator<Item = &'a Entry>,
    edit: Option<ProjectedEdit<'a>>,
    name: &'static str,
) -> BuiltinResult<Vec<MenuBarItem>> {
    project_rows_with_slots(
        root,
        entries.into_iter().map(|entry| (entry, entry.slot)),
        edit,
        name,
    )
}

pub(super) fn project_rows_with_slots<'a>(
    root: &'a GraphicsReceiverRef,
    entries: impl IntoIterator<Item = (&'a Entry, u32)>,
    edit: Option<ProjectedEdit<'a>>,
    name: &'static str,
) -> BuiltinResult<Vec<MenuBarItem>> {
    use runmat_plot::plots::menu_bar::MAX_MENU_ITEMS;
    let entries: Vec<_> = entries.into_iter().collect();
    let mut parents = vec![(root, None)];
    let mut rows = Vec::new();
    let mut index = 0;
    while let Some(&(parent, parent_slot)) = parents.get(index) {
        index += 1;
        for (entry, slot) in entries.iter().copied() {
            let (item_parent, fields, callback) = match edit.as_ref() {
                Some(edit) if edit.receiver.shares_lease(&entry.receiver) => {
                    (edit.parent, edit.fields, edit.has_callback)
                }
                _ => (&entry.parent, &entry.fields, None),
            };
            if entry.role != Role::Item
                || !entry.value.is_live()
                || !item_parent.shares_lease(parent)
            {
                continue;
            }
            if rows.len() == MAX_MENU_ITEMS as usize {
                return Err(error(name, "selected menu hierarchy exceeds its bound"));
            }
            parents.push((&entry.receiver, Some(slot)));
            rows.push(MenuBarItem {
                slot,
                parent_slot,
                text: fields.text.clone(),
                tooltip: fields.tooltip.clone(),
                foreground: fields
                    .foreground
                    .map(|rgb| rgb.map(|channel| (channel * 255.0).round() as u8)),
                accelerator: fields.accelerator,
                has_callback: callback.unwrap_or_else(|| entry.callback.is_some()),
                visible: fields.visible,
                enabled: fields.enabled,
                checked: fields.checked,
                separator: fields.separator,
            });
        }
    }
    Ok(rows)
}
