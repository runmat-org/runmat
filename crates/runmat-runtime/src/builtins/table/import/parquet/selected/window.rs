//! Map an exact physical cursor into Arrow's selected-group row coordinates.
use super::{decode, invalid_argument, BuiltinResult, ParquetMetaData};
use ::parquet::arrow::arrow_reader::RowSelection;

pub(in crate::builtins::table) enum ReadSelection {
    All,
    Group(usize),
    Rows {
        group: usize,
        row: usize,
        count: usize,
    },
}

#[derive(Clone, Copy)]
pub(in crate::builtins::table) struct PhysicalWindow {
    pub rows: usize,
    pub next_group: usize,
    pub next_row: usize,
    pub at_file_end: bool,
}

pub(super) struct Prepared {
    pub(super) groups: Vec<usize>,
    pub(super) selection: Option<RowSelection>,
    pub(super) window: PhysicalWindow,
}

pub(super) fn plan(
    metadata: &ParquetMetaData,
    first_group: usize,
    first_row: usize,
    count: usize,
    check: &impl Fn() -> BuiltinResult<()>,
) -> BuiltinResult<Prepared> {
    let invalid = || invalid_argument("Parquet physical window does not match the selected footer");
    let inventory = metadata.row_groups();
    if count == 0
        || first_group > inventory.len()
        || (first_group == inventory.len() && first_row != 0)
    {
        return Err(invalid());
    }
    let mut groups = Vec::new();
    let mut first_skip = 0usize;
    let mut remaining = count;
    let mut selected_rows = 0usize;
    let mut next_group = first_group;
    let mut next_row = first_row;
    for (group, metadata) in inventory.iter().enumerate().skip(first_group) {
        check()?;
        let rows = usize::try_from(metadata.num_rows()).map_err(decode)?;
        let offset = if group == first_group { first_row } else { 0 };
        let available = rows.checked_sub(offset).ok_or_else(invalid)?;
        let take = remaining.min(available);
        if take != 0 {
            if groups.is_empty() {
                first_skip = offset;
            }
            groups.push(group);
            selected_rows = selected_rows.checked_add(rows).ok_or_else(invalid)?;
            remaining -= take;
        }
        if take == available {
            next_group = group + 1;
            next_row = 0;
        } else {
            next_group = group;
            next_row = offset + take;
        }
        if remaining == 0 {
            break;
        }
    }
    let rows = count - remaining;
    let selection = if rows == 0 {
        None
    } else {
        let end = first_skip.checked_add(rows).ok_or_else(invalid)?;
        if end > selected_rows {
            return Err(invalid());
        }
        Some(RowSelection::from_consecutive_ranges(
            std::iter::once(first_skip..end),
            selected_rows,
        ))
    };
    Ok(Prepared {
        groups,
        selection,
        window: PhysicalWindow {
            rows,
            next_group,
            next_row,
            at_file_end: next_group >= inventory.len(),
        },
    })
}
