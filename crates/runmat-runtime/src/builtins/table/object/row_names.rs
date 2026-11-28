//! Select and extend a row-name axis. RowNames are stored as an Nx1 cell
//! array of character vectors (table.html "RowNames").
use super::*;
use crate::context::{
    host_allocation::{host_allocation_runtime_error, CapturedHostAllocation, HostAllocationError},
    RuntimeContext,
};
use crate::execution::RootedValue;

fn labels(value: &Value) -> BuiltinResult<TextList<'_>> {
    let list = TextList::read(value)
        .ok_or_else(|| invalid_variable("table: row names must be a text vector"))?;
    let [rows, cols] = list.shape();
    let extra_dims = match value {
        Value::Cell(cell) => cell.shape.as_slice().iter().skip(2).any(|&n| n != 1),
        Value::StringArray(array) => array.shape().iter().skip(2).any(|&n| n != 1),
        _ => false,
    };
    if (rows > 1 && cols > 1) || extra_dims {
        return Err(invalid_variable("table: row names must be a text vector"));
    }
    Ok(list)
}

/// Select a row axis by ordinal, independently of legacy row/column storage.
pub(super) fn select_owned(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    height: usize,
    rows: &[usize],
) -> BuiltinResult<RootedValue> {
    use crate::indexing::plan::admission;
    let owner = admission::Owner::new(runtime)?;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    let list = labels(source.value())?;
    if list.len() != height {
        return Err(invalid_variable(
            "table: row names must match the source height",
        ));
    }
    let names = text_list_cell(runtime, [rows.len(), 1], |index| {
        let row = rows[index];
        if row >= height {
            return Err(invalid_index(
                "table: row-name selection exceeds source height",
            ));
        }
        let text = list.text(row)?;
        if text.is_empty() {
            return Err(invalid_variable("table: row names must not be empty"));
        }
        Ok(std::borrow::Cow::Owned(text))
    })?;
    owner.check()?;
    Ok(names)
}

/// R2026a's table append example uses Row4/Row5/Row6 at those output rows.
/// Only trailing extension with no generated-name collision is qualified here.
/// The returned axis is the sole replacement passed to the table transaction.
/// Extend a table row-name axis to `target` rows, keeping the source names
/// in order after `leading` new rows. A new row gets the default name
/// `RowN`, where N is its position in the result. A default name that equals
/// an existing name gets the first free `_1`, `_2`, ... suffix, as
/// `matlab.lang.makeUniqueStrings` does.
pub(crate) async fn extend_default_row_names(
    runtime: Option<&RuntimeContext>,
    source: &Value,
    rows: usize,
    target: usize,
    leading: usize,
    owner: Option<&CapturedHostAllocation>,
) -> BuiltinResult<RootedValue> {
    let allocation = |cause| {
        let mut error = host_allocation_runtime_error(
            runtime,
            "RunMat:paddata:AllocationFailed",
            "row-name extension admission failed",
            cause,
        );
        error.gpu_gather_retry = crate::GpuGatherRetry::Never;
        error
    };
    let authority = || match (runtime, owner) {
        (Some(runtime), Some(owner)) => owner.check(runtime).map_err(allocation),
        (None, None) => Ok(()),
        _ => Err(allocation(HostAllocationError::StaleAuthority)),
    };
    authority()?;
    let source = RootedValue::in_optional_context(source.clone(), runtime)?;
    let list = labels(source.value())?;
    if list.len() != rows || rows == 0 || target <= rows {
        return Err(invalid_variable("paddata: named-row extension requires a complete nonempty source axis and a larger target"));
    }
    if leading > target - rows {
        return Err(invalid_variable(
            "paddata: leading row count exceeds the added rows",
        ));
    }
    // Source names that look like default names; only these can collide.
    let mut taken = HashSet::new();
    let mut sources = Vec::with_capacity(rows);
    for index in 0..rows {
        let text = list.text(index)?;
        if text.is_empty() {
            return Err(invalid_variable("paddata: row names must not be empty"));
        }
        if text.starts_with("Row") {
            taken.insert(text.clone());
        }
        sources.push(text);
    }
    let mut budget = runtime.map(RuntimeContext::cpu_cooperation);
    let mut names = Vec::with_capacity(target);
    for index in 0..target {
        authority()?;
        let text = if (leading..leading + rows).contains(&index) {
            sources[index - leading].clone()
        } else {
            let base = format!("Row{}", index + 1);
            let mut unique = base.clone();
            let mut suffix = 0usize;
            while taken.contains(&unique) {
                suffix += 1;
                unique = format!("{base}_{suffix}");
            }
            taken.insert(unique.clone());
            unique
        };
        let work = u64::try_from(text.len())
            .unwrap_or(u64::MAX)
            .saturating_add(1);
        names.push(text);
        if let Some(budget) = &mut budget {
            budget
                .checkpoint(work)
                .await
                .map_err(|error| error.into_runtime_error_in_context(runtime))?;
        }
    }
    authority()?;
    let names = text_list_from_names(runtime, [target, 1], &names)?;
    authority()?;
    Ok(names)
}
