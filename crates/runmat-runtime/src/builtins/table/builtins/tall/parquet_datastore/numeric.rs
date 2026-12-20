//! Read a bounded number of original observations from a selected manifest.
use super::*;

pub(super) fn admit_mode(
    mode: ReadSize,
    controls: &DatastoreProjectionOptions,
    caller: &'static str,
) -> BuiltinResult<()> {
    if matches!(mode, ReadSize::Rows(_)) && controls.has_row_filter() {
        return Err(error(
            caller,
            "RunMat:parquetDatastore:FilteredNumericReadSizeUnavailable",
            "numeric ReadSize with RowFilter does not yet have a verified cursor policy",
        ));
    }
    Ok(())
}

pub(super) async fn read(
    authority: &BatchAuthority<'_, FileInput>,
    paths: &[PathBuf],
    descriptor: &ObjectInstance,
    controls: &DatastoreProjectionOptions,
    original: ParquetDatastorePosition,
    count: usize,
) -> BuiltinResult<(RootedValue, ParquetDatastorePosition)> {
    const CALLER: &str = "read";
    let runtime = authority.runtime;
    let allocation = authority.allocation;
    let check = || authority.check();
    let invalid_advance = || owner_error(CALLER, ParquetDatastoreCursorError::InvalidAdvance);
    let mut files = locations::Cursor::new(paths, locations::Options::parquet(descriptor, CALLER)?);
    let mut binding = None;
    let mut output = Suffix::new(None);
    let mut file_index = 0usize;
    let mut remaining = count;
    let mut next = original;

    while let Some(file) = authority
        .guard(files.next_file(&authority.input, runtime, CALLER))
        .await?
    {
        if file_index < original.file {
            if binding.is_none() {
                binding = Some(
                    authority
                        .guard(PinnedParquetBatches::prepare_binding(
                            runtime, allocation, &file, controls, &check,
                        ))
                        .await?,
                );
            }
        } else {
            let (group, row) = if file_index == original.file {
                (original.row_group, original.row)
            } else {
                (0, 0)
            };
            let mut reader = authority
                .guard(PinnedParquetBatches::open(
                    runtime,
                    allocation,
                    file,
                    controls,
                    &mut binding,
                    Some(remaining.min(1024)),
                    ReadSelection::Rows {
                        group,
                        row,
                        count: remaining,
                    },
                    &check,
                ))
                .await?;
            let window = reader.physical_window().ok_or_else(invalid_advance)?;
            if window.rows != 0 {
                let mut undecoded = window.rows;
                while let Some(batch) = authority
                    .guard(reader.next(runtime, allocation, &check))
                    .await?
                {
                    let Value::Object(table) = batch.value() else {
                        return Err(invalid_advance());
                    };
                    undecoded = undecoded
                        .checked_sub(crate::builtins::table::table_height(table)?)
                        .ok_or_else(invalid_advance)?;
                    authority
                        .guard(output.append(runtime, allocation, batch))
                        .await?;
                }
                if undecoded != 0 {
                    return Err(invalid_advance());
                }
            }
            remaining = remaining
                .checked_sub(window.rows)
                .ok_or_else(invalid_advance)?;
            next = if window.at_file_end {
                ParquetDatastorePosition {
                    file: file_index.checked_add(1).ok_or_else(invalid_advance)?,
                    ..ParquetDatastorePosition::default()
                }
            } else {
                ParquetDatastorePosition {
                    file: file_index,
                    row_group: window.next_group,
                    row: window.next_row,
                }
            };
            if remaining == 0 {
                break;
            }
        }
        file_index = file_index.checked_add(1).ok_or_else(invalid_advance)?;
    }
    if remaining == count {
        return Err(error(
            CALLER,
            "RunMat:parquetDatastore:NoData",
            "the datastore is exhausted",
        ));
    }
    let output = authority.guard(output.finish(runtime, allocation)).await?;
    Ok((output, next))
}
