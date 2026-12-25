use super::*;

/// Checked logical image geometry, before any pixel buffer allocation.
pub(super) fn samples(rows: usize, cols: usize, channels: usize) -> BuiltinResult<usize> {
    rows.checked_mul(cols)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or_else(|| {
            imwrite_error_with_detail(&IMWRITE_ERROR_INVALID_IMAGE, "image dimensions overflow")
        })
}

pub(super) fn pixels(rows: usize, cols: usize) -> BuiltinResult<usize> {
    samples(rows, cols, 1)
}

fn checked_allocation_bytes<T>(elements: usize) -> BuiltinResult<usize> {
    let bytes = elements
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| {
            imwrite_error_with_detail(
                &IMWRITE_ERROR_INVALID_IMAGE,
                "image allocation size overflows",
            )
        })?;
    if bytes > isize::MAX as usize {
        return Err(imwrite_error_with_detail(
            &IMWRITE_ERROR_INVALID_IMAGE,
            "image allocation exceeds addressable storage",
        ));
    }
    Ok(bytes)
}

/// Reserve the exact element capacity before image-owned writes or conversion.
pub(super) fn reserve<T>(elements: usize) -> BuiltinResult<Vec<T>> {
    checked_allocation_bytes::<T>(elements)?;
    let mut values = Vec::new();
    values.try_reserve_exact(elements).map_err(|error| {
        imwrite_error_with_source(
            &IMWRITE_ERROR_INVALID_IMAGE,
            "image allocation unavailable",
            error,
        )
    })?;
    Ok(values)
}

#[cfg(test)]
mod tests;
