//! Checked, cooperatively filled dense workspaces for t-SNE geometry.

use super::{cooperation::TsneCooperation, internal_resource, internal_with_source};
use crate::BuiltinResult;
use nalgebra::DMatrix;

pub(super) async fn zero_matrix(
    rows: usize,
    cols: usize,
    cooperation: &mut TsneCooperation,
) -> BuiltinResult<DMatrix<f64>> {
    let count = rows
        .checked_mul(cols)
        .ok_or_else(|| internal_resource("tsne: matrix workspace shape overflow"))?;
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|source| {
        internal_with_source("tsne: matrix workspace exceeds available memory", source)
    })?;
    for _ in 0..count {
        values.push(0.0);
        cooperation.completed(1).await?;
    }
    Ok(DMatrix::from_vec(rows, cols, values))
}

pub(super) async fn zero_rows(
    rows: usize,
    cols: usize,
    cooperation: &mut TsneCooperation,
) -> BuiltinResult<Vec<Vec<f64>>> {
    rows.checked_mul(cols)
        .ok_or_else(|| internal_resource("tsne: projection shape overflow"))?;
    let mut output = Vec::new();
    output.try_reserve_exact(rows).map_err(|source| {
        internal_with_source(
            "tsne: projected observations exceed available memory",
            source,
        )
    })?;
    for _ in 0..rows {
        let mut values = Vec::new();
        values.try_reserve_exact(cols).map_err(|source| {
            internal_with_source("tsne: projected features exceed available memory", source)
        })?;
        for _ in 0..cols {
            values.push(0.0);
            cooperation.completed(1).await?;
        }
        output.push(values);
        cooperation.completed(1).await?;
    }
    Ok(output)
}

#[cfg(test)]
mod tests;
