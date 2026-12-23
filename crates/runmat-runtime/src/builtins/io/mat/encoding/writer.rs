//! Checked Level-5 MAT encoding into one unpublished byte owner. Nested tags
//! backpatch their lengths in that owner instead of retaining matrix copies.

use super::super::authority::MatFsPath;
use super::super::cooperation::MatCodecCooperation;
use super::super::format::{
    MatArray, MatData, FLAG_COMPLEX, FLAG_LOGICAL, MAT_HEADER_LEN, MI_INT32, MI_INT8, MI_MATRIX,
    MI_UINT16, MI_UINT32, MI_UINT8,
};
use super::{MatEncodingFailure, MatEncodingOwner, MatVar};
use crate::BuiltinResult;
use futures::future::LocalBoxFuture;

const ENCODE_WORK_CHUNK: usize = 64 * 1024;

#[cfg(test)]
pub(in crate::builtins::io::mat) async fn write_mat_file(
    path: &MatFsPath,
    vars: &[MatVar],
    owner: MatEncodingOwner,
    cooperation: &mut MatCodecCooperation<'_>,
) -> BuiltinResult<()> {
    write_mat_file_with(path, vars, owner, cooperation, false).await
}

/// Write a Level-5 file; `compress` stores each variable as one
/// zlib-compressed miCOMPRESSED element (MAT-file version 7).
pub(in crate::builtins::io::mat) async fn write_mat_file_with(
    path: &MatFsPath,
    vars: &[MatVar],
    owner: MatEncodingOwner,
    cooperation: &mut MatCodecCooperation<'_>,
    compress: bool,
) -> BuiltinResult<()> {
    let mut bytes = write_mat_bytes_cooperative(vars, owner, Some(cooperation)).await?;
    if compress {
        bytes = compress_elements(&bytes, owner)?;
        cooperation.completed(0).await?;
    }
    cooperation
        .await_io(path.write(&bytes))
        .await?
        .map_err(|error| {
            owner.with_source(
                MatEncodingFailure::Io,
                format!("failed to write '{}': {error}", path.path().display()),
                error,
            )
        })
}

pub(in crate::builtins::io::mat) async fn write_mat_bytes_cooperative(
    vars: &[MatVar],
    owner: MatEncodingOwner,
    mut cooperation: Option<&mut MatCodecCooperation<'_>>,
) -> BuiltinResult<Vec<u8>> {
    completed(&mut cooperation, 0).await?;
    let plan = plan::plan_workspace(vars, owner, &mut cooperation).await?;
    let mut bytes = Vec::new();
    reserve(&mut bytes, plan.total_bytes, owner)?;
    bytes.resize(MAT_HEADER_LEN, 0);
    let desc = super::super::format::TEXT_HEADER;
    bytes[..desc.len()].copy_from_slice(desc);
    bytes[124] = 0x00;
    bytes[125] = 0x01;
    bytes[126] = b'I';
    bytes[127] = b'M';
    let mut directory = crate::builtins::io::mat::strings::Directory::default();
    for (var, matrix_plan) in vars.iter().zip(&plan.matrices) {
        if let Some(class) = crate::builtins::io::mat::strings::class(&var.array.data) {
            let words = directory.marker(&var.array).ok_or_else(|| {
                owner.error(MatEncodingFailure::Io, "invalid MAT object directory")
            })?;
            mcos::reference(&mut bytes, owner, &var.name, class, &words)?;
            continue;
        }
        let workspace = super::super::function::workspace(&var.array)
            .map(|frame| {
                directory.marker(frame).ok_or_else(|| {
                    owner.error(MatEncodingFailure::Io, "invalid function workspace")
                })
            })
            .transpose()?;
        append_matrix(
            &mut bytes,
            workspace.as_deref(),
            &var.array,
            Some(&var.name),
            matrix_plan,
            owner,
            &mut cooperation,
        )
        .await?;
    }
    if bytes.len() != plan.total_bytes {
        return Err(owner.error(
            MatEncodingFailure::Io,
            "MAT encoded length changed after preflight",
        ));
    }
    completed(&mut cooperation, 0).await?;
    mcos::subsystem(&mut bytes, vars, &directory, owner, &mut cooperation).await?;
    Ok(bytes)
}

/// Replace every top-level data element after the header with a
/// miCOMPRESSED element holding the zlib stream of that whole element.
pub(in crate::builtins::io::mat) fn compress_elements(
    bytes: &[u8],
    owner: MatEncodingOwner,
) -> BuiltinResult<Vec<u8>> {
    use std::io::Write;
    let malformed = || owner.error(MatEncodingFailure::Io, "MAT element layout is malformed");
    let mut out = Vec::new();
    reserve(&mut out, bytes.len(), owner)?;
    out.extend_from_slice(bytes.get(..MAT_HEADER_LEN).ok_or_else(malformed)?);
    let mut offset = MAT_HEADER_LEN;
    while offset < bytes.len() {
        if u64::from_le_bytes(bytes[116..124].try_into().unwrap()) == offset as u64 {
            let pos = out.len() as u64;
            out[116..124].copy_from_slice(&pos.to_le_bytes());
        }
        let tag = bytes.get(offset..offset + 8).ok_or_else(malformed)?;
        let length = u32::from_le_bytes([tag[4], tag[5], tag[6], tag[7]]) as usize;
        let end = offset
            .checked_add(8 + length.div_ceil(8) * 8)
            .filter(|end| *end <= bytes.len())
            .ok_or_else(malformed)?;
        let mut encoder =
            flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        let compressed = encoder
            .write_all(&bytes[offset..end])
            .and_then(|_| encoder.finish())
            .map_err(|error| {
                owner.with_source(MatEncodingFailure::Io, "MAT compression failed", error)
            })?;
        let compressed_len = u32::try_from(compressed.len()).map_err(|_| malformed())?;
        out.extend_from_slice(&super::super::format::MI_COMPRESSED.to_le_bytes());
        out.extend_from_slice(&compressed_len.to_le_bytes());
        out.extend_from_slice(&compressed);
        offset = end;
    }
    Ok(out)
}

#[cfg(test)]
fn write_mat_bytes(vars: &[MatVar]) -> BuiltinResult<Vec<u8>> {
    futures::executor::block_on(write_mat_bytes_cooperative(
        vars,
        MatEncodingOwner::Save,
        None,
    ))
}

mod buffer;
mod mcos;
mod plan;
mod validation;
use buffer::{
    append_bytes, append_indices, append_numeric, append_scalars, append_tagged_bytes,
    append_zeroes, begin_tag, completed, end_tag, reserve,
};
use plan::MatrixPlan;

fn append_matrix<'a, 'b>(
    bytes: &'a mut Vec<u8>,
    workspace: Option<&'a [u32]>,
    array: &'a MatArray,
    name: Option<&'a str>,
    plan: &'a MatrixPlan,
    owner: MatEncodingOwner,
    cooperation: &'a mut Option<&mut MatCodecCooperation<'b>>,
) -> LocalBoxFuture<'a, BuiltinResult<()>> {
    Box::pin(async move {
        completed(cooperation, 0).await?;
        if let MatData::McosProperties {
            name: "function_handle_workspace",
            ..
        } = &array.data
        {
            let words = workspace
                .ok_or_else(|| owner.error(MatEncodingFailure::Io, "missing function workspace"))?;
            return mcos::reference(bytes, owner, "", "function_handle_workspace", words);
        }
        let matrix = begin_tag(bytes, MI_MATRIX, owner)?;
        let (flags0, flags1) = match &array.data {
            MatData::Numeric { imag, .. } => (
                array.class.class_code() | if imag.is_some() { FLAG_COMPLEX } else { 0 },
                0,
            ),
            MatData::Logical { .. } => (array.class.class_code() | FLAG_LOGICAL, 0),
            MatData::Sparse {
                values, logical, ..
            } => (
                array.class.class_code() | if *logical { FLAG_LOGICAL } else { 0 },
                u32::try_from(values.len()).map_err(|_| {
                    owner.error(
                        MatEncodingFailure::Io,
                        "sparse value count exceeds MAT-file limits",
                    )
                })?,
            ),
            _ => (array.class.class_code(), 0),
        };
        let mut flags = [0u8; 8];
        flags[..4].copy_from_slice(&flags0.to_le_bytes());
        flags[4..].copy_from_slice(&flags1.to_le_bytes());
        append_tagged_bytes(bytes, MI_UINT32, &flags, owner, cooperation).await?;

        let dimensions = begin_tag(bytes, MI_INT32, owner)?;
        for &dimension in &array.dims {
            let dimension = i32::try_from(dimension).map_err(|_| {
                owner.error(
                    MatEncodingFailure::Io,
                    "dimension exceeds MAT-file int32 range",
                )
            })?;
            append_bytes(bytes, &dimension.to_le_bytes(), owner, cooperation).await?;
        }
        end_tag(bytes, dimensions, owner)?;
        append_tagged_bytes(
            bytes,
            MI_INT8,
            name.unwrap_or("").as_bytes(),
            owner,
            cooperation,
        )
        .await?;

        match &array.data {
            MatData::Numeric { real, imag } => {
                if super::tensor_dtype_mat_class(real.numeric_dtype()) != array.class {
                    return Err(owner.error(
                        MatEncodingFailure::Io,
                        "numeric MAT class does not match authoritative storage",
                    ));
                }
                append_numeric(bytes, real, owner, cooperation).await?;
                if let Some(imag) = imag {
                    if imag.numeric_dtype() != real.numeric_dtype() || imag.len() != real.len() {
                        return Err(owner.error(
                            MatEncodingFailure::Io,
                            "complex numeric components must have matching class and length",
                        ));
                    }
                    append_numeric(bytes, imag, owner, cooperation).await?;
                }
            }
            MatData::Logical { data } => {
                append_tagged_bytes(bytes, MI_UINT8, data, owner, cooperation).await?;
            }
            MatData::StringRow { data } => {
                append_scalars(
                    bytes,
                    super::super::format::MI_UTF16,
                    data,
                    u16::to_le_bytes,
                    owner,
                    cooperation,
                )
                .await?;
            }
            MatData::Strings { .. }
            | MatData::McosProject { .. }
            | MatData::McosReference { .. }
            | MatData::McosProperties { .. } => {
                return Err(owner.error(MatEncodingFailure::Io, "unexpected MAT object reference"))
            }
            MatData::Char { data } => {
                append_scalars(bytes, MI_UINT16, data, u16::to_le_bytes, owner, cooperation)
                    .await?;
            }
            MatData::Cell { elements } => {
                if elements.len() != plan.children.len() {
                    return Err(owner.error(
                        MatEncodingFailure::Io,
                        "MAT cell layout changed after preflight",
                    ));
                }
                for (element, child_plan) in elements.iter().zip(&plan.children) {
                    append_matrix(
                        bytes,
                        workspace,
                        element,
                        None,
                        child_plan,
                        owner,
                        cooperation,
                    )
                    .await?;
                }
            }
            MatData::Struct {
                field_names,
                field_values,
            }
            | MatData::Object {
                field_names,
                field_values,
                ..
            } => {
                if let MatData::Object { class_name, .. } = &array.data {
                    append_tagged_bytes(bytes, MI_INT8, class_name.as_bytes(), owner, cooperation)
                        .await?;
                }
                if field_values.len() != plan.children.len() {
                    return Err(owner.error(
                        MatEncodingFailure::Io,
                        "MAT struct layout changed after preflight",
                    ));
                }
                let width = plan.field_name_width.ok_or_else(|| {
                    owner.error(
                        MatEncodingFailure::Io,
                        "MAT struct width missing from preflight",
                    )
                })?;
                append_tagged_bytes(bytes, MI_INT32, &width.to_le_bytes(), owner, cooperation)
                    .await?;
                let names = begin_tag(bytes, MI_INT8, owner)?;
                for name in field_names {
                    append_bytes(bytes, name.as_bytes(), owner, cooperation).await?;
                    append_zeroes(bytes, width as usize - name.len(), owner, cooperation).await?;
                }
                end_tag(bytes, names, owner)?;
                // The codec node is field-major (field f, element e at
                // f * count + e); Level-5 files are element-major, so write
                // every field of element 1, then of element 2, and so on.
                let field_count = field_names.len();
                let element_count = if field_count == 0 {
                    0
                } else {
                    field_values.len() / field_count
                };
                for element in 0..element_count {
                    for field in 0..field_count {
                        let index = field * element_count + element;
                        append_matrix(
                            bytes,
                            workspace,
                            &field_values[index],
                            None,
                            &plan.children[index],
                            owner,
                            cooperation,
                        )
                        .await?;
                    }
                }
            }
            MatData::Sparse {
                col_ptrs,
                row_indices,
                values,
                ..
            } => {
                append_indices(bytes, row_indices, "sparse row index", owner, cooperation).await?;
                append_indices(bytes, col_ptrs, "sparse column pointer", owner, cooperation)
                    .await?;
                append_numeric(bytes, values, owner, cooperation).await?;
            }
        }
        if bytes.len().checked_sub(matrix + 8) != Some(plan.payload_bytes as usize) {
            return Err(owner.error(
                MatEncodingFailure::Io,
                "MAT encoded matrix disagrees with preflight",
            ));
        }
        end_tag(bytes, matrix, owner)
    })
}

#[cfg(test)]
#[path = "writer/tests.rs"]
mod tests;
