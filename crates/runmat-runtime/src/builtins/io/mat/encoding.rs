//! Shared Level-5 MAT value conversion and byte encoding.

use super::cooperation::MatCodecCooperation;
use super::format::{MatArray, MatClass, MatData};

mod diagnostics;
use crate::builtins::introspection::object_serialization::MatDeferredPreflight;
use crate::execution::RootedValueLease;
use crate::BuiltinResult;
use diagnostics::MatEncodingFailure;
pub(crate) use diagnostics::MatEncodingOwner;
use futures::future::LocalBoxFuture;
use runmat_value::{
    CharArray, ComplexStorage, IntValue, IntegerStorage, NumericDType, NumericStorage, Value,
};

pub(super) struct MatVar {
    pub(super) name: String,
    pub(super) array: MatArray,
}

mod value;
pub(super) use value::convert_preflighted_value;
#[cfg(test)]
use value::{convert_value, convert_value_with_cooperation};

async fn completed(
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
    work: usize,
) -> BuiltinResult<()> {
    if let Some(cooperation) = cooperation.as_deref_mut() {
        cooperation.completed(work).await?;
    }
    Ok(())
}

async fn inspect_deferred(
    preflight: &MatDeferredPreflight,
    value: &Value,
    cooperation: &mut Option<&mut MatCodecCooperation<'_>>,
) -> BuiltinResult<()> {
    if let Some(cooperation) = cooperation.as_deref_mut() {
        preflight
            .inspect_with(value, async |work| cooperation.completed(work).await)
            .await
    } else {
        preflight.inspect(value).await
    }
}

mod scalars;
use scalars::tensor_dtype_mat_class;

mod writer;
pub(in crate::builtins::io::mat) use writer::write_mat_bytes_cooperative;
#[cfg(test)]
pub(super) use writer::write_mat_file;
pub(super) use writer::write_mat_file_with;
pub fn encode_workspace_to_mat_bytes(
    entries: &[(String, Value)],
) -> impl std::future::Future<Output = BuiltinResult<Vec<u8>>> + '_ {
    // The caller passed borrowed values without a root lease. Admit the entire
    // batch now, before an unpolled future or its first preflight yield.
    let prepared = MatDeferredPreflight::capture(None).and_then(|preflight| {
        let roots = preflight.retain_batch(entries.iter().map(|(_, value)| value))?;
        Ok((preflight, roots))
    });
    async move {
        let (preflight, roots) = prepared?;
        let encode = async {
            let mut cooperation = MatCodecCooperation::new(
                preflight.runtime(),
                None,
                "save",
                &runmat_builtins::SAVE_ERROR_IO,
            )
            .with_allocation_liveness(&preflight);
            encode_rooted_workspace(
                entries,
                MatEncodingOwner::Save,
                Some(&mut cooperation),
                &preflight,
                &roots,
            )
            .await
        };
        match preflight.runtime() {
            Some(runtime) => runtime.scope(encode).await,
            None => encode.await,
        }
    }
}

pub(super) async fn encode_matfile_workspace_to_mat_bytes(
    entries: &[(String, Value)],
    cooperation: &mut MatCodecCooperation<'_>,
    preflight: &MatDeferredPreflight,
) -> BuiltinResult<Vec<u8>> {
    // This newly merged batch combines two caller-owned source leases. Admit
    // its exact root set once rather than asking the generic result mapper to
    // re-register using ordinary allocation.
    let roots = preflight.retain_batch(entries.iter().map(|(_, value)| value))?;
    encode_rooted_workspace(
        entries,
        MatEncodingOwner::MatFile,
        Some(cooperation),
        preflight,
        &roots,
    )
    .await
}

async fn encode_rooted_workspace(
    entries: &[(String, Value)],
    owner: MatEncodingOwner,
    mut cooperation: Option<&mut MatCodecCooperation<'_>>,
    preflight: &MatDeferredPreflight,
    roots: &RootedValueLease,
) -> BuiltinResult<Vec<u8>> {
    for (_, value) in entries {
        inspect_deferred(preflight, value, &mut cooperation).await?;
    }
    let mut mat_vars = Vec::with_capacity(entries.len());
    for (name, value) in entries {
        completed(&mut cooperation, 0).await?;
        let array = convert_preflighted_value(
            value.clone(),
            owner,
            cooperation.as_deref_mut(),
            preflight,
            roots,
        )
        .await?;
        mat_vars.push(MatVar {
            name: name.clone(),
            array,
        });
    }
    preflight.check_current()?;
    write_mat_bytes_cooperative(&mat_vars, owner, cooperation).await
}

#[cfg(test)]
mod tests;
