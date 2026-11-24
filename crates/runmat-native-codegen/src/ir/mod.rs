mod assembly;
mod block;
mod frame_state;
mod function;
mod ids;
mod instruction;
mod liveness;
mod print;
mod source_services;
mod super_constructor;
mod types;
mod value;
mod verify;

pub use assembly::*;
pub use block::*;
pub use frame_state::*;
pub use function::*;
pub use ids::*;
pub use instruction::*;
pub use liveness::*;
pub use print::*;
pub use super_constructor::*;
pub use types::*;
pub use value::*;

pub(crate) fn mir_body_digest(
    metadata: &runmat_mir::MirFunctionMetadata,
    body: &runmat_mir::MirBody,
) -> crate::NativeCodegenResult<runmat_execution::Digest> {
    let bytes = serde_json::to_vec(&(metadata, body)).map_err(|error| {
        crate::NativeCodegenError::new("native.lowering.entrypoint_binding", error.to_string())
    })?;
    Ok(runmat_execution::Digest::sha256(&bytes))
}
