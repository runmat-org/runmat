//! Exact STEP AP242 from the installed kernel (runmat-cad-wasm's exchange): a part's exact
//! B-rep with its material and face names; an assembly with its hierarchy as authored, one
//! product per part configuration, and each placed board as the products `board.export` writes.
//! What isn't written goes to the notes. `None` when the kernel cannot export (the grid test double),
//! so the caller falls back to the faceted writer.

use crate::{kind_of, text_of, DesignKind, Files, ToolError};
use runmat_cad::regen::kernel::ExchangeFormat;
use runmat_cad_wasm::exchange::board::BoardStepOptions;
use runmat_cad_wasm::exchange::notes::is_refusal;
use runmat_cad_wasm::exchange::{assembly_step_in, part_export};

fn not_compiled(path: &str, message: String) -> ToolError {
    if is_refusal(&message) {
        return ToolError::new("unread_table", message);
    }
    ToolError::new(
        "not_compiled",
        format!("{path} doesn't compile (design.check lists why): {message}"),
    )
}

/// The STEP AP242 text of the part or assembly at `path` (in its named configuration
/// `configuration`, when given), or `None` when the installed kernel does not write STEP.
pub fn exact_step_in(
    path: &str,
    files: &Files,
    configuration: Option<&str>,
    boards: &BoardStepOptions,
    notes: &mut Vec<String>,
) -> Result<Option<Vec<u8>>, ToolError> {
    let text = text_of(files, path)?;
    match kind_of(path)? {
        DesignKind::Part => {
            let out = part_export(path, text, files, configuration, ExchangeFormat::Ap242)
                .map_err(|m| not_compiled(path, m))?;
            Ok(out.map(|out| {
                notes.extend(out.notes);
                out.bytes
            }))
        }
        DesignKind::Assembly => {
            let out = assembly_step_in(path, text, files, configuration, Some(boards))
                .map_err(|m| not_compiled(path, m))?;
            Ok(out.map(|out| {
                notes.extend(out.notes);
                out.step
            }))
        }
        _ => Ok(None),
    }
}
