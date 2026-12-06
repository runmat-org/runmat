use super::super::mode_command::{self, ModeCommand};
use crate::BuiltinCatalogEntry;
use runmat_types::{CallInference, CallRequest};

const COMMAND: ModeCommand = ModeCommand {
    name: "shading",
    arity_code: "RM-CATALOG-SHADING-ARITY",
    argument_code: "RM-CATALOG-SHADING-ARGUMENT",
    target_code: "RM-CATALOG-SHADING-TARGET",
    modes: &["flat", "interp", "faceted"],
    mode_required: true,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    mode_command::infer(request, entry, &COMMAND)
}
