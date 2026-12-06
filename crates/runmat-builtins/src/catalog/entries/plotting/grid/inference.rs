use super::super::mode_command::{self, ModeCommand};
use crate::BuiltinCatalogEntry;
use runmat_types::{CallInference, CallRequest};

const COMMAND: ModeCommand = ModeCommand {
    name: "grid",
    arity_code: "RM-CATALOG-GRID-ARITY",
    argument_code: "RM-CATALOG-GRID-ARGUMENT",
    target_code: "RM-CATALOG-GRID-TARGET",
    modes: &["on", "off", "minor"],
    mode_required: false,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    mode_command::infer(request, entry, &COMMAND)
}
