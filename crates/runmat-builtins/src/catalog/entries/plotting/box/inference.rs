use super::super::mode_command::{self, ModeCommand};
use crate::BuiltinCatalogEntry;
use runmat_types::{CallInference, CallRequest};

const COMMAND: ModeCommand = ModeCommand {
    name: "box",
    arity_code: "RM-CATALOG-BOX-ARITY",
    argument_code: "RM-CATALOG-BOX-ARGUMENT",
    target_code: "RM-CATALOG-BOX-TARGET",
    modes: &["on", "off"],
    mode_required: false,
};

pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    mode_command::infer(request, entry, &COMMAND)
}
