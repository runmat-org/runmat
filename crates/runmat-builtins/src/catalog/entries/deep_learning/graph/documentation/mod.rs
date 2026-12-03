use crate::*;

mod assembly;
mod editing;

pub(super) use assembly::{ASSEMBLE_NETWORK, FIND_PLACEHOLDER_LAYERS, INITIALIZE};
pub(super) use editing::{ADD_LAYERS, ANALYZE_NETWORK, CONNECT_LAYERS, LAYER_GRAPH, REPLACE_LAYER};

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Runtime graph implementation",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/graph.rs",
    ),
};
