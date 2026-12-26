//! The message for `batch` inputs that are too large to send to a cluster.
use runmat_execution::value::{GraphNode, PayloadGraph, ValueLimits, ValuePayload};
use runmat_runtime::execution::{DeferredCall, DeferredProgram, ExecutionServiceError};

/// `error` stopped the preparation of `call`. If its inputs exceed what one task may carry, the
/// result names their size and the limit; any other error stays as it is.
pub(super) fn explain(call: &DeferredCall, error: ExecutionServiceError) -> ExecutionServiceError {
    let DeferredProgram::SelectedGraph(selected) = &call.program else {
        return error;
    };
    let unlimited = ValueLimits {
        max_inline_bytes: u64::MAX,
        ..ValueLimits::default()
    };
    selected
        .snapshot(&call.invocation, unlimited)
        .ok()
        .and_then(|captured| too_large(&captured.graph))
        .map_or(error, ExecutionServiceError::Failed)
}

fn too_large(graph: &PayloadGraph) -> Option<String> {
    let limit = ValueLimits::default().max_inline_bytes;
    let leaves = graph.nodes.iter().filter_map(|node| match node {
        GraphNode::Leaf { value } => ValuePayload::inline_bytes(std::slice::from_ref(value)).ok(),
        _ => None,
    });
    let (mut total, mut largest) = (0_u64, 0_u64);
    for size in leaves {
        total = total.saturating_add(size);
        largest = largest.max(size);
    }
    if total <= limit {
        return None;
    }
    let (inputs, allowed) = if largest > limit {
        let (size, allowed) = sizes(largest, limit);
        (
            format!("An input of the parallel task ({size}) is"),
            allowed,
        )
    } else {
        let (together, allowed) = sizes(total, limit);
        let (size, _) = sizes(largest, limit);
        (
            format!(
                "The inputs of the parallel task ({together} together, the largest has {size}) are"
            ),
            allowed,
        )
    };
    Some(format!(
        "{inputs} too large to send to a cluster worker. All values of one task together may have \
         at most {allowed}. Create the data inside the function instead."
    ))
}

/// Two sizes in words, with as many decimals as it takes to tell them apart.
fn sizes(left: u64, right: u64) -> (String, String) {
    for decimals in 1..=6 {
        let pair = (in_words(left, decimals), in_words(right, decimals));
        if left == right || pair.0 != pair.1 {
            return pair;
        }
    }
    (format!("{left} bytes"), format!("{right} bytes"))
}

fn in_words(bytes: u64, decimals: usize) -> String {
    const KIB: u64 = 1024;
    const MIB: u64 = 1024 * KIB;
    const GIB: u64 = 1024 * MIB;
    let (unit, name) = match bytes {
        GIB.. => (GIB, "GB"),
        MIB.. => (MIB, "MB"),
        _ => (KIB, "KB"),
    };
    format!("{:.decimals$} {name}", bytes as f64 / unit as f64)
}

#[cfg(test)]
mod tests;
