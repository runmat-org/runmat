//! The comparison of a result that a cluster sent back with the result of a local run.
use std::collections::BTreeSet;

use runmat_execution_runner_native::CompletedFeaStudyResult;

/// Where a run had its memory and which way it solved. A run on a cluster does not know them.
const PLACEMENT_ENTRIES: [&str; 2] = ["effective_memory_ceiling_bytes", "static_solve_path"];

/// Identities of a structural solve and of what it produced. They cover the resource plan of the
/// solve, with the CPU, memory and time of its worker, so the place of the run changes them. The
/// solved values have a digest of their own, `source_payload_digest`, and the inputs of the study
/// have the definition digest: both are compared.
const SOLVE_IDENTITIES: [&str; 6] = [
    "states/N/identity",
    "states/N/source_result",
    "steps/N/numerical_receipt/identity",
    "steps/N/numerical_receipt/source_result",
    "steps/N/numerical_receipt/source_workload",
    "steps/N/solver_result_identity",
];

/// Entries of the other results that hold or cover the memory ceiling of the run, which is the
/// memory of its worker. Everything else that they cover is compared as an entry of its own.
const MEMORY_ENTRIES: [&str; 21] = [
    "source_workload",
    "results/N/source_workload",
    "workload/template/model/sequence/steps/N/accuracy/resources/maximum_resident_bytes",
    "data/numerical_plan",
    "data/source_workload",
    "N/checkpoint/content_digest",
    "N/checkpoint/controller_scope",
    "N/identity",
    "N/request/predecessor/artifact_digest",
    "N/request/predecessor/controller_digest",
    "N/request/workload",
    "N/N/content_digest",
    "N/N/identity",
    "N/N/payload/state/block/checkpoint/content_digest",
    "N/N/payload/state/block/checkpoint/controller_scope",
    "N/N/payload/state/block/identity",
    "N/N/payload/state/block/request/predecessor/artifact_digest",
    "N/N/payload/state/block/request/predecessor/controller_digest",
    "N/N/payload/state/block/request/workload",
    "N/N/payload/state/workload/model/sequence/steps/N/accuracy/resources/maximum_resident_bytes",
    "N/N/source_result",
];

/// The entries of the two results that differ. None says that every solved value is the same.
pub(crate) fn differences(
    cluster: &CompletedFeaStudyResult,
    local: &CompletedFeaStudyResult,
) -> Vec<String> {
    let mut differences = Vec::new();
    differing_entries("", &values(cluster), &values(local), &mut differences);
    differences
}

/// All entries of a result.
fn values(result: &CompletedFeaStudyResult) -> serde_json::Value {
    use CompletedFeaStudyResult as Result;
    match result {
        Result::Structural(result) => serde_json::to_value(result.numerical()),
        Result::Thermal(result) => serde_json::to_value((
            &result.completion.manifest,
            &result.completion.field_partitions,
            &result.completion.states,
        )),
        Result::Electrical(result) => serde_json::to_value(&result.completion.result),
        Result::Magnetic(result) => serde_json::to_value(&result.completion.result),
        Result::Maxwell(result) => serde_json::to_value(&result.completion.result),
        Result::Acoustic(result) => serde_json::to_value(&result.completion.result),
        Result::Fluid(result) => serde_json::to_value(&result.completion.result),
        Result::Nonlinear(result) => {
            serde_json::to_value((&result.completion.terminal_block, &result.completion.states))
        }
        _ => panic!("no comparison for this physics"),
    }
    .unwrap()
}

/// The path and both values of every entry that differs, except the placement entries that the
/// cluster run leaves empty and the identities that the place of the run changes.
fn differing_entries(
    path: &str,
    cluster: &serde_json::Value,
    local: &serde_json::Value,
    differences: &mut Vec<String>,
) {
    use serde_json::Value;
    match (cluster, local) {
        (Value::Object(cluster), Value::Object(local)) => {
            for name in cluster.keys().chain(local.keys()).collect::<BTreeSet<_>>() {
                let [cluster, local] =
                    [cluster, local].map(|entries| entries.get(name).unwrap_or(&Value::Null));
                if cluster.is_null() && PLACEMENT_ENTRIES.contains(&name.as_str()) {
                    continue;
                }
                differing_entries(&format!("{path}/{name}"), cluster, local, differences);
            }
        }
        (Value::Array(cluster), Value::Array(local)) if cluster.len() == local.len() => {
            for (index, (cluster, local)) in cluster.iter().zip(local).enumerate() {
                differing_entries(&format!("{path}/{index}"), cluster, local, differences);
            }
        }
        _ if cluster == local => {}
        _ if depends_on_the_place(path) => {}
        _ => {
            let short = |value: &Value| value.to_string().chars().take(80).collect::<String>();
            differences.push(format!(
                "{path}: {} instead of {}",
                short(cluster),
                short(local)
            ));
        }
    }
}

fn depends_on_the_place(path: &str) -> bool {
    let path = path
        .split('/')
        .skip(1)
        .map(|name| match name.parse::<usize>() {
            Ok(_) => "N",
            Err(_) => name,
        })
        .collect::<Vec<_>>()
        .join("/");
    // A structural result starts with its kind.
    let below_the_kind = path.split_once('/').map_or("", |(_, path)| path);
    SOLVE_IDENTITIES.contains(&below_the_kind) || MEMORY_ENTRIES.contains(&path.as_str())
}
