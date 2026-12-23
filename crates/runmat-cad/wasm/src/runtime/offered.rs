//! The configurations a component can use, on its index row (`configurations`): a part's, or the
//! poses of a flex board. A component whose file offers only its default has none.

use super::Files;
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::resolve::ResolvedAssembly;
use runmat_cad::model::PartDocument;
use serde_json::{json, Value};
use std::collections::BTreeMap;

pub(super) fn mark_rows(
    index: &mut Value,
    resolved: &ResolvedAssembly,
    documents: &BTreeMap<String, PartDocument>,
    files: &Files,
) {
    let mut by_file: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut offers: BTreeMap<String, String> = BTreeMap::new();
    for n in 0..resolved.nodes.len() as u32 {
        let node = resolved.node(n);
        let file = node.source_key();
        by_file
            .entry(file.clone())
            .or_insert_with(|| match node.definition.kind {
                DefinitionKind::Circuit => crate::board_pose::poses(&file, files)
                    .into_iter()
                    .map(|(name, _)| name)
                    .collect(),
                _ => documents.get(&file).map_or_else(Vec::new, |d| {
                    d.all_configurations()
                        .into_iter()
                        .map(|c| c.name.0)
                        .collect()
                }),
            });
        offers.insert(node.uuid.to_string(), file);
    }
    let Some(rows) = index["occurrences"].as_array_mut() else {
        return;
    };
    for row in rows {
        let names = row["uuid"]
            .as_str()
            .and_then(|u| offers.get(u))
            .and_then(|f| by_file.get(f))
            .filter(|names| !names.is_empty());
        if let (Some(names), Some(row)) = (names, row.as_object_mut()) {
            row.insert("configurations".into(), json!(names));
        }
    }
}
