//! Part displays for the configurations an assembly uses.
//!
//! An assembly can place one part file in several configurations (a named configuration, or
//! input values on top of one: `configuration = { select = inputs, values = { chord = 2 m } }`).
//! Each distinct configuration is regenerated once on the installed kernel and tessellated, so
//! every occurrence draws its own configuration's geometry.

use crate::runtime::{part_cache, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::resolve::ResolvedAssembly;
use runmat_cad::assembly::source::ConfigKey;
use runmat_cad::display::{configuration_key, part_display, PartDisplay};
use runmat_cad::model::PartDocument;
use runmat_cad::regen::{regenerate, RegenCache, RegenContext, RegenRequest, RegenResult};
use runmat_cad::sketch_solver::ConstraintSketchSolver;
use runmat_cad::units::Units;
use runmat_cad::value::ValueExpr;
use std::collections::BTreeMap;

/// The document with `key`'s input values as its input defaults.
fn configured_document(document: &PartDocument, key: &ConfigKey) -> PartDocument {
    let mut doc = document.clone();
    for input in doc.inputs.iter_mut() {
        let Some(si) = key.inputs.get(&input.name) else {
            continue;
        };
        let si_unit = Units
            .kind(&input.kind)
            .map(runmat_cad::value::si_symbol)
            .unwrap_or("");
        input.default = if si_unit.is_empty() {
            ValueExpr::number(*si)
        } else {
            ValueExpr::qty(*si, si_unit)
        };
    }
    doc
}

/// The part `document` regenerated in configuration `key` (a named configuration and input
/// values on top of it) on a fresh kernel, which holds the result's bodies. `path` is the part's
/// file: the `.m` functions its values call are found from there.
pub fn regenerate_configured(
    path: &str,
    document: &PartDocument,
    key: &ConfigKey,
) -> (RegenResult, Box<dyn crate::kernel::DesignKernel>) {
    regenerate_configured_watched(path, document, key, &std::cell::Cell::new(false))
}

/// [`regenerate_configured`], noting in `used` whether the regeneration asked for a dynamic value.
fn regenerate_configured_watched(
    path: &str,
    document: &PartDocument,
    key: &ConfigKey,
    used: &std::cell::Cell<bool>,
) -> (RegenResult, Box<dyn crate::kernel::DesignKernel>) {
    let doc = configured_document(document, key);
    let kernel = crate::kernel::make();
    let result = crate::runtime::values_host::with_evaluator(path, |dynamic| {
        let watched = crate::runtime::part_cache::Watched::new(dynamic, used);
        let ctx = RegenContext {
            kernel: kernel.as_ref(),
            tessellator: Some(kernel.as_ref()),
            solver: &ConstraintSketchSolver,
            units: &Units,
            dynamic: &watched,
            lock: None,
            catalog: None,
            policy: Default::default(),
            slots: None,
        };
        let request = RegenRequest {
            configuration: key.name.clone(),
        };
        regenerate(&doc, &ctx, &request, &mut RegenCache::default())
    });
    (result, kernel)
}

/// Displays of every non-default part configuration `resolved` places, keyed as
/// `assembly_display_configured` reads them, and of every pose it places a flex board in.
/// `documents` holds each part file's document and `reads` what it reads.
pub fn configured_displays(
    resolved: &ResolvedAssembly,
    documents: &BTreeMap<String, PartDocument>,
    reads: &BTreeMap<String, String>,
    files: &Files,
) -> BTreeMap<(String, String), PartDisplay> {
    let mut out = BTreeMap::new();
    for node in &resolved.nodes {
        let posed = crate::board_pose::is_posed(node);
        if node.definition.kind != DefinitionKind::Part && !posed || node.represented_by_ancestor {
            continue;
        }
        if node.configuration == ConfigKey::default() {
            continue;
        }
        let key = configuration_key(node);
        if out.contains_key(&key) {
            continue;
        }
        if posed {
            let pose = crate::board_pose::pose_of(&node.configuration);
            if crate::board_pose::left_out(&key.0, files, pose) {
                continue;
            }
            // A pose the board can't take is reported where the assembly resolves.
            if let Ok(display) = crate::board_pose::posed_display(&key.0, files, pose) {
                out.insert(key, display);
            }
            continue;
        }
        let Some(document) = documents.get(&key.0) else {
            continue;
        };
        // Kept across compiles by the part's document, the configuration and the files the part
        // reads ([`part_cache`]).
        let cache_key = part_cache::configured_key(&key.0, document, &node.configuration, reads);
        if part_cache::skip(&cache_key) {
            continue;
        }
        let part = part_cache::configured_part(cache_key, || {
            let used = std::cell::Cell::new(false);
            let (result, kernel) =
                regenerate_configured_watched(&key.0, document, &node.configuration, &used);
            let mut display = part_display(
                &result,
                kernel.as_ref(),
                &crate::runtime::ASSEMBLY_TESSELLATION,
            );
            display.levels = runmat_cad::display::display_levels(
                &result,
                kernel.as_ref(),
                &crate::runtime::ASSEMBLY_TESSELLATION,
            );
            // A configured occurrence draws in the part's own colors, as its default does.
            runmat_cad::appearance::apply_document_appearance(
                &configured_document(document, &node.configuration),
                &result,
                &mut display,
            );
            (part_cache::ConfiguredPart { display }, used.get())
        });
        out.insert(key, part.display.clone());
    }
    out
}

#[cfg(test)]
mod tests {
    use crate::runtime::{compile_json, Files};
    use serde_json::Value;

    /// An occurrence configured by input draws in the part's own color, as the default one does
    /// (it had drawn in its material's appearance, so a glass-filled nylon cowl drew see-through).
    #[test]
    fn a_configured_occurrence_draws_in_the_parts_color() {
        let block = "import { glass_filled_nylon } from \"./materials.module\"\n\npart block {\n    input width : length = 20 mm\n    sketch s on origin.xy {\n        l1 = line(start = [0 mm, 0 mm], end = [input.width, 0 mm])\n        l2 = line(start = l1.end, end = [input.width, 10 mm])\n        l3 = line(start = l2.end, end = [0 mm, 10 mm])\n        l4 = line(start = l3.end, end = l1.start)\n    }\n    feature box = extrude(profile = sketch.s, distance = 5 mm)\n    output block = { body = feature.box.body, material = \"glass_filled_nylon\", color = \"#4A4F57\" }\n}\n";
        let rig = "import { block } from \".\"\n\nassembly rig {\n    instance plain : block\n    instance wide : block = {\n        inputs = { width = 40 mm }\n        placement = offset(translation = [0 mm, 50 mm, 0 mm])\n    }\n}\n";
        let files: Files = [
            ("/p/block.part".to_owned(), block.to_owned()),
            ("/p/rig.assembly".to_owned(), rig.to_owned()),
        ]
        .into();
        let files = crate::test_materials::with(files);
        let out: Value =
            serde_json::from_str(&compile_json("/p/rig.assembly", rig, &files)).unwrap();
        let protos = out["display"]["data"]["prototypes"]
            .as_array()
            .expect("prototypes");
        assert_eq!(protos.len(), 2, "{}", out["diagnostics"]);
        let want = runmat_cad::appearance::parse_srgb_hex("#4A4F57").unwrap();
        for p in protos {
            let got: Vec<f32> = p["appearance"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap() as f32)
                .collect();
            assert_eq!(got, want.to_vec(), "{}", p["configuration"]);
        }
    }
}
