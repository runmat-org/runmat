//! The pose a flex board takes in an assembly.
//!
//! An occurrence of a circuit names its pose as an occurrence of a part names its
//! configuration: `configuration = { select = named, name = installed }` places the board in
//! its layout's fold state `installed`, and `folded` places it with every bend at its full
//! angle. An occurrence with no configuration lies flat. The view, the box, the interference
//! and clearance checks and the mass of an occurrence all read the pose named there.

use crate::board::{board_inputs, compile_inputs, BoardInputs};
use crate::runtime::{part_cache, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::resolve::{OccNode, ResolvedAssembly};
use runmat_cad::assembly::source::{
    Aabb, ConfigKey, ConfiguredSummary, DefinitionSummary, MemorySource,
};
use runmat_cad::display::PartDisplay;
use runmat_cad::ids::ConfigurationName;
use runmat_circuit::flex::pose::PoseRequest;
use std::cell::RefCell;
use std::collections::BTreeMap;

/// The pose `key` names; empty for flat.
pub(crate) fn pose_of(key: &ConfigKey) -> &str {
    key.name.as_ref().map_or("", |n| n.0.as_str())
}

fn key_of(file: &str, inputs: &BoardInputs, pose: &str) -> String {
    part_cache::board_key(
        file,
        &inputs.layout,
        &inputs.text,
        &inputs.circuit_files,
        pose,
    )
}

/// Board `file`'s 3D model in `pose` (empty for flat), kept as
/// [`crate::board::board_display`] says, or why there is none.
pub(crate) fn posed_display(file: &str, files: &Files, pose: &str) -> Result<PartDisplay, String> {
    let inputs = board_inputs(file, files)?;
    part_cache::board_part(key_of(file, &inputs, pose), || {
        let session = compile_inputs(&inputs)?;
        let board = session.compiled_board().ok_or("no board")?;
        let model = session.posed_model(&PoseRequest::named(board, pose))?;
        Ok(crate::board::display_of(&model))
    })
}

/// The digest [`posed_display`] keeps a pose's model by.
pub(crate) fn posed_digest(file: &str, files: &Files, pose: &str) -> Option<String> {
    let inputs = board_inputs(file, files).ok()?;
    Some(part_cache::digest(&key_of(file, &inputs, pose)))
}

/// Whether a compile running as a probe leaves a pose of board `file` out
/// ([`crate::board::left_out`]).
pub(crate) fn left_out(file: &str, files: &Files, pose: &str) -> bool {
    board_inputs(file, files).is_ok_and(|i| part_cache::skip(&key_of(file, &i, pose)))
}

/// Each pose a board offers beside flat, with the box it fills (m) or why the board can't fold
/// into it.
pub(crate) type Poses = Vec<(String, Result<Aabb, String>)>;

/// Boards whose poses are kept, the least recently used first.
const KEPT: usize = 16;

thread_local! {
    static POSES: RefCell<Vec<(String, Poses)>> = const { RefCell::new(Vec::new()) };
}

/// The poses board `file` offers, kept by everything its compile reads.
pub(crate) fn poses(file: &str, files: &Files) -> Poses {
    let Ok(inputs) = board_inputs(file, files) else {
        return Poses::new();
    };
    // Without a bend or a fold state there is nothing to compile for.
    let parsed = runmat_circuit::syntax::board::parse_board(&inputs.layout, &inputs.text);
    if parsed
        .board
        .is_none_or(|b| PoseRequest::offered(&b).is_empty())
    {
        return Poses::new();
    }
    let digest = part_cache::digest(&key_of(file, &inputs, ""));
    let held = POSES.with(|p| {
        let mut p = p.borrow_mut();
        let at = p.iter().position(|(k, _)| *k == digest)?;
        let entry = p.remove(at);
        p.push(entry);
        p.last().map(|(_, poses)| poses.clone())
    });
    if let Some(poses) = held {
        return poses;
    }
    let Ok(session) = compile_inputs(&inputs) else {
        return Poses::new();
    };
    let poses: Poses = session
        .poses()
        .into_iter()
        .map(|name| {
            let found = match session.folded_solid(&name) {
                Some(Ok(pieces)) => Ok(pieces
                    .iter()
                    .map(crate::board_solid::piece_box)
                    .fold(Aabb::EMPTY, |a, b| a.union(&b))),
                Some(Err(why)) => Err(why),
                None => Err("the board has no bends".into()),
            };
            (name, found)
        })
        .collect();
    POSES.with(|p| {
        let mut p = p.borrow_mut();
        p.push((digest, poses.clone()));
        if p.len() > KEPT {
            p.remove(0);
        }
    });
    poses
}

/// Why a pose of a board can't be made, by the definition's file and the pose's name.
pub(crate) type Refused = BTreeMap<(String, String), String>;

/// Adds board `file` to `source` with every pose it offers as a configuration. A pose the board
/// can't fold into keeps the flat box, and its reason goes to `refused`.
pub(crate) fn add_board(
    source: &mut MemorySource,
    mut summary: DefinitionSummary,
    flat: ConfiguredSummary,
    file: &str,
    files: &Files,
    refused: &mut Refused,
) {
    let poses = poses(file, files);
    let definition = summary.definition.clone();
    summary.configurations = poses
        .iter()
        .map(|(n, _)| ConfigurationName::new(n))
        .collect();
    source.add_part(summary, flat.clone());
    for (name, found) in poses {
        let key = ConfigKey {
            name: Some(ConfigurationName::new(&name)),
            ..ConfigKey::default()
        };
        let mut configured = flat.clone();
        match found {
            Ok(bbox) => configured.bbox = Some(bbox),
            Err(why) => {
                refused.insert((definition.file.0.clone(), name), why);
            }
        }
        source.add_configuration(&definition, &key, configured);
    }
}

/// Whether `node` is a board placed in a named pose.
pub(crate) fn is_posed(node: &OccNode) -> bool {
    node.definition.kind == DefinitionKind::Circuit && node.configuration.name.is_some()
}

/// What to say of each board occurrence whose pose is in `refused`.
pub(crate) fn refusals(resolved: &ResolvedAssembly, refused: &Refused) -> Vec<String> {
    if refused.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (id, node) in resolved.nodes.iter().enumerate() {
        if !is_posed(node) {
            continue;
        }
        let pose = pose_of(&node.configuration);
        let at = (node.definition.file.0.clone(), pose.to_owned());
        if let Some(why) = refused.get(&at) {
            let name = resolved.path(id as u32);
            out.push(format!(
                "`{name}` draws flat: its board can't take the pose `{pose}`: {why}"
            ));
        }
    }
    out
}
