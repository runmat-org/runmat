//! An assembly's exact meshes for the mesh formats (3MF, STL, glTF): one prototype per part
//! file and configuration, tessellated by the kernel in f64, and each occurrence at its world
//! transform from the resolved tree (f64). The canvas display holds f32 transforms and coarser
//! assembly tessellations, so exports never read it: a 10 mm placement exports as 10 mm.

use crate::configured::regenerate_configured;
use crate::runtime::{resolve_assembly_in, Diagnostic, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::source::ConfigKey;
use runmat_cad::regen::kernel::{BodyMesh, FaceMesh, TessellationOptions};
use std::collections::BTreeMap;

/// One part file in one configuration: its bodies in the part's frame (metres).
pub struct MeshPrototype {
    pub file: String,
    /// The configuration's name, when the occurrence names one.
    pub configuration: Option<String>,
    pub material: Option<String>,
    /// The display color of its material ([`runmat_cad::appearance`]).
    pub appearance: [f32; 4],
    pub part_number: Option<String>,
    pub bodies: Vec<BodyMesh>,
}

/// One drawn occurrence: its display path, its prototype and its world transform (the
/// rotation's rows, then the translation in metres).
pub struct MeshOccurrence {
    pub path: String,
    pub prototype: usize,
    pub world: [f64; 12],
}

pub struct AssemblyMeshes {
    pub prototypes: Vec<MeshPrototype>,
    pub occurrences: Vec<MeshOccurrence>,
    /// Which of its parts have an error, and what of it isn't here and why, each once.
    pub notes: Vec<String>,
}

/// A board display's faces as kernel meshes (the board model has no kernel bodies).
fn display_bodies(display: &runmat_cad::display::PartDisplay) -> Vec<BodyMesh> {
    display
        .bodies
        .iter()
        .map(|b| BodyMesh {
            faces: b
                .faces
                .iter()
                .map(|f| FaceMesh {
                    positions: f
                        .positions
                        .chunks_exact(3)
                        .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64])
                        .collect(),
                    triangles: f
                        .triangles
                        .chunks_exact(3)
                        .map(|t| [t[0], t[1], t[2]])
                        .collect(),
                    normals: Vec::new(),
                })
                .collect(),
            ..Default::default()
        })
        .collect()
}

/// The assembly at `path` (in its named configuration `configuration`) as exact meshes.
pub fn assembly_meshes(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<AssemblyMeshes, Vec<Diagnostic>> {
    assembly_meshes_with(
        path,
        text,
        files,
        configuration,
        &TessellationOptions::default(),
    )
}

/// [`assembly_meshes`] tessellated with `options` (an export's mesh resolution).
pub fn assembly_meshes_with(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    options: &TessellationOptions,
) -> Result<AssemblyMeshes, Vec<Diagnostic>> {
    let resolution = resolve_assembly_in(path, text, files, configuration)?;
    super::notes::assembly_tables_read(&resolution, files).map_err(|message| {
        vec![Diagnostic {
            code: "cad.xref.publisher_table".into(),
            path: path.to_owned(),
            start: 0,
            end: 0,
            severity: "error".into(),
            message,
        }]
    })?;
    let resolved = &resolution.resolved;
    let mut out = AssemblyMeshes {
        prototypes: Vec::new(),
        occurrences: Vec::new(),
        notes: Vec::new(),
    };
    let note = |notes: &mut Vec<String>, said: String| {
        if !notes.contains(&said) {
            notes.push(said);
        }
    };
    let mut prototype_of: BTreeMap<
        (
            String,
            String,
            Option<runmat_cad::appearance::MaterialDeclaration>,
        ),
        usize,
    > = BTreeMap::new();
    for (id, node) in resolved.nodes.iter().enumerate() {
        if node.parent.is_none()
            || !runmat_cad::assembly::representation::exported(resolved, id as u32)
        {
            continue;
        }
        let file = node.source_key();
        if node.failed {
            let unbuilt = resolution.unbuilt.get(&file);
            let from = node.definition.file.as_str();
            note(
                &mut out.notes,
                super::notes::left_out(&node.segment, from, unbuilt),
            );
            continue;
        }
        // One prototype per file, configuration and material declaration: occurrences whose
        // materials differ export in their own colors.
        let key = (
            file.clone(),
            node.configuration.digest(),
            node.material_declaration.clone(),
        );
        let prototype = match prototype_of.get(&key) {
            Some(p) => *p,
            None => {
                let (bodies, document_material, part_number, looks) = match node.definition.kind {
                    DefinitionKind::Part => {
                        let Some(document) = resolution.documents.get(&file) else {
                            let unbuilt = resolution.unbuilt.get(&file);
                            note(
                                &mut out.notes,
                                super::notes::left_out(&node.segment, &file, unbuilt),
                            );
                            continue;
                        };
                        let (result, kernel) =
                            regenerate_configured(&file, document, &node.configuration);
                        let name = node.configuration.name.as_ref().map(|n| n.as_str());
                        let text = files.get(&file).map(String::as_str);
                        if let Some(said) = super::notes::part_note(&file, text, name, &result) {
                            note(&mut out.notes, said);
                        }
                        let bodies = runmat_cad::display::model_bodies(&result)
                            .iter()
                            .filter_map(|(_, b)| kernel.tessellate(&b.handle, options).ok())
                            .collect();
                        let output = document.parts.first();
                        (
                            bodies,
                            output
                                .and_then(|o| o.material.as_ref())
                                .map(|m| m.0.clone()),
                            output.and_then(|o| o.part_number.clone()),
                            document.material_looks.clone(),
                        )
                    }
                    DefinitionKind::Circuit => {
                        let pose = crate::board_pose::pose_of(&node.configuration);
                        match crate::board_pose::posed_display(&file, files, pose) {
                            Ok(display) => {
                                (display_bodies(&display), None, None, Default::default())
                            }
                            Err(why) => {
                                note(
                                    &mut out.notes,
                                    format!("{} isn't written: {why}", node.segment),
                                );
                                continue;
                            }
                        }
                    }
                    _ => continue,
                };
                out.prototypes.push(MeshPrototype {
                    file: node.definition.file.0.clone(),
                    configuration: (node.configuration != ConfigKey::default())
                        .then(|| node.configuration.name.as_ref().map(|c| c.to_string()))
                        .flatten(),
                    // The occurrence's material (an override), else the part's own, in the
                    // color the file that names it declares.
                    appearance: match &node.material {
                        Some(_) => runmat_cad::appearance::declared_appearance(
                            resolved.material_look(node),
                        ),
                        None => runmat_cad::appearance::material_appearance(
                            document_material.as_deref(),
                            &looks,
                        ),
                    },
                    material: node
                        .material
                        .as_ref()
                        .map(|m| m.0.clone())
                        .or(document_material),
                    part_number: node.part_number.clone().or(part_number),
                    bodies,
                });
                let p = out.prototypes.len() - 1;
                prototype_of.insert(key, p);
                p
            }
        };
        let w = node.world;
        let mut world = [0.0f64; 12];
        for r in 0..3 {
            for c in 0..3 {
                world[r * 3 + c] = w.rotation[r][c];
            }
            world[9 + r] = w.translation[r];
        }
        out.occurrences.push(MeshOccurrence {
            path: resolved.path(id as u32),
            prototype,
            world,
        });
    }
    Ok(out)
}
