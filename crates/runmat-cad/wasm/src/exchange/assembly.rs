//! An assembly as exact STEP AP242: its tree as written, each part configuration one product,
//! each placed board a sub-assembly of the board's own products.

use super::board::{board_products, BoardStepOptions};
use super::{first_message, stem, Product};
use crate::configured::regenerate_configured;
use crate::kernel::DesignKernel;
use crate::runtime::{resolve_assembly_in, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::source::ConfigKey;
use runmat_cad::display::part_display;
use runmat_cad::regen::kernel::{
    ExchangeDocument, ExchangeFormat, ExchangeOccurrence, ExchangePart, TessellationOptions,
    Transform,
};
use std::collections::BTreeMap;

/// The STEP text, and what of the assembly isn't in it and why.
#[derive(Clone, Debug)]
pub struct AssemblyStep {
    pub step: Vec<u8>,
    pub notes: Vec<String>,
}

/// A board's products and the parts they are in the export.
struct Board {
    products: Vec<super::board::Product>,
    first: u32,
}

enum Item {
    Part(Box<Product>),
    Board(Board),
}

/// The assembly at `path` as exact STEP AP242 with its hierarchy, or `None` when the kernel
/// writes no STEP.
pub fn assembly_step(
    path: &str,
    text: &str,
    files: &Files,
) -> Result<Option<AssemblyStep>, String> {
    assembly_step_in(path, text, files, None, Some(&BoardStepOptions::default()))
}

/// [`assembly_step`] in the assembly's named configuration `configuration`. `boards` says what
/// a placed board is written with (its pose is the occurrence's own); `None` writes the parts
/// alone, for a study, which has no material for a board's solids.
pub fn assembly_step_in(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    boards: Option<&BoardStepOptions>,
) -> Result<Option<AssemblyStep>, String> {
    let resolution =
        resolve_assembly_in(path, text, files, configuration).map_err(|d| first_message(&d))?;
    let resolved = &resolution.resolved;
    let mut notes: Vec<String> = Vec::new();
    let mut items: Vec<Item> = Vec::new();
    let mut parts = 0u32;
    // (file, configuration) → the product and its first exported part's position.
    let mut by_key: BTreeMap<(String, String), (usize, u32)> = BTreeMap::new();
    // Node id → its occurrence's position in the export (the root has none).
    let mut placed: BTreeMap<u32, u32> = BTreeMap::new();
    // A sub-assembly or board (file, configuration) → the occurrence that defines its product.
    let mut assemblies: BTreeMap<(String, String), u32> = BTreeMap::new();
    // Boards that can't be written, with the reason, so each is tried once.
    let mut refused: BTreeMap<(String, String), String> = BTreeMap::new();
    let kernel = crate::kernel::make();
    let mut occurrences = Vec::new();
    for (id, node) in resolved.nodes.iter().enumerate() {
        let id = id as u32;
        let Some(parent) = node.parent else {
            continue;
        };
        if !runmat_cad::assembly::representation::exported(resolved, id) {
            continue;
        }
        if node.failed {
            notes.push(format!(
                "{} isn't written: {} doesn't resolve",
                node.segment,
                node.definition.file.as_str()
            ));
            continue;
        }
        let parent = match resolved.node(parent).parent {
            None => None,
            Some(_) => match placed.get(&parent) {
                Some(p) => Some(*p),
                // A parent left out (failed, or a sub-assembly used again, whose contents its
                // first use holds) leaves its subtree out.
                None => continue,
            },
        };
        let at = occurrences.len() as u32;
        let key = (node.source_key(), node.configuration.digest());
        let mut occurrence = ExchangeOccurrence {
            name: node.segment.to_string(),
            part: None,
            definition: None,
            same_as: None,
            parent,
            transform: node.local,
        };
        match (node.definition.kind, boards) {
            (DefinitionKind::Part, _) => {
                let (item, first) = match by_key.get(&key) {
                    Some(i) => *i,
                    None => {
                        let Some(document) = resolution.documents.get(&key.0) else {
                            notes.push(format!(
                                "{} isn't written: {} isn't open or in the workspace",
                                node.segment, key.0
                            ));
                            continue;
                        };
                        let (result, kernel) = regenerate_configured(document, &node.configuration);
                        let display =
                            part_display(&result, kernel.as_ref(), &TessellationOptions::default());
                        // A configuration with its own part number (the other hand) is
                        // its own product under that number.
                        let configured =
                            document.in_configuration(node.configuration.name.as_ref());
                        let own_number = node
                            .configuration
                            .name
                            .as_ref()
                            .and_then(|n| document.configuration(n))
                            .and_then(|c| c.part_number);
                        let name = match own_number {
                            _ if node.configuration == ConfigKey::default() => stem(&key.0),
                            Some(pn) if node.configuration.inputs.is_empty() => pn,
                            _ => format!("{} ({})", stem(&key.0), node.configuration.label()),
                        };
                        let product = Product::new(&name, configured, result, display, kernel);
                        let i = (items.len(), parts);
                        parts += product.groups.len() as u32;
                        items.push(Item::Part(Box::new(product)));
                        by_key.insert(key, i);
                        i
                    }
                };
                occurrence.part = Some(first);
                occurrences.push(occurrence);
                // A part with several outputs places each of its other products beside the first.
                if let Item::Part(product) = &items[item] {
                    for (k, g) in product.groups.iter().enumerate().skip(1) {
                        occurrences.push(ExchangeOccurrence {
                            name: format!("{} {}", node.segment, g.name),
                            part: Some(first + k as u32),
                            definition: None,
                            same_as: None,
                            parent,
                            transform: node.local,
                        });
                    }
                }
            }
            (DefinitionKind::Circuit, Some(options)) => {
                let pose = crate::board_pose::pose_of(&node.configuration);
                if let Some(first) = assemblies.get(&key) {
                    occurrence.definition = Some(board_name(&key.0, pose));
                    occurrence.same_as = Some(*first);
                    occurrences.push(occurrence);
                    continue;
                }
                let made = match refused.get(&key) {
                    Some(why) => Err(why.clone()),
                    None => {
                        let options = BoardStepOptions {
                            pose: pose.to_owned(),
                            ..options.clone()
                        };
                        board_products(kernel.as_ref(), &key.0, files, &options)
                    }
                };
                let made = match made {
                    Ok(made) => made,
                    Err(why) => {
                        notes.push(format!(
                            "{}: the board {} isn't written: {why}",
                            node.segment,
                            board_name(&key.0, pose)
                        ));
                        refused.insert(key, why);
                        continue;
                    }
                };
                let name = board_name(&key.0, pose);
                notes.extend(made.notes.iter().map(|n| format!("{name}: {n}")));
                if !options.copper {
                    notes.push(format!(
                        "{name}: its copper is left out; turn on Copper layers to write it"
                    ));
                }
                occurrence.definition = Some(name);
                occurrences.push(occurrence);
                assemblies.insert(key, at);
                for (k, p) in made.products.iter().enumerate() {
                    occurrences.push(ExchangeOccurrence {
                        name: p.name.clone(),
                        part: Some(parts + k as u32),
                        definition: None,
                        same_as: None,
                        parent: Some(at),
                        transform: Transform::IDENTITY,
                    });
                }
                let first = parts;
                parts += made.products.len() as u32;
                items.push(Item::Board(Board {
                    products: made.products,
                    first,
                }));
            }
            _ => {
                occurrence.definition = Some(stem(node.definition.file.as_str()));
                occurrence.same_as = assemblies.get(&key).copied();
                if occurrence.same_as.is_none() {
                    placed.insert(id, at);
                    assemblies.insert(key, at);
                }
                occurrences.push(occurrence);
            }
        }
    }
    let mut said = std::collections::BTreeSet::new();
    notes.retain(|n| said.insert(n.clone()));
    if items.is_empty() {
        if boards.is_none() {
            return Ok(None);
        }
        let why = notes.iter().map(|n| format!("; {n}")).collect::<String>();
        return Err(format!(
            "`{}` holds no part or board to write{why}",
            stem(path)
        ));
    }
    let mut written: Vec<ExchangePart> = Vec::new();
    for item in &items {
        match item {
            Item::Part(p) => written.extend(p.parts()),
            Item::Board(b) => {
                debug_assert_eq!(b.first as usize, written.len());
                written.extend(b.products.iter().map(super::board::Product::part));
            }
        }
    }
    let doc = ExchangeDocument {
        name: stem(path),
        parts: written,
        occurrences,
    };
    // OCCT keeps bodies in one process-wide store, so one kernel writes them all.
    let kernel: &dyn DesignKernel = kernel.as_ref();
    let step = kernel.export(&doc, ExchangeFormat::Ap242).ok();
    Ok(step.map(|step| AssemblyStep { step, notes }))
}

/// A board's product name: its file's, with the pose it is placed in.
fn board_name(file: &str, pose: &str) -> String {
    match pose {
        "" => stem(file),
        pose => format!("{} ({pose})", stem(file)),
    }
}
