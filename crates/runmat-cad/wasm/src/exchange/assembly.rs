//! An assembly as exact STEP AP242: its tree as written, each part configuration one product,
//! each placed board a sub-assembly of the board's own products.

use super::board::{board_products, BoardStepOptions};
use super::{file_name, first_message, regeneration_error, stem, unread_table, Product};
use crate::configured::regenerate_configured;
use crate::kernel::DesignKernel;
use crate::runtime::{parse_part_in_files, resolve_assembly_in, Files};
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

/// The most parts a study's refusal names; it counts the rest.
const REFUSED_PARTS_NAMED: usize = 5;

/// The parts and sub-assemblies a study can't take, each once with the instances that place it.
/// An export writes the rest and says so in its notes; a study of the rest would be a study of
/// another product, so it stops.
#[derive(Default)]
struct StudyRefusals(Vec<(String, Vec<String>, String)>);

impl StudyRefusals {
    /// Adds `instance` to the refusal of `key`, when it has one.
    fn joined(&mut self, key: &str, instance: &str) -> bool {
        let Some((_, instances, _)) = self.0.iter_mut().find(|(k, ..)| k == key) else {
            return false;
        };
        instances.push(instance.to_owned());
        true
    }

    fn add(&mut self, key: String, instance: &str, why: String) {
        if !self.joined(&key, instance) {
            self.0.push((key, vec![instance.to_owned()], why));
        }
    }

    fn message(&self) -> Option<String> {
        if self.0.is_empty() {
            return None;
        }
        let named = self.0.iter().take(REFUSED_PARTS_NAMED);
        let mut out: Vec<String> = named
            .map(|(_, instances, why)| match &instances[..] {
                [one] => format!("`{one}`: {why}"),
                [one, two] => format!("`{one}` and `{two}`: {why}"),
                all => format!("`{}` and {} more: {why}", all[0], all.len() - 1),
            })
            .collect();
        if let Some(more) = self.0.len().checked_sub(REFUSED_PARTS_NAMED + 1) {
            out.push(match more {
                0 => "1 more part has an error".to_owned(),
                n => format!("{} more parts have errors", n + 1),
            });
        }
        Some(out.join("; "))
    }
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
/// alone, for a study, which has no material for a board's solids. A study also refuses an
/// assembly when a part it would hold reports an error, or a part or sub-assembly can't be read.
pub fn assembly_step_in(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    boards: Option<&BoardStepOptions>,
) -> Result<Option<AssemblyStep>, String> {
    let resolution =
        resolve_assembly_in(path, text, files, configuration).map_err(|d| first_message(&d))?;
    if boards.is_some() {
        super::notes::assembly_tables_read(&resolution, files)?;
    }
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
    let mut study_refusals = StudyRefusals::default();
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
        if node.failed && boards.is_none() {
            // A study leaves boards out, so one that can't be read changes nothing in it.
            if node.definition.kind != DefinitionKind::Circuit {
                let key = node.source_key();
                let why = match resolution.unbuilt.get(&key) {
                    Some(reason) => reason.clone(),
                    None => unread(&key, files),
                };
                study_refusals.add(key, &resolved.path(id), why);
            }
            continue;
        }
        if node.failed {
            let file = node.definition.file.as_str();
            let unbuilt = resolution.unbuilt.get(&node.source_key());
            notes.push(super::notes::left_out(&node.segment, file, unbuilt));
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
                        let named = format!("{} {}", key.0, key.1);
                        let instance = resolved.path(id);
                        if study_refusals.joined(&named, &instance) {
                            continue;
                        }
                        let Some(document) = resolution.documents.get(&key.0) else {
                            if boards.is_none() {
                                let why = format!("`{}` can't be read", file_name(&key.0));
                                study_refusals.add(named, &instance, why);
                                continue;
                            }
                            notes.push(format!(
                                "{} isn't written: {} isn't open or in the workspace",
                                node.segment, key.0
                            ));
                            continue;
                        };
                        let (mut result, kernel) =
                            regenerate_configured(&key.0, document, &node.configuration);
                        if boards.is_none() {
                            // A released revision's text isn't the file's, so it gives no line.
                            let text = files.get(&key.0).map(String::as_str);
                            if let Some(text) = text {
                                if result.diagnostics.errors().next().is_some() {
                                    let parsed = parse_part_in_files(&key.0, text, files);
                                    result.diagnostics.attach_spans(&parsed.spans);
                                }
                            }
                            let refusal = regeneration_error(&key.0, text, &result)
                                .or_else(|| unread_table(&key.0, document, files));
                            if let Some(why) = refusal {
                                study_refusals.add(named, &instance, why);
                                continue;
                            }
                        } else {
                            notes.extend(super::notes::part_note(
                                &key.0,
                                files.get(&key.0).map(String::as_str),
                                node.configuration.name.as_ref().map(|n| n.as_str()),
                                &result,
                            ));
                        }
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
    if let Some(message) = study_refusals.message() {
        return Err(message);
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

/// Why the design at `path` can't be read: for a sub-assembly, its own first error.
fn unread(path: &str, files: &Files) -> String {
    let reason = files
        .get(path)
        .filter(|_| path.ends_with(".assembly"))
        .and_then(|text| resolve_assembly_in(path, text, files, None).err())
        .map(|d| format!(": {}", first_message(&d)))
        .unwrap_or_default();
    format!("`{}` can't be read{reason}", file_name(path))
}

/// A board's product name: its file's, with the pose it is placed in.
fn board_name(file: &str, pose: &str) -> String {
    match pose {
        "" => stem(file),
        pose => format!("{} ({pose})", stem(file)),
    }
}
