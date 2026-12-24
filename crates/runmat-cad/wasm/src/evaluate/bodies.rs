//! The bodies an assembly check works on: where each occurrence's solids come from, and the
//! ones kept between calls.

use super::cache;
use crate::configured::regenerate_configured;
use crate::runtime::{AssemblyResolution, Files};
use runmat_cad::assembly::model::DefinitionKind;
use runmat_cad::assembly::resolve::ResolvedAssembly;
use runmat_cad::assembly::source::Aabb;
use runmat_cad::display::part_display;
use runmat_cad::regen::kernel::{TessellationOptions, Transform};
use std::collections::BTreeMap;
use std::rc::Rc;

/// Where an occurrence's body comes from: a part file in a configuration, or a circuit board.
pub(super) enum Source<'a> {
    Part(&'a runmat_cad::assembly::source::ConfigKey),
    /// In the pose of that name; empty for flat.
    Board(&'a str),
    /// An occurrence at the envelope representation: its box, in its own frame.
    Envelope(Aabb),
}

pub(super) struct Placement<'a> {
    pub path: String,
    pub item: String,
    pub file: String,
    pub source: Source<'a>,
    /// The body's content key: its file, what that file needs and its configuration. `None`
    /// when the file isn't among the files read; such a body is never cached.
    pub key: Option<u64>,
    pub world: Transform,
    pub bbox: Aabb,
    /// The occurrence is one of the changed ones (always true without a `changed` list).
    pub changed: bool,
    /// The occurrence node, or (for a space the assembly reserves) the declared envelope.
    pub at: At,
}

/// What a placement stands for: an occurrence, or a declared envelope (by its index in the
/// resolved tree's envelopes).
#[derive(Clone, Copy)]
pub(super) enum At {
    Node(u32),
    Declared(usize),
}

/// Regenerates occurrences' bodies, each once a check.
pub(super) struct Loader<'a> {
    resolution: &'a AssemblyResolution,
    files: &'a Files,
    /// Content key → the regenerated body and its box in the part's frame, kept between calls
    /// ([`kept`]), so a seating checks its neighbours without regenerating them each time.
    loaded: BTreeMap<String, Option<Rc<kept::Body>>>,
    /// Bodies left out as compressible fill.
    pub fill: usize,
    /// Occurrences left out because a gauge or bend table can't be read, each with the reason:
    /// their sizes are unknown.
    pub unread: Vec<(String, String)>,
}

impl<'a> Loader<'a> {
    pub fn new(resolution: &'a AssemblyResolution, files: &'a Files) -> Self {
        Loader {
            resolution,
            files,
            loaded: BTreeMap::new(),
            fill: 0,
            unread: Vec::new(),
        }
    }

    /// Why the size of the occurrence at `id` is unknown: a table that can't be read, of its part
    /// or (for an `envelope`, the box around everything in it) of a part under it.
    fn unread_table(&self, resolved: &ResolvedAssembly, id: u32, envelope: bool) -> Option<String> {
        let mut queue = vec![id];
        while let Some(id) = queue.pop() {
            let node = &resolved.nodes[id as usize];
            if envelope {
                queue.extend(&node.children);
            }
            let file = node.source_key();
            let document = self.resolution.documents.get(&file);
            let faults = document.map(|d| crate::runtime::table_faults(&file, d, self.files));
            if let Some(first) = faults.and_then(|f| f.into_iter().next()) {
                return Some(first);
            }
        }
        None
    }

    pub fn load(&mut self, p: &Placement, errors: &mut Vec<String>) -> Option<Rc<kept::Body>> {
        let slot = format!(
            "{}#{}",
            p.file,
            p.key.map_or_else(|| p.path.clone(), |k| k.to_string())
        );
        if let Some(entry) = self.loaded.get(&slot) {
            return entry.clone();
        }
        if let Some(kept) = p.key.and_then(|_| kept::get(&slot)) {
            self.fill += kept.fill;
            errors.extend(kept.problems.iter().cloned());
            self.loaded.insert(slot, Some(kept.clone()));
            return Some(kept);
        }
        let entry = match &p.source {
            Source::Envelope(b) => match envelope_body(b) {
                Ok(body) => Some(body),
                Err(e) => {
                    errors.push(format!(
                        "{}: its envelope doesn't make a solid: {e}",
                        p.path
                    ));
                    None
                }
            },
            Source::Board(pose) => {
                match crate::board_solid::board_body(&p.file, self.files, pose) {
                    Ok(board) => {
                        let problems: Vec<String> = board
                            .problems
                            .iter()
                            .map(|q| format!("{}: {q}", p.file))
                            .collect();
                        errors.extend(problems.iter().cloned());
                        let solids: Vec<kept::Solid> = board
                            .solids
                            .into_iter()
                            .map(|(handle, bbox, name)| kept::Solid { handle, bbox, name })
                            .collect();
                        Some(kept::Body {
                            kernel: board.kernel,
                            bbox: solids.iter().fold(Aabb::EMPTY, |b, s| b.union(&s.bbox)),
                            solids,
                            fill: 0,
                            problems,
                        })
                    }
                    Err(e) => {
                        errors.push(format!("{}: {e}", p.path));
                        None
                    }
                }
            }
            Source::Part(configuration) => {
                self.resolution.documents.get(&p.file).and_then(|document| {
                    let (result, kernel) = regenerate_configured(&p.file, document, configuration);
                    let display =
                        part_display(&result, kernel.as_ref(), &TessellationOptions::default());
                    // Every body of the part, less compressible fill (batts, loose fill).
                    let mut fill = std::collections::BTreeSet::new();
                    for (m, o) in document.materials.iter().zip(&result.materials) {
                        if runmat_cad::model::materials::is_compressible_fill(
                            &m.material.0,
                            &document.material_looks,
                        ) {
                            fill.extend(runmat_cad::appearance::assigned_bodies(&result, o));
                        }
                    }
                    let mut solids = Vec::new();
                    for d in display.bodies.iter().filter(|d| !d.flat_pattern) {
                        let index = d.index as usize;
                        if fill.contains(&index) {
                            continue;
                        }
                        let Some(handle) = result.state.bodies.get(index).map(|b| b.handle.clone())
                        else {
                            continue;
                        };
                        let mut bbox = Aabb::EMPTY;
                        for f in &d.faces {
                            for p in f.positions.chunks_exact(3) {
                                for (i, coordinate) in p.iter().enumerate() {
                                    bbox.min[i] = bbox.min[i].min(f64::from(*coordinate));
                                    bbox.max[i] = bbox.max[i].max(f64::from(*coordinate));
                                }
                            }
                        }
                        let name = d
                            .reference
                            .clone()
                            .unwrap_or_else(|| format!("body {index}"));
                        solids.push(kept::Solid { handle, bbox, name });
                    }
                    if solids.is_empty() {
                        return None;
                    }
                    let bbox = solids.iter().fold(Aabb::EMPTY, |b, s| b.union(&s.bbox));
                    Some(kept::Body {
                        kernel,
                        solids,
                        bbox,
                        fill: fill.len(),
                        problems: Vec::new(),
                    })
                })
            }
        };
        let entry = entry.map(|e| match p.key {
            Some(_) => kept::put(&slot, e),
            None => std::rc::Rc::new(e),
        });
        self.fill += entry.as_ref().map_or(0, |b| b.fill);
        self.loaded.insert(slot, entry.clone());
        entry
    }

    /// Every part and board occurrence `resolved` places.
    pub fn placements<'r>(
        &mut self,
        resolved: &'r ResolvedAssembly,
        is_changed: &dyn Fn(&str) -> bool,
        errors: &mut Vec<String>,
    ) -> Vec<Placement<'r>> {
        let mut placements = Vec::new();
        for (id, node) in resolved.nodes.iter().enumerate() {
            // An occurrence at the envelope representation checks as its box (a sub-assembly's
            // box stands in for everything under it).
            let envelope = runmat_cad::assembly::representation::is_envelope(resolved, id as u32);
            if node.reference
                || !envelope
                    && (node.parent.is_none() || node.failed || node.represented_by_ancestor)
            {
                continue;
            }
            if let Some(why) = self.unread_table(resolved, id as u32, envelope) {
                let path = resolved.path(id as u32);
                errors.push(format!("{path}: {why}"));
                self.unread.push((path, why));
                continue;
            }
            let file = node.source_key();
            let source = match node.definition.kind {
                _ if envelope => match runmat_cad::assembly::representation::envelope_box(
                    resolved,
                    &self.resolution.source,
                    id as u32,
                ) {
                    Some(b) => Source::Envelope(b),
                    None => continue,
                },
                DefinitionKind::Circuit => {
                    Source::Board(crate::board_pose::pose_of(&node.configuration))
                }
                DefinitionKind::Part => Source::Part(&node.configuration),
                _ => continue,
            };
            let key = match source {
                Source::Envelope(_) => None,
                _ => cache::content_key(&file, &node.configuration.digest(), self.files),
            };
            let occurrence_path = resolved.path(id as u32);
            let mut placement = Placement {
                changed: is_changed(&occurrence_path),
                path: occurrence_path,
                item: format!("occurrence:{}", node.uuid),
                file,
                source,
                key,
                world: node.world,
                bbox: Aabb {
                    min: [0.0; 3],
                    max: [0.0; 3],
                },
                at: At::Node(id as u32),
            };
            let local = match (&placement.source, key.and_then(cache::bbox)) {
                (Source::Envelope(b), _) => Some(*b),
                (_, Some(bbox)) => Some(bbox),
                (_, None) => {
                    let bbox = self.load(&placement, errors).map(|b| b.bbox);
                    if let (Some(k), Some(b)) = (key, bbox) {
                        cache::set_bbox(k, b);
                    }
                    bbox
                }
            };
            let Some(local) = local else { continue };
            placement.bbox = local.transformed(&node.world);
            placements.push(placement);
        }
        placements
    }
}

/// An occurrence of an assembly with its bodies where they are placed.
pub(crate) struct Placed {
    pub path: String,
    /// What selecting it selects.
    pub item: String,
    pub world: Transform,
    pub body: Rc<kept::Body>,
}

/// Every part and board occurrence of an assembly but `except`, with its bodies.
pub(crate) fn placed_bodies(
    resolution: &AssemblyResolution,
    files: &Files,
    except: &str,
) -> (Vec<Placed>, Vec<String>) {
    let mut errors = Vec::new();
    let mut loader = Loader::new(resolution, files);
    let all = loader.placements(&resolution.resolved, &|_| true, &mut errors);
    let mut out = Vec::new();
    for p in all.into_iter().filter(|p| p.path != except) {
        if let Some(body) = loader.load(&p, &mut errors) {
            out.push(Placed {
                path: p.path,
                item: p.item,
                world: p.world,
                body,
            });
        }
    }
    errors.dedup();
    (out, errors)
}

/// A box solid for an envelope: the box in its occurrence's frame, as one prism.
fn envelope_body(b: &Aabb) -> Result<kept::Body, String> {
    // A flat box (a sheet's envelope) still makes a solid.
    let (mut min, mut max) = (b.min, b.max);
    for k in 0..3 {
        if max[k] - min[k] < 1e-6 {
            min[k] -= 5e-7;
            max[k] += 5e-7;
        }
    }
    let ring = [
        (min[0], min[1]),
        (max[0], min[1]),
        (max[0], max[1]),
        (min[0], max[1]),
    ]
    .map(|(x, y)| (x * 1e3, y * 1e3));
    let kernel = crate::kernel::make();
    let handle = crate::board_solid::prism(
        kernel.as_ref(),
        vec![crate::board_solid::ring_loop(&ring, "envelope")],
        min[2],
        max[2],
        runmat_cad::regen::kernel::Combine::New,
        &[],
    )?;
    let bbox = Aabb { min, max };
    Ok(kept::Body {
        kernel,
        solids: vec![kept::Solid {
            handle,
            bbox,
            name: "envelope".into(),
        }],
        bbox,
        fill: 0,
        problems: Vec::new(),
    })
}

/// The regenerated bodies interference checks keep between calls on this thread, by content
/// key, each with the kernel that made it. A seating checks the neighbours of each part it
/// places, call after call (a curved shell, a board, the arms), and regenerating them is most
/// of a check's time. A check of a whole assembly holds every body at once anyway, so keeping
/// them costs no more than that peak; the least recently used go first once more are kept.
pub(crate) mod kept {
    use runmat_cad::assembly::source::Aabb;
    use runmat_cad::regen::kernel::BodyHandle;
    use std::cell::RefCell;
    use std::rc::Rc;

    /// One solid body of a part, with its box in the part's frame and its reference.
    pub struct Solid {
        pub handle: BodyHandle,
        pub bbox: Aabb,
        pub name: String,
    }

    pub struct Body {
        pub kernel: Box<dyn crate::kernel::DesignKernel>,
        /// Every solid body, less compressible fill.
        pub solids: Vec<Solid>,
        /// The box around `solids`, in the part's frame.
        pub bbox: Aabb,
        /// Bodies left out as compressible fill.
        pub fill: usize,
        /// What regenerating it reported (a board's), repeated on every check that uses it.
        pub problems: Vec<String>,
    }

    /// Bodies kept: about two assemblies the size of the camera drone (63 parts).
    const KEPT: usize = 160;

    thread_local! {
        static KEPT_BODIES: RefCell<Vec<(String, Rc<Body>)>> = const { RefCell::new(Vec::new()) };
    }

    pub fn get(slot: &str) -> Option<Rc<Body>> {
        KEPT_BODIES.with(|k| {
            let mut k = k.borrow_mut();
            let at = k.iter().position(|(s, _)| s == slot)?;
            let entry = k.remove(at);
            let body = entry.1.clone();
            k.push(entry);
            Some(body)
        })
    }

    pub fn put(slot: &str, body: Body) -> Rc<Body> {
        let body = Rc::new(body);
        KEPT_BODIES.with(|k| {
            let mut k = k.borrow_mut();
            k.retain(|(s, _)| s != slot);
            if k.len() >= KEPT {
                k.remove(0);
            }
            k.push((slot.to_owned(), body.clone()));
        });
        body
    }
}
