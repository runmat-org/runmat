//! Interference and clearance between an assembly's placed parts, on their exact bodies.
//!
//! Every part occurrence is regenerated in its own configuration (once per file and
//! configuration) and placed at its world transform. Pairs whose world boxes overlap go to the
//! kernel's proximity query, which reports the volume of their common material. A circuit
//! board occurrence is checked as its exact solid ([`crate::board_solid`]): the outline at the
//! board's thickness with its component bodies.
//!
//! A check can be limited to the pairs a change touches ([`assembly_clearance_of`]), and keeps its
//! bodies' boxes and pair answers between calls, so rounds of a change stay quick.

mod bodies;

use crate::runtime::{resolve_assembly_in, Files};
use bodies::{kept, At, Loader, Placement, Source};
pub(crate) use bodies::{placed_bodies, Placed as PlacedBody};
use runmat_cad::assembly::source::Aabb;
use runmat_cad::regen::kernel::{Placed, Transform};
use serde::Serialize;

/// Two occurrences that share material, by their paths in the assembly.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Overlap {
    pub a: String,
    pub b: String,
    /// What selecting each selects (`occurrence:<uuid>`, as the Outline and canvas name them).
    pub items: [String; 2],
    /// The common volume (m^3), summed over every pair of their bodies that overlap.
    pub volume: f64,
    /// The first pair of bodies found overlapping, by reference (`feature.studs.body(3)`), when
    /// the parts have several bodies.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bodies: Option<[String; 2]>,
}

/// Two occurrences closer than the asked clearance without sharing material.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Near {
    pub a: String,
    pub b: String,
    /// What selecting each selects (`occurrence:<uuid>`).
    pub items: [String; 2],
    /// The gap between their exact bodies (m).
    pub distance: f64,
    /// The pair of bodies closest to each other, by reference, when the parts have several.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bodies: Option<[String; 2]>,
}

/// An occurrence as a report names it, with which of its bodies was found when the pair has
/// several: `camera (stiffener:backing)`.
pub(crate) fn named(path: &str, bodies: &Option<[String; 2]>, side: usize) -> String {
    match bodies {
        Some(b) => format!("{path} ({})", b[side]),
        None => path.to_owned(),
    }
}

/// The result of [`assembly_interference`] and [`assembly_clearance`].
#[derive(Clone, Debug, Default, Serialize)]
pub struct Interference {
    /// Part and board occurrences checked.
    pub parts: usize,
    /// Pairs whose boxes overlapped and went to the exact query.
    pub candidates: usize,
    pub overlaps: Vec<Overlap>,
    /// Pairs closer than the clearance asked for (none for an interference check).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub near: Vec<Near>,
    /// The clearance checked (m); zero for an interference check.
    pub clearance: f64,
    /// Pairs the kernel could not answer, with its message.
    pub errors: Vec<String>,
    /// Part occurrences whose gauge or bend table can't be read, each with the reason. Their
    /// sizes are unknown, so none of their pairs is checked; `errors` names them too.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub unread: Vec<(String, String)>,
    /// Bodies left out because their material is compressible fill (batt or loose-fill
    /// insulation), which a run through the cavity displaces.
    #[serde(default, skip_serializing_if = "is_zero")]
    pub fill_bodies: usize,
    /// The occurrences whose pairs were checked, when the check was limited to a change's
    /// occurrences; empty when every pair was.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub changed: Vec<String>,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// Overlaps smaller than this are treated as contact (m^3; 1e-3 mm^3).
pub(crate) const CONTACT_VOLUME: f64 = 1e-12;

/// The overlapping part pairs of the assembly `path` in its named configuration `configuration`
/// (the default when `None`).
pub fn assembly_interference(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
) -> Result<Interference, String> {
    assembly_clearance(path, text, files, configuration, 0.0)
}

/// [`assembly_interference`], and also the pairs whose exact bodies come closer than
/// `clearance` (m) without overlapping: boxes within the clearance go to the kernel's
/// proximity query.
pub fn assembly_clearance(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    clearance: f64,
) -> Result<Interference, String> {
    assembly_clearance_of(path, text, files, configuration, clearance, None)
}

/// [`assembly_clearance`] over the pairs that involve one of the `changed` occurrences (paths
/// in the assembly; a sub-assembly's path takes in its parts), when given: a change's new and
/// moved parts against their neighbours. Pairs between occurrences the change didn't touch keep
/// whatever overlaps the assembly already had, and aren't checked.
///
/// Bodies and pair answers are kept between calls (this thread, by content: the part file's
/// text, what it needs, its configuration and its world placement), so a second check after a
/// small change regenerates only the parts it changed and queries only their pairs.
pub fn assembly_clearance_of(
    path: &str,
    text: &str,
    files: &Files,
    configuration: Option<&str>,
    clearance: f64,
    changed: Option<&[String]>,
) -> Result<Interference, String> {
    let resolution = resolve_assembly_in(path, text, files, configuration)
        .map_err(|d| d.first().map(|d| d.message.clone()).unwrap_or_default())?;
    clearance_in(&resolution, &resolution.resolved, files, clearance, changed)
}

/// [`assembly_clearance_of`] on an assembly already resolved, with its occurrences where
/// `resolved` places them (the resolution's own tree, or a motion study's frame of it).
pub fn clearance_in(
    resolution: &crate::runtime::AssemblyResolution,
    resolved: &runmat_cad::assembly::resolve::ResolvedAssembly,
    files: &Files,
    clearance: f64,
    changed: Option<&[String]>,
) -> Result<Interference, String> {
    let is_changed = |p: &str| {
        changed.is_none_or(|c| c.iter().any(|n| p == n || p.starts_with(&format!("{n}/"))))
    };
    let mut errors = Vec::new();
    let mut loader = Loader::new(resolution, files);
    let mut placements = loader.placements(resolved, &is_changed, &mut errors);
    // The spaces the top assembly reserves: a component inside one it doesn't admit interferes.
    for (i, e) in resolved.envelopes.iter().enumerate() {
        if e.declared_by != 0 {
            continue;
        }
        let path = format!("envelope.{}", e.name);
        placements.push(Placement {
            changed: is_changed(&path),
            item: format!("envelope:{}", e.name),
            path,
            file: String::new(),
            source: Source::Envelope(e.world),
            key: None,
            world: Transform::IDENTITY,
            bbox: e.world,
            at: At::Declared(i),
        });
    }
    if let Some(names) = changed {
        if let Some(missing) = names.iter().find(|n| {
            let unread = loader.unread.iter().map(|(path, _)| path);
            !(placements.iter().map(|p| &p.path).chain(unread))
                .any(|p| p == *n || p.starts_with(&format!("{n}/")))
        }) {
            return Err(format!(
                "no part occurrence of the assembly is at `{missing}`"
            ));
        }
    }
    let mut out = Interference {
        parts: placements
            .iter()
            .filter(|p| matches!(p.at, At::Node(_)))
            .count(),
        clearance,
        errors,
        changed: changed.map(<[String]>::to_vec).unwrap_or_default(),
        ..Default::default()
    };
    let admitted = |a: &Placement, b: &Placement| match (a.at, b.at) {
        (At::Declared(_), At::Declared(_)) => true,
        (At::Declared(e), At::Node(n)) | (At::Node(n), At::Declared(e)) => {
            runmat_cad::assembly::interference::envelope_admits(resolved, &resolved.envelopes[e], n)
        }
        (At::Node(_), At::Node(_)) => false,
    };
    for (i, a) in placements.iter().enumerate() {
        for b in &placements[i + 1..] {
            if admitted(a, b) {
                continue;
            }
            if !(a.changed || b.changed)
                || grown(&a.bbox, clearance).intersection(&b.bbox).is_empty()
            {
                continue;
            }
            out.candidates += 1;
            let pair = cache::pair_key(a.key, &a.world, b.key, &b.world, clearance);
            let found = match pair.and_then(cache::pair) {
                Some(found) => Ok(found),
                None => {
                    let pair_bodies = loader
                        .load(a, &mut out.errors)
                        .zip(loader.load(b, &mut out.errors));
                    match pair_bodies {
                        Some((body_a, body_b)) => body_pairs(&body_a, a, &body_b, b, clearance),
                        None => continue,
                    }
                }
            };
            match found {
                Ok(p) => {
                    if let Some(k) = pair {
                        cache::set_pair(k, p);
                    }
                    let mut named = |pair: Option<(u32, u32)>| {
                        let (i, j) = pair?;
                        let (ba, bb) = loader
                            .load(a, &mut out.errors)
                            .zip(loader.load(b, &mut out.errors))?;
                        let (sa, sb) = (ba.solids.get(i as usize)?, bb.solids.get(j as usize)?);
                        (ba.solids.len() > 1 || bb.solids.len() > 1)
                            .then(|| [sa.name.clone(), sb.name.clone()])
                    };
                    if p.volume > CONTACT_VOLUME {
                        let bodies = named(p.first);
                        out.overlaps.push(Overlap {
                            a: a.path.clone(),
                            b: b.path.clone(),
                            items: [a.item.clone(), b.item.clone()],
                            volume: p.volume,
                            bodies,
                        });
                    } else if clearance > 0.0 && p.distance < clearance {
                        let bodies = named(p.nearest);
                        out.near.push(Near {
                            a: a.path.clone(),
                            b: b.path.clone(),
                            items: [a.item.clone(), b.item.clone()],
                            distance: p.distance,
                            bodies,
                        });
                    }
                }
                Err(e) => out.errors.push(format!("{} / {}: {e}", a.path, b.path)),
            }
        }
    }
    out.fill_bodies = loader.fill;
    out.unread = loader.unread;
    Ok(out)
}

/// The content key of part `file` in configuration `digest` ([`assembly_clearance_of`]'s cache).
pub fn content_key(file: &str, digest: &str, files: &Files) -> Option<u64> {
    cache::content_key(file, digest, files)
}

/// The part-frame box an interference check found for the body with content `key`.
pub fn cached_bbox(key: u64) -> Option<Aabb> {
    cache::bbox(key)
}

/// What interference checks keep between calls on this thread, by content.
mod cache {
    use super::{Aabb, Files, Transform};
    use std::cell::RefCell;
    use std::collections::{BTreeSet, HashMap};
    use std::hash::{Hash, Hasher};

    /// A pair's answer from the kernel's proximity query.
    #[derive(Clone, Copy, Debug)]
    pub struct Found {
        pub volume: f64,
        pub distance: f64,
        /// The first overlapping pair of bodies, as indexes into each part's solids.
        pub first: Option<(u32, u32)>,
        /// The pair of bodies closest to each other.
        pub nearest: Option<(u32, u32)>,
    }

    /// Entries kept before the cache starts over (a pair answer is a few dozen bytes).
    const MAX_ENTRIES: usize = 50_000;

    #[derive(Default)]
    struct Cache {
        boxes: HashMap<u64, Aabb>,
        pairs: HashMap<u64, Found>,
    }

    thread_local! {
        static CACHE: RefCell<Cache> = RefCell::new(Cache::default());
    }

    /// The key of `file` in configuration `digest`: its text and, in turn, the texts of the files
    /// it needs. `None` when `file` isn't among `files`.
    pub fn content_key(file: &str, digest: &str, files: &Files) -> Option<u64> {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        digest.hash(&mut hasher);
        let mut seen = BTreeSet::new();
        let mut queue = vec![file.to_owned()];
        while let Some(next) = queue.pop() {
            if !seen.insert(next.clone()) {
                continue;
            }
            let Some(text) = files.get(&next) else {
                if next == file {
                    return None;
                }
                // A folder it can name designs or functions in: every file under it.
                let prefix = format!("{}/", next.trim_end_matches('/'));
                for (path, text) in files
                    .range(prefix.clone()..)
                    .take_while(|(p, _)| p.starts_with(&prefix))
                {
                    (path, text).hash(&mut hasher);
                }
                continue;
            };
            (&next, text).hash(&mut hasher);
            queue.extend(crate::runtime::dependencies(&next, text));
        }
        Some(hasher.finish())
    }

    fn placed(hasher: &mut impl Hasher, key: u64, world: &Transform) {
        key.hash(hasher);
        for v in world
            .rotation
            .iter()
            .flatten()
            .chain(world.translation.iter())
        {
            v.to_bits().hash(hasher);
        }
    }

    /// The key of a pair at its placements and clearance (order-independent).
    pub fn pair_key(
        a: Option<u64>,
        wa: &Transform,
        b: Option<u64>,
        wb: &Transform,
        clearance: f64,
    ) -> Option<u64> {
        let (a, b) = (a?, b?);
        let mut ha = std::collections::hash_map::DefaultHasher::new();
        placed(&mut ha, a, wa);
        let mut hb = std::collections::hash_map::DefaultHasher::new();
        placed(&mut hb, b, wb);
        let (x, y) = (ha.finish(), hb.finish());
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (x.min(y), x.max(y), clearance.to_bits()).hash(&mut hasher);
        Some(hasher.finish())
    }

    fn with<T>(f: impl FnOnce(&mut Cache) -> T) -> T {
        CACHE.with(|c| {
            let mut c = c.borrow_mut();
            if c.boxes.len() + c.pairs.len() > MAX_ENTRIES {
                *c = Cache::default();
            }
            f(&mut c)
        })
    }

    pub fn bbox(key: u64) -> Option<Aabb> {
        with(|c| c.boxes.get(&key).copied())
    }
    pub fn set_bbox(key: u64, bbox: Aabb) {
        with(|c| c.boxes.insert(key, bbox));
    }
    pub fn pair(key: u64) -> Option<Found> {
        with(|c| c.pairs.get(&key).copied())
    }
    pub fn set_pair(key: u64, found: Found) {
        with(|c| c.pairs.insert(key, found));
    }
}

/// Every pair of solids of `body_a` (placed as `a`) and `body_b` (as `b`) whose boxes come
/// within `clearance`, through the kernel: the summed common volume, the least distance, and
/// the first pair that overlaps.
fn body_pairs(
    body_a: &kept::Body,
    a: &Placement,
    body_b: &kept::Body,
    b: &Placement,
    clearance: f64,
) -> Result<cache::Found, String> {
    let world_b: Vec<Aabb> = body_b
        .solids
        .iter()
        .map(|s| s.bbox.transformed(&b.world))
        .collect();
    let mut found = cache::Found {
        volume: 0.0,
        distance: f64::INFINITY,
        first: None,
        nearest: None,
    };
    for (i, sa) in body_a.solids.iter().enumerate() {
        let box_a = grown(&sa.bbox.transformed(&a.world), clearance);
        if box_a.intersection(&b.bbox).is_empty() {
            continue;
        }
        for (j, sb) in body_b.solids.iter().enumerate() {
            if box_a.intersection(&world_b[j]).is_empty() {
                continue;
            }
            let p = body_a
                .kernel
                .proximity(
                    &Placed {
                        body: &sa.handle,
                        transform: a.world,
                    },
                    &Placed {
                        body: &sb.handle,
                        transform: b.world,
                    },
                )
                .map_err(|e| format!("{e:?}"))?;
            found.volume += p.common_volume;
            if p.distance < found.distance {
                found.distance = p.distance;
                found.nearest = Some((i as u32, j as u32));
            }
            if p.common_volume > CONTACT_VOLUME && found.first.is_none() {
                found.first = Some((i as u32, j as u32));
            }
        }
    }
    Ok(found)
}

/// A box grown by `by` on every side.
fn grown(b: &Aabb, by: f64) -> Aabb {
    Aabb {
        min: b.min.map(|v| v - by),
        max: b.max.map(|v| v + by),
    }
}
