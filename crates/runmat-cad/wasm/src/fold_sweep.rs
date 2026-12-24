//! A flex board folded from flat to a pose, watched for contact all the way.
//!
//! The rigid parts of the board are made once and moved; the bent strips are made again for each
//! moment. Between two moments no point of the board moves farther than the clear gap measured
//! at the first, so a contact can't fall between them, except that a moment never advances by
//! less than [`TRAVEL`]. Pieces that touch on the flat board are parts of one laminate: they are
//! watched for overlap alone, at moments at most [`TURN`] apart.

use crate::board_solid::{piece_body, piece_box};
use crate::evaluate::{PlacedBody, CONTACT_VOLUME};
use crate::kernel::DesignKernel;
use runmat_cad::assembly::source::Aabb;
use runmat_cad::regen::kernel::{BodyHandle, Placed, Transform};
use runmat_circuit::board3d::FoldMotion;
use runmat_circuit::flex::pose::Place;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

/// The least a moment advances, as travel of the farthest point of the board (m).
const TRAVEL: f64 = 0.5e-3;

/// The most the bends of a step turn from one moment to the next (degrees).
const TURN: f64 = 3.0;

/// Pieces closer than this on the flat board touch (m).
const TOUCH: f64 = 1e-6;

/// The first moment of a contact is found to this share of a step.
const ONSET: f64 = 1e-3;

/// One thing a contact is between.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Body {
    /// `stiffener:backing`, `board at J1`, `board in bend lift`, or a component of the assembly.
    pub label: String,
    /// What selecting it selects.
    pub item: String,
}

/// Two things that share material during the motion.
#[derive(Clone, Debug)]
pub(crate) struct Contact {
    pub a: Body,
    pub b: Body,
    /// When it starts and the last moment it was seen, in folding steps from flat.
    pub from: f64,
    pub to: f64,
    /// The most material shared (m³).
    pub volume: f64,
}

/// The closest two things come without touching.
#[derive(Clone, Debug)]
pub(crate) struct Closest {
    pub a: Body,
    pub b: Body,
    pub at: f64,
    pub distance: f64,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Sweep {
    pub contacts: Vec<Contact>,
    /// Overlaps the flat board already has, which folding didn't cause.
    pub before: Vec<(Body, Body)>,
    /// Pairs that come closer than the clearance asked for without touching.
    pub near: Vec<Closest>,
    /// The closest pair of all, clearance or not.
    pub closest: Option<Closest>,
    pub moments: usize,
    pub problems: Vec<String>,
}

/// A piece of the board at one moment, or a component of the assembly.
struct Piece {
    body: Body,
    /// `None` for what isn't on the board.
    place: Option<Place>,
    handle: Rc<BodyHandle>,
    world: Transform,
    bbox: Aabb,
}

impl Piece {
    fn placed(&self) -> Placed<'_> {
        Placed {
            body: &self.handle,
            transform: self.world,
        }
    }
}

type Key = (Body, Option<Place>, Body, Option<Place>);

fn key(a: &Piece, b: &Piece) -> Key {
    // What is on the board comes before what isn't.
    let rank = |p: &Piece| (p.place.is_none(), p.body.clone(), p.place);
    let (a, b) = if rank(a) <= rank(b) { (a, b) } else { (b, a) };
    (a.body.clone(), a.place, b.body.clone(), b.place)
}

/// The gap between two boxes; zero when they meet.
fn gap(a: &Aabb, b: &Aabb) -> f64 {
    (0..3)
        .map(|k| (b.min[k] - a.max[k]).max(a.min[k] - b.max[k]).max(0.0))
        .map(|d| d * d)
        .sum::<f64>()
        .sqrt()
}

/// What one moment holds.
#[derive(Default)]
struct Moment {
    overlaps: BTreeMap<Key, f64>,
    /// Pairs that touch, overlapping or not.
    touching: BTreeSet<Key>,
    /// The closest pair that doesn't touch.
    nearest: Option<(Key, f64)>,
    /// Pairs apart by less than the clearance.
    near: BTreeMap<Key, f64>,
}

struct Watch<'a> {
    kernel: Box<dyn DesignKernel>,
    motion: &'a FoldMotion<'a>,
    /// Where the assembly puts the board.
    world: Transform,
    /// The rigid parts' pieces, on the flat board.
    rigid: Vec<Piece>,
    others: Vec<Piece>,
    /// Pairs that touch on the flat board.
    joined: BTreeSet<Key>,
    clearance: f64,
}

impl Watch<'_> {
    fn body(&self, reference: &str, place: Place) -> Body {
        let name = self.motion.name(place);
        let label = match (reference, place) {
            ("board", Place::Strip { .. }) => format!("board in {name}"),
            ("board", _) => format!("board at {name}"),
            _ => {
                return Body {
                    label: reference.to_owned(),
                    item: reference.to_owned(),
                }
            }
        };
        Body {
            label,
            item: self.motion.item(place),
        }
    }

    fn pieces(&self, at: f64) -> Result<Vec<Piece>, String> {
        let frame = self.motion.frame(at)?;
        let mut out = Vec::new();
        for p in &self.rigid {
            let Some(Place::Island(k)) = p.place else {
                continue;
            };
            let (r, t) = frame.islands[k];
            let world = self.world.compose(&Transform {
                rotation: r,
                translation: t.map(|v| v * 1e-3),
            });
            out.push(Piece {
                body: p.body.clone(),
                place: p.place,
                handle: p.handle.clone(),
                bbox: p.bbox.transformed(&world),
                world,
            });
        }
        for p in &frame.bent {
            let handle = piece_body(self.kernel.as_ref(), p)?;
            out.push(Piece {
                body: self.body(&p.reference, p.place),
                place: Some(p.place),
                handle: Rc::new(handle),
                world: self.world,
                bbox: piece_box(p).transformed(&self.world),
            });
        }
        Ok(out)
    }

    fn moment(&self, at: f64, only: Option<&Key>) -> Result<Moment, String> {
        let pieces = self.pieces(at)?;
        let mut pairs = Vec::new();
        let fixed = self.motion.still().map(Place::Island);
        for (i, a) in pieces.iter().enumerate() {
            let rest = pieces[i + 1..].iter().chain(&self.others);
            for b in rest.filter(|b| a.place != b.place) {
                // The part that stays still never moves against the rest of the assembly.
                if b.place.is_none() && a.place == fixed {
                    continue;
                }
                let k = key(a, b);
                if only.is_none_or(|o| *o == k) {
                    pairs.push((gap(&a.bbox, &b.bbox), k, a, b));
                }
            }
        }
        pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut out = Moment::default();
        for (least, k, a, b) in pairs {
            let nearest = out.nearest.as_ref().map_or(f64::INFINITY, |n| n.1);
            if least > TOUCH && (least >= nearest.max(self.clearance) || self.joined.contains(&k)) {
                continue;
            }
            let (pa, pb) = (a.placed(), b.placed());
            let found = self
                .kernel
                .proximity(&pa, &pb)
                .map_err(|e| format!("{} / {}: {e:?}", a.body.label, b.body.label))?;
            if found.common_volume > CONTACT_VOLUME {
                *out.overlaps.entry(k.clone()).or_default() += found.common_volume;
            }
            if found.distance <= TOUCH || found.common_volume > CONTACT_VOLUME {
                out.touching.insert(k);
            } else if !self.joined.contains(&k) {
                if found.distance < self.clearance {
                    let d = out.near.entry(k.clone()).or_insert(f64::INFINITY);
                    *d = d.min(found.distance);
                }
                if found.distance < nearest {
                    out.nearest = Some((k, found.distance));
                }
            }
        }
        Ok(out)
    }
}

/// Folds the board from flat to the motion's pose where `world` puts it, among `others`.
pub(crate) fn sweep(
    motion: &FoldMotion,
    world: Transform,
    others: &[PlacedBody],
    clearance: f64,
) -> Result<Sweep, String> {
    let mut watch = Watch {
        kernel: crate::kernel::make(),
        motion,
        world,
        rigid: Vec::new(),
        others: Vec::new(),
        joined: BTreeSet::new(),
        clearance,
    };
    let mut out = Sweep::default();
    for p in motion.rigid() {
        let body = watch.body(&p.reference, p.place);
        match piece_body(watch.kernel.as_ref(), &p) {
            Ok(handle) => {
                let piece = Piece {
                    body,
                    place: Some(p.place),
                    handle: Rc::new(handle),
                    world: Transform::IDENTITY,
                    bbox: piece_box(&p),
                };
                watch.rigid.push(piece);
            }
            Err(e) => out.problems.push(format!(
                "{}: it makes no solid ({e}); not checked",
                body.label
            )),
        }
    }
    for o in others {
        for s in &o.body.solids {
            let label = match o.body.solids.len() {
                1 => o.path.clone(),
                _ => format!("{} ({})", o.path, s.name),
            };
            watch.others.push(Piece {
                body: Body {
                    label,
                    item: o.item.clone(),
                },
                place: None,
                handle: Rc::new(s.handle.clone()),
                world: o.world,
                bbox: s.bbox.transformed(&o.world),
            });
        }
    }
    // The tallest thing on the board adds its height to how far it swings.
    let tall = watch
        .rigid
        .iter()
        .flat_map(|p| [p.bbox.min[2].abs(), p.bbox.max[2].abs()])
        .fold(0.0, f64::max);
    let reach = motion.reach() * 1e-3 + tall;

    let start = watch.moment(0.0, None)?;
    out.moments = 1;
    let own = |k: &Key| k.1.is_some() && k.3.is_some();
    watch.joined = start.touching.iter().filter(|k| own(k)).cloned().collect();
    let before: BTreeSet<Key> = start.overlaps.keys().cloned().collect();
    out.before = before.iter().map(|k| (k.0.clone(), k.2.clone())).collect();
    let mut contacts: BTreeMap<Key, Contact> = BTreeMap::new();
    let mut near: BTreeMap<(Body, Body), Closest> = BTreeMap::new();
    let mut gap = start.nearest.as_ref().map_or(f64::INFINITY, |n| n.1);
    note_closest(&mut out.closest, &start, 0.0);
    for (step, turn) in motion.turns.iter().enumerate() {
        let radians: f64 = turn.bends.iter().map(|(_, a)| a.abs().to_radians()).sum();
        let most = turn.bends.iter().map(|(_, a)| a.abs()).fold(0.0, f64::max);
        if most == 0.0 {
            continue;
        }
        let travel = reach * radians;
        let mut part = 0.0;
        while part < 1.0 {
            let free = (gap - clearance).max(TRAVEL) / travel;
            let next = (part + free.min(TURN / most)).min(1.0);
            let at = step as f64 + next;
            let now = watch.moment(at, None)?;
            out.moments += 1;
            for (k, volume) in &now.overlaps {
                if before.contains(k) {
                    continue;
                }
                if let Some(c) = contacts.get_mut(k) {
                    c.to = at;
                    c.volume = c.volume.max(*volume);
                    continue;
                }
                // Halve the last advance down to the moment they meet.
                let (mut clear, mut met) = (part, next);
                while met - clear > ONSET {
                    let mid = (clear + met) / 2.0;
                    let there = watch.moment(step as f64 + mid, Some(k))?;
                    out.moments += 1;
                    if there.overlaps.is_empty() {
                        clear = mid;
                    } else {
                        met = mid;
                    }
                }
                contacts.insert(
                    k.clone(),
                    Contact {
                        a: k.0.clone(),
                        b: k.2.clone(),
                        from: step as f64 + met,
                        to: at,
                        volume: *volume,
                    },
                );
            }
            for (k, distance) in &now.near {
                let c = Closest {
                    a: k.0.clone(),
                    b: k.2.clone(),
                    at,
                    distance: *distance,
                };
                near.entry((c.a.clone(), c.b.clone()))
                    .and_modify(|n| {
                        if c.distance < n.distance {
                            *n = c.clone();
                        }
                    })
                    .or_insert(c);
            }
            gap = now.nearest.as_ref().map_or(f64::INFINITY, |n| n.1);
            note_closest(&mut out.closest, &now, at);
            part = next;
        }
    }
    // A label can name several places (two rigid parts of one region); say each pair once.
    let mut told: BTreeMap<(Body, Body), Contact> = BTreeMap::new();
    for c in contacts.into_values() {
        told.entry((c.a.clone(), c.b.clone()))
            .and_modify(|t| {
                t.from = t.from.min(c.from);
                t.to = t.to.max(c.to);
                t.volume = t.volume.max(c.volume);
            })
            .or_insert(c);
    }
    near.retain(|k, _| !told.contains_key(k));
    out.near = near.into_values().collect();
    out.contacts = told.into_values().collect();
    out.contacts.sort_by(|a, b| a.from.total_cmp(&b.from));
    Ok(out)
}

fn note_closest(closest: &mut Option<Closest>, now: &Moment, at: f64) {
    let Some((k, distance)) = &now.nearest else {
        return;
    };
    if closest.as_ref().is_none_or(|c| *distance < c.distance) {
        *closest = Some(Closest {
            a: k.0.clone(),
            b: k.2.clone(),
            at,
            distance: *distance,
        });
    }
}
