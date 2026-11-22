//! Reference texts that pick one face. A face's display reference is its first name; when other
//! faces carry that name too (a profile with several regions makes several end caps; a split
//! leaves several pieces), a click on the face would send a reference that selects all of
//! them, and every command that takes one face would fail on it. Such a face is drawn with a
//! `piece(…)` reference instead: its stored piece qualifier, else a neighbouring face that
//! tells it apart. Each candidate is checked with the resolver, so the text picks this face
//! alone.

use super::reference_text;
use crate::ids::FilePath;
use crate::model::items::Cardinality;
use crate::refs::name::{EntityName, TopoKind};
use crate::refs::resolve::{EntityHandle, ResolveOutcome, Resolver};
use crate::refs::Reference;
use crate::regen::engine::RegenResult;
use crate::syntax::refs::print_reference;
use std::collections::{BTreeMap, BTreeSet};

/// For each face whose first name other faces carry too, keyed `(body, face)`, a reference
/// text that selects it alone. Faces no candidate tells apart keep their name.
pub(super) fn unique_face_references(result: &RegenResult) -> BTreeMap<(u32, u32), String> {
    let state = &result.state;
    // How many faces carry each name.
    let mut carried: BTreeMap<&EntityName, usize> = BTreeMap::new();
    for body in &state.bodies {
        for names in &body.names.faces {
            for n in names {
                *carried.entry(n).or_default() += 1;
            }
        }
    }
    let shared: Vec<(u32, u32, &EntityName)> = state
        .bodies
        .iter()
        .enumerate()
        .flat_map(|(b, body)| {
            body.names
                .faces
                .iter()
                .enumerate()
                .filter_map(move |(f, names)| {
                    let first = names
                        .iter()
                        .find(|n| reference_text(TopoKind::Face, n).is_some())?;
                    Some((b as u32, f as u32, first))
                })
        })
        .filter(|(_, _, n)| carried.get(n).copied().unwrap_or(0) > 1)
        .collect();
    let mut out = BTreeMap::new();
    if shared.is_empty() {
        return out;
    }
    let file = FilePath::new("");
    let resolver = Resolver {
        file: &file,
        bodies: state.views(),
        features: &state.table,
        consumer: None,
        burials: &state.burials,
        publishes: &[],
        lock: None,
        catalog: None,
        policy: Default::default(),
        names: Some(&state.names),
    };
    // The names of the faces next to a face.
    let neighbours = |h: &EntityHandle| -> BTreeSet<EntityName> {
        let body = &state.bodies[h.body as usize];
        body.topology
            .face_neighbours(h.index)
            .into_iter()
            .flat_map(|f| body.names.faces[f as usize].iter().cloned())
            .collect()
    };
    for (b, f, name) in shared {
        let base = Reference::face(name.clone());
        let ResolveOutcome::Resolved(set) = resolver.resolve(&base, None, Cardinality::Any) else {
            continue;
        };
        let set = set.entities();
        let me = EntityHandle {
            body: b,
            kind: TopoKind::Face,
            index: f,
        };
        if set.len() < 2 || !set.contains(&me) {
            continue;
        }
        let mut candidates = Vec::new();
        if let Some(q) = state.bodies[b as usize].names.qualifiers.get(&f) {
            candidates.push(Reference::Piece {
                base: Box::new(base.clone()),
                bounded_by: q.bounded_by.iter().cloned().map(Reference::face).collect(),
                not_bounded_by: q
                    .not_bounded_by
                    .iter()
                    .cloned()
                    .map(Reference::face)
                    .collect(),
            });
        }
        let mine = neighbours(&me);
        let others: Vec<BTreeSet<EntityName>> =
            set.iter().filter(|h| **h != me).map(&neighbours).collect();
        // A neighbour only this face has, then one every other face has and this one lacks.
        candidates.extend(
            mine.iter()
                .filter(|n| others.iter().all(|o| !o.contains(*n)))
                .take(4)
                .map(|n| Reference::piece(base.clone(), vec![Reference::face(n.clone())])),
        );
        if let Some(first) = others.first() {
            candidates.extend(
                first
                    .iter()
                    .filter(|n| !mine.contains(*n) && others.iter().all(|o| o.contains(*n)))
                    .take(4)
                    .map(|n| Reference::Piece {
                        base: Box::new(base.clone()),
                        bounded_by: Vec::new(),
                        not_bounded_by: vec![Reference::face(n.clone())],
                    }),
            );
        }
        let picks_me = |r: &Reference| {
            matches!(
                resolver.resolve(r, Some(TopoKind::Face), Cardinality::ExactlyOne),
                ResolveOutcome::Resolved(found) if found.entities() == BTreeSet::from([me])
            )
        };
        if let Some(text) = candidates
            .iter()
            .find(|r| picks_me(r))
            .and_then(print_reference)
        {
            out.insert((b, f), text);
        }
    }
    out
}
