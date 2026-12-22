//! Rules that apply in part of the board: `:in-region(<region>)` and `:in-bend(<bend>)`.
//!
//! The cascade gives an item one value per property. A track that runs from a rigid island
//! into a flex tail needs two, so a check that meets such an item asks for the value in one
//! [`Place`](crate::flex::places::Place) at a time ([`BoardGraph::in_place`]): there, the
//! selectors match only the place's own region and bends. Precedence is the cascade's own:
//! specificity, then priority, then source order.
//!
//! Copper in one place against copper in another takes the larger of the two places' values.

use super::*;
use crate::flex::construction::Construction;
use crate::flex::places::Places;
use runmat_rules::{Origin, Probe};
use std::cell::{OnceCell, RefCell};

/// The two pseudo-classes.
pub const IN_REGION: &str = "in-region";
pub const IN_BEND: &str = "in-bend";

/// Where each item is, worked out when a rule first asks.
#[derive(Default)]
pub(super) struct Where {
    construction: OnceCell<Construction>,
    places: OnceCell<Places>,
    of: RefCell<BTreeMap<BItem, Vec<usize>>>,
    probes: RefCell<BTreeMap<(BItem, usize), Probe>>,
}

/// The names in the arguments of `pseudo` anywhere in a selector.
fn arguments<'s>(selector: &'s str, pseudo: &str) -> Vec<&'s str> {
    selector
        .split(&format!(":{pseudo}("))
        .skip(1)
        .filter_map(|rest| rest.split_once(')'))
        .flat_map(|(args, _)| args.split(','))
        .map(|a| a.trim().trim_matches('"'))
        .collect()
}

impl RuleSpec {
    /// The regions and bends the rule names: `(pseudo-class, name)`.
    pub fn places_named(&self) -> Vec<(&'static str, &str)> {
        [Some(self.selector.as_str()), self.other.as_deref()]
            .into_iter()
            .flatten()
            .flat_map(|s| {
                [IN_REGION, IN_BEND]
                    .into_iter()
                    .flat_map(move |p| arguments(s, p).into_iter().map(move |n| (p, n)))
            })
            .collect()
    }
}

impl<'a> BoardGraph<'a> {
    /// Which stackup applies where.
    pub fn construction(&self) -> &Construction {
        self.place
            .construction
            .get_or_init(|| Construction::of(self.board))
    }
    pub fn places(&self) -> &Places {
        self.place
            .places
            .get_or_init(|| Places::of(self.board, self.construction()))
    }
    /// The kind a via has in the stackup it is drilled through.
    pub fn via_kind(&self, v: &crate::layout::Via) -> ViaKind {
        let n = self.board.copper_count();
        if self.board.regions.is_empty() {
            return v.kind(n);
        }
        self.construction().via_kind(v, n)
    }

    /// The places an item has copper in; a footprint's place is where it sits.
    pub fn places_of(&self, it: BItem) -> Vec<usize> {
        if let Some(v) = self.place.of.borrow().get(&it) {
            return v.clone();
        }
        let b = self.board;
        let places = self.places();
        let v = match it {
            BItem::Zone(z) => places.of_zone(&b.zones[&z]),
            BItem::Footprint(f) => places.at(b.footprints[&f].at).into_iter().collect(),
            _ if self.probe_of(it).is_some() => Vec::new(),
            _ => {
                let prims: Vec<_> = crate::drc::owner_prims(b, it)
                    .into_iter()
                    .map(|(_, _, p)| p)
                    .collect();
                places.touched(&prims)
            }
        };
        self.place.of.borrow_mut().insert(it, v.clone());
        v
    }

    /// The graph as one place sees it.
    pub fn in_place(&self, place: usize) -> InPlace<'_, 'a> {
        InPlace { g: self, place }
    }

    /// [`IN_REGION`] and [`IN_BEND`] for an item, in any place it touches or only in `only`.
    pub(super) fn in_named_place(
        &self,
        id: BItem,
        name: &str,
        args: &[PseudoArg],
        only: Option<usize>,
    ) -> bool {
        let anywhere = matches!(id, BItem::Net(_)) || self.probe_of(id).is_some();
        let named = |k: usize| {
            let p = &self.places().places[k];
            args.iter().any(|a| {
                if name == IN_REGION {
                    p.region == a.text
                } else {
                    p.bends.contains(&a.text)
                }
            })
        };
        match only {
            Some(k) => named(k) && (anywhere || self.places_of(id).contains(&k)),
            None => !anywhere && self.places_of(id).into_iter().any(named),
        }
    }

    fn probe_in(&self, rules: &BoardRules, it: BItem, place: usize) -> Probe {
        if let Some(p) = self.place.probes.borrow().get(&(it, place)) {
            return p.clone();
        }
        let p = rules.pair.probe(&self.in_place(place), it);
        self.place
            .probes
            .borrow_mut()
            .insert((it, place), p.clone());
        p
    }
}

/// A board graph where the region and bend selectors match one place's names only.
pub struct InPlace<'g, 'a> {
    g: &'g BoardGraph<'a>,
    place: usize,
}

impl ItemGraph for InPlace<'_, '_> {
    type Id = BItem;
    fn items(&self) -> Vec<BItem> {
        self.g.items()
    }
    fn kind(&self, id: BItem) -> &str {
        self.g.kind(id)
    }
    fn is_kind(&self, id: BItem, kind: &str) -> bool {
        self.g.is_kind(id, kind)
    }
    fn name(&self, id: BItem) -> Option<&str> {
        self.g.name(id)
    }
    fn has_class(&self, id: BItem, c: &str) -> bool {
        self.g.has_class(id, c)
    }
    fn attr(&self, id: BItem, name: &str) -> Option<AttrValue> {
        self.g.attr(id, name)
    }
    fn parent(&self, id: BItem) -> Option<BItem> {
        self.g.parent(id)
    }
    fn children(&self, id: BItem) -> Vec<BItem> {
        self.g.children(id)
    }
    fn pseudo(&self, id: BItem, name: &str, args: &[PseudoArg]) -> Option<bool> {
        match name {
            IN_REGION | IN_BEND => Some(self.g.in_named_place(id, name, args, Some(self.place))),
            _ => self.g.pseudo(id, name, args),
        }
    }
}

/// A value with the rule that set it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Set<T> {
    pub value: T,
    pub rule: String,
    pub source: SourceKey,
}

impl BoardRules {
    /// The places to check an item in, one at a time: `None` alone when its rules are the same
    /// everywhere it runs.
    pub fn split(&self, g: &BoardGraph, it: BItem) -> Vec<Option<usize>> {
        if self.regional {
            let v = g.places_of(it);
            if v.len() > 1 {
                return v.into_iter().map(Some).collect();
            }
        }
        vec![None]
    }

    /// The place at a point, when rules differ by place.
    pub fn place_at(&self, g: &BoardGraph, at: Point) -> Option<usize> {
        self.regional.then(|| g.places().at(at)).flatten()
    }

    /// The value of `prop` on an item in one place (`None`: anywhere).
    pub fn value_in(
        &self,
        g: &BoardGraph,
        place: Option<usize>,
        it: BItem,
        prop: &str,
    ) -> Option<Set<RuleValue>> {
        let r = match place {
            None => self.single.resolve(g, it, prop)?,
            Some(k) => self.single.resolve_matching(&g.in_place(k), it, prop)?,
        };
        let origin = match r.origin {
            Origin::Inherited { origin, .. } => *origin,
            o => o,
        };
        let (rule, source) = match origin {
            Origin::Rule {
                rule_id, source, ..
            } => (rule_id, source),
            _ => self.default_origin(prop),
        };
        Some(Set {
            value: r.value,
            rule,
            source,
        })
    }

    pub fn len_in(
        &self,
        g: &BoardGraph,
        place: Option<usize>,
        it: BItem,
        prop: &str,
    ) -> Option<Set<Coord>> {
        let v = self.value_in(g, place, it, prop)?;
        Some(Set {
            value: v.value.as_len()?,
            rule: v.rule,
            source: v.source,
        })
    }

    /// A pair length in one place (`None`: anywhere).
    pub fn pair_len_in(
        &self,
        g: &BoardGraph,
        place: Option<usize>,
        a: BItem,
        b: BItem,
        prop: &str,
    ) -> Set<Coord> {
        let r = match place {
            None => self.pair.resolve(a, b, prop),
            Some(k) => {
                self.pair
                    .resolve_probes(&g.probe_in(self, a, k), &g.probe_in(self, b, k), prop)
            }
        };
        let value = r.as_ref().and_then(|r| r.value.as_len()).unwrap_or(0);
        let (rule, source) = match r.and_then(|r| r.rule) {
            Some(w) => (w.rule_id, w.source),
            None => self.default_origin(prop),
        };
        Set {
            value,
            rule,
            source,
        }
    }

    /// Whether the rules between two items may differ along them: one of them passes through
    /// several places, or they are in different ones.
    pub fn differs_along(&self, g: &BoardGraph, a: BItem, b: BItem) -> bool {
        self.regional && {
            let mut v = g.places_of(a);
            v.extend(g.places_of(b));
            v.sort_unstable();
            v.dedup();
            v.len() > 1
        }
    }

    /// The largest value the pair takes in any place both a pour and `it` could meet: the
    /// places of `it` and those within `near`.
    pub fn pair_len_near(
        &self,
        g: &BoardGraph,
        a: BItem,
        it: BItem,
        prop: &str,
        near: &crate::geom::Rect,
    ) -> Coord {
        if !self.differs_along(g, a, it) {
            return self.pair_len(a, it, prop);
        }
        let mut places = g.places_of(it);
        places.extend(g.places().near(near));
        places.sort_unstable();
        places.dedup();
        places
            .into_iter()
            .map(|k| self.pair_len_in(g, Some(k), a, it, prop).value)
            .max()
            .unwrap_or_else(|| self.pair_len(a, it, prop))
    }
}
