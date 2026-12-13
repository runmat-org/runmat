//! Edge index over the protected triangle list. A segment split looks up the protected
//! triangles on an edge instead of scanning the list. Order keys follow list positions, so the
//! triangles found come back in list order, which decides the order of split records.
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Deref;

use runmat_meshing_core::StableDigest;

use super::super::conforming_split::{apply_protected_facet_splits, ProtectedFacetSplit};
use super::super::DelaunayRecoveredFacetTriangle;

/// Key spacing for appended triangles. Split children take keys between their neighbors.
const STRIDE: u128 = 1 << 64;

/// Position of a triangle in a protected list: the base key, then one child index per split
/// that created it. Lexicographic order is list order.
pub(in crate::cdt::facet_recovery) type OrderKey = Vec<u128>;

fn sorted(first: StableDigest, second: StableDigest) -> [StableDigest; 2] {
    if first <= second {
        [first, second]
    } else {
        [second, first]
    }
}

/// The distinct sorted edges of a triangle.
pub(in crate::cdt::facet_recovery) fn triangle_edges(
    triangle: &DelaunayRecoveredFacetTriangle,
) -> Vec<[StableDigest; 2]> {
    let [a, b, c] = triangle.node_identities;
    let mut edges = vec![sorted(a, b), sorted(b, c), sorted(c, a)];
    edges.sort_unstable();
    edges.dedup();
    edges
}

/// Mirrors `FacetProtection::triangles`: every triangle under a key that orders like its list
/// position, and the keys of the triangles on each edge.
#[derive(Default)]
pub(in crate::cdt::facet_recovery) struct ProtectedEdgeIndex {
    order: BTreeMap<u128, DelaunayRecoveredFacetTriangle>,
    edges: HashMap<[StableDigest; 2], Vec<u128>>,
}

impl ProtectedEdgeIndex {
    fn insert_at(&mut self, key: u128, triangle: DelaunayRecoveredFacetTriangle) {
        self.order.insert(key, triangle);
        for edge in triangle_edges(&triangle) {
            self.edges.entry(edge).or_default().push(key);
        }
    }

    fn remove_key(&mut self, key: u128) {
        let Some(triangle) = self.order.remove(&key) else {
            return;
        };
        for edge in triangle_edges(&triangle) {
            if let Some(keys) = self.edges.get_mut(&edge) {
                keys.retain(|candidate| *candidate != key);
                if keys.is_empty() {
                    self.edges.remove(&edge);
                }
            }
        }
    }

    /// Gives every triangle a fresh key, `STRIDE` apart, in list order.
    fn relabel(&mut self) {
        let triangles = std::mem::take(&mut self.order)
            .into_values()
            .collect::<Vec<_>>();
        self.edges.clear();
        for (position, triangle) in triangles.into_iter().enumerate() {
            self.insert_at(STRIDE * (position as u128 + 1), triangle);
        }
    }

    fn keys_of(
        &self,
        triangle: &DelaunayRecoveredFacetTriangle,
    ) -> impl Iterator<Item = u128> + '_ {
        let [a, b, _] = triangle.node_identities;
        let triangle = *triangle;
        self.edges
            .get(&sorted(a, b))
            .into_iter()
            .flatten()
            .copied()
            .filter(move |key| self.order.get(key) == Some(&triangle))
    }

    /// Appends `triangle` (as `Vec::push`).
    pub(in crate::cdt::facet_recovery) fn push(
        &mut self,
        triangle: DelaunayRecoveredFacetTriangle,
    ) {
        let key = match self.order.last_key_value() {
            None => STRIDE,
            Some((last, _)) => match last.checked_add(STRIDE) {
                Some(key) => key,
                None => {
                    self.relabel();
                    self.order
                        .last_key_value()
                        .map_or(STRIDE, |(last, _)| last + STRIDE)
                }
            },
        };
        self.insert_at(key, triangle);
    }

    /// Removes the last occurrence of `triangle` (as `rposition` + `remove`).
    pub(in crate::cdt::facet_recovery) fn remove_last(
        &mut self,
        triangle: &DelaunayRecoveredFacetTriangle,
    ) {
        if let Some(key) = self.keys_of(triangle).max() {
            self.remove_key(key);
        }
    }

    /// Replaces the first occurrence of `source` by `children` (as `position` + `splice`).
    pub(in crate::cdt::facet_recovery) fn splice_first(
        &mut self,
        source: &DelaunayRecoveredFacetTriangle,
        children: &[DelaunayRecoveredFacetTriangle],
    ) {
        let Some(mut key) = self.keys_of(source).min() else {
            return;
        };
        let count = children.len() as u128;
        let bounds = |index: &Self, key: u128| {
            let low = index
                .order
                .range(..key)
                .next_back()
                .map_or(0, |(low, _)| *low);
            let high = index
                .order
                .range(key + 1..)
                .next()
                .map_or(u128::MAX, |(high, _)| *high);
            (low, high)
        };
        let (mut low, mut high) = bounds(self, key);
        if high - low <= count {
            self.relabel();
            key = self
                .keys_of(source)
                .min()
                .expect("relabel keeps the source");
            (low, high) = bounds(self, key);
        }
        self.remove_key(key);
        let step = (high - low) / (count + 1);
        for (offset, child) in children.iter().enumerate() {
            self.insert_at(low + step * (offset as u128 + 1), *child);
        }
    }

    #[cfg(test)]
    pub(in crate::cdt::facet_recovery) fn triangles(&self) -> Vec<DelaunayRecoveredFacetTriangle> {
        self.order.values().copied().collect()
    }
}

/// A protected triangle list and, when it is `FacetProtection::triangles`, its edge index.
#[derive(Clone, Copy)]
pub(in crate::cdt::facet_recovery) struct ProtectedTriangles<'a> {
    triangles: &'a [DelaunayRecoveredFacetTriangle],
    index: Option<&'a ProtectedEdgeIndex>,
}

impl<'a> ProtectedTriangles<'a> {
    /// `index` must mirror `triangles` (see `FacetProtection`).
    pub(in crate::cdt::facet_recovery) fn indexed(
        triangles: &'a [DelaunayRecoveredFacetTriangle],
        index: &'a ProtectedEdgeIndex,
    ) -> Self {
        Self {
            triangles,
            index: Some(index),
        }
    }
}

impl<'a> From<&'a [DelaunayRecoveredFacetTriangle]> for ProtectedTriangles<'a> {
    fn from(triangles: &'a [DelaunayRecoveredFacetTriangle]) -> Self {
        Self {
            triangles,
            index: None,
        }
    }
}

impl Deref for ProtectedTriangles<'_> {
    type Target = [DelaunayRecoveredFacetTriangle];
    fn deref(&self) -> &Self::Target {
        self.triangles
    }
}

/// A split cascade's private protected list: the list itself for whole-list consumers, and
/// the base edge index with the splits applied since, so edge lookups stay local.
#[derive(Clone)]
pub(in crate::cdt::facet_recovery) struct ProtectedView<'a> {
    list: Vec<DelaunayRecoveredFacetTriangle>,
    base: Option<&'a ProtectedEdgeIndex>,
    removed: BTreeSet<u128>,
    added: Vec<(OrderKey, DelaunayRecoveredFacetTriangle)>,
}

impl<'a> ProtectedView<'a> {
    pub(in crate::cdt::facet_recovery) fn new(protected: ProtectedTriangles<'a>) -> Self {
        Self {
            list: protected.triangles.to_vec(),
            base: protected.index,
            removed: BTreeSet::new(),
            added: Vec::new(),
        }
    }

    /// Whether edge lookups use the index; without it callers scan the list.
    pub(in crate::cdt::facet_recovery) fn is_indexed(&self) -> bool {
        self.base.is_some()
    }

    /// The triangles on `edge` with their order keys, in no particular order. Empty when the
    /// view has no index.
    pub(in crate::cdt::facet_recovery) fn on_edge(
        &self,
        edge: [StableDigest; 2],
    ) -> Vec<(OrderKey, DelaunayRecoveredFacetTriangle)> {
        let Some(base) = self.base else {
            return Vec::new();
        };
        let mut found = base
            .edges
            .get(&edge)
            .into_iter()
            .flatten()
            .filter(|key| !self.removed.contains(key))
            .map(|key| (vec![*key], base.order[key]))
            .collect::<Vec<_>>();
        found.extend(
            self.added
                .iter()
                .filter(|(_, triangle)| triangle_edges(triangle).contains(&edge))
                .cloned(),
        );
        found
    }

    /// Applies `splits` in order, as `apply_protected_facet_splits` does to the list.
    pub(in crate::cdt::facet_recovery) fn apply_splits(&mut self, splits: &[ProtectedFacetSplit]) {
        if self.base.is_some() {
            for split in splits {
                self.splice_first(&split.source, &split.children);
            }
        }
        apply_protected_facet_splits(
            &mut [],
            &mut self.list,
            splits
                .iter()
                .map(|split| ProtectedFacetSplit {
                    source: split.source,
                    children: split.children.clone(),
                })
                .collect(),
        );
        #[cfg(test)]
        self.assert_mirrors_list();
    }

    fn splice_first(
        &mut self,
        source: &DelaunayRecoveredFacetTriangle,
        children: &[DelaunayRecoveredFacetTriangle],
    ) {
        let [a, b, _] = source.node_identities;
        let Some(key) = self
            .on_edge(sorted(a, b))
            .into_iter()
            .filter(|(_, triangle)| triangle == source)
            .map(|(key, _)| key)
            .min()
        else {
            return;
        };
        // Base triangles have one-part keys; split children have two or more.
        if key.len() == 1 {
            self.removed.insert(key[0]);
        } else {
            self.added.retain(|(candidate, _)| *candidate != key);
        }
        for (offset, child) in children.iter().enumerate() {
            let mut child_key = key.clone();
            child_key.push(offset as u128);
            self.added.push((child_key, *child));
        }
    }

    #[cfg(test)]
    fn assert_mirrors_list(&self) {
        let Some(base) = self.base else {
            return;
        };
        let mut entries = base
            .order
            .iter()
            .filter(|(key, _)| !self.removed.contains(key))
            .map(|(key, triangle)| (vec![*key], *triangle))
            .chain(self.added.iter().cloned())
            .collect::<Vec<_>>();
        entries.sort_by(|first, second| first.0.cmp(&second.0));
        let triangles = entries
            .into_iter()
            .map(|(_, triangle)| triangle)
            .collect::<Vec<_>>();
        assert_eq!(
            triangles, self.list,
            "protected view index diverged from its list"
        );
    }
}

impl Deref for ProtectedView<'_> {
    type Target = [DelaunayRecoveredFacetTriangle];
    fn deref(&self) -> &Self::Target {
        &self.list
    }
}
