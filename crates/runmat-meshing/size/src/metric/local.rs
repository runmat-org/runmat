//! Entity-local sizing graded by distance from its exact support.
//!
//! An edge-scoped contribution (curvature, feature, proximity, contact) constrains the mesh near
//! that edge, not across every face the edge bounds. When the request carries the edge's sampled
//! world-space support, consumers evaluate it at a point `x` as the original tensor relaxed to
//! the characteristic size `h + (r - 1) * max(0, d(x, support) - h)`, where `r` is the request's
//! maximum grading ratio: full strength across the element layer touching the support, then
//! graded. Scaling preserves anisotropy and the result is intersected with the constant
//! part of the field, so it is never coarser than the entity-free sizing. An entity without a
//! support keeps the constant semantics: its contribution applies across every incident face.
use super::*;

/// Sampled world-space support of one entity-local contribution scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricEntitySupport {
    pub entity_id: PersistentEntityId,
    /// Ordered samples along the entity; consecutive samples form the support polyline.
    pub points_m: Vec<[f64; 3]>,
}

pub(super) const MAXIMUM_SUPPORT_POINTS: usize = 4096;

pub(super) fn validate_supports(
    supports: &[MetricEntitySupport],
) -> Result<(), MetricContractError> {
    if supports.len() > 1_000_000 {
        return Err(MetricContractError::invalid(
            "metric entity supports",
            "must contain at most 1000000 entries",
        ));
    }
    if supports
        .windows(2)
        .any(|pair| pair[0].entity_id >= pair[1].entity_id)
    {
        return Err(MetricContractError::invalid(
            "metric entity supports",
            "must be unique and ordered by entity identity",
        ));
    }
    for support in supports {
        support
            .entity_id
            .validate()
            .map_err(|error| MetricContractError::invalid(error.field, error.reason))?;
        if !matches!(
            support.entity_id.kind,
            PersistentEntityKind::Edge | PersistentEntityKind::Vertex
        ) {
            return Err(MetricContractError::invalid(
                "metric entity support",
                "only edges and vertices carry local supports",
            ));
        }
        if support.points_m.is_empty() || support.points_m.len() > MAXIMUM_SUPPORT_POINTS {
            return Err(MetricContractError::invalid(
                "metric entity support",
                "must contain between 1 and 4096 samples",
            ));
        }
        if support
            .points_m
            .iter()
            .flatten()
            .any(|value| !value.is_finite())
        {
            return Err(MetricContractError::invalid(
                "metric entity support",
                "samples must be finite",
            ));
        }
    }
    Ok(())
}

/// One entity-local tensor applicable to a constant query scope, with its support bounds.
#[derive(Debug, Clone, PartialEq)]
pub struct LocalMetricSource {
    pub(super) support: SourceSupport,
    metric: MetricTensor3,
    pub(super) characteristic_length_m: f64,
    pub(super) bounds: ([f64; 3], [f64; 3]),
}

/// Where a local source's support lives in the request.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum SourceSupport {
    /// An entity support: the tensor holds at full strength along the whole entity.
    Entity(usize),
    /// A located source, with the largest size scale along its support.
    Located { index: usize, maximum_scale: f64 },
}

impl ResolvedMetricField {
    fn support_index(&self, entity: &PersistentEntityId) -> Option<usize> {
        self.request
            .entity_supports
            .binary_search_by(|support| support.entity_id.cmp(entity))
            .ok()
    }

    /// True when `entity` is graded from its support instead of applying uniformly.
    pub fn is_local(&self, entity: &PersistentEntityId) -> bool {
        self.support_index(entity).is_some()
    }

    /// The part of the field that applies uniformly over a scope: every applicable contribution
    /// except entity-local ones with a support. Provenance counts only those contributions.
    pub fn resolve_constant(
        &self,
        incident_entities: &BTreeSet<PersistentEntityId>,
    ) -> Result<ResolvedMetricEvaluation, MetricContractError> {
        self.resolve_constant_with(incident_entities, true)
    }

    /// [`Self::resolve_constant`], with or without the first-layer size of wall faces.
    pub(super) fn resolve_constant_with(
        &self,
        incident_entities: &BTreeSet<PersistentEntityId>,
        wall_layers: bool,
    ) -> Result<ResolvedMetricEvaluation, MetricContractError> {
        if self.request.entity_supports.is_empty() {
            return self.resolve_with(incident_entities, wall_layers);
        }
        let constant = incident_entities
            .iter()
            .filter(|entity| !self.is_local(entity))
            .cloned()
            .collect();
        self.resolve_with(&constant, wall_layers)
    }

    /// Entity-local sources among `incident_entities`, in canonical entity order.
    pub fn local_sources(
        &self,
        incident_entities: &BTreeSet<PersistentEntityId>,
    ) -> Result<Vec<LocalMetricSource>, MetricContractError> {
        let mut sources = Vec::new();
        for entity in incident_entities {
            let Some(support) = self.support_index(entity) else {
                continue;
            };
            let mut applicable = self
                .index
                .applicable(&self.request, &BTreeSet::from([entity.clone()]));
            if applicable.is_empty() {
                continue;
            }
            intersection::deduplicate(&self.request, &mut applicable);
            let metric = intersection::combine(&self.request, &applicable)?;
            sources.push(self.supported_source(support, metric)?);
        }
        Ok(sources)
    }

    /// A tensor graded from the support of `entity`, if that entity has one.
    pub(crate) fn source_on(
        &self,
        entity: &PersistentEntityId,
        metric: MetricTensor3,
    ) -> Result<Option<LocalMetricSource>, MetricContractError> {
        self.support_index(entity)
            .map(|support| self.supported_source(support, metric))
            .transpose()
    }

    pub(crate) fn has_supports(&self) -> bool {
        !self.request.entity_supports.is_empty()
    }

    fn supported_source(
        &self,
        support: usize,
        metric: MetricTensor3,
    ) -> Result<LocalMetricSource, MetricContractError> {
        let characteristic_length_m = metric.conservative_minimum_length_m()?;
        let points = &self.request.entity_supports[support].points_m;
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        for point in points {
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(point[axis]);
                maximum[axis] = maximum[axis].max(point[axis]);
            }
        }
        Ok(LocalMetricSource {
            support: SourceSupport::Entity(support),
            metric,
            characteristic_length_m,
            bounds: (minimum, maximum),
        })
    }

    /// The graded source of the request's located source `index`.
    pub(super) fn located_source(
        &self,
        index: usize,
    ) -> Result<LocalMetricSource, MetricContractError> {
        let located = &self.request.located_sources[index];
        let characteristic_length_m = located.metric.conservative_minimum_length_m()?;
        let mut minimum = [f64::INFINITY; 3];
        let mut maximum = [f64::NEG_INFINITY; 3];
        let mut maximum_scale = 1.0_f64;
        for sample in &located.samples {
            maximum_scale = maximum_scale.max(sample.size_scale);
            for axis in 0..3 {
                minimum[axis] = minimum[axis].min(sample.point_m[axis]);
                maximum[axis] = maximum[axis].max(sample.point_m[axis]);
            }
        }
        Ok(LocalMetricSource {
            support: SourceSupport::Located {
                index,
                maximum_scale,
            },
            metric: located.metric,
            characteristic_length_m,
            bounds: (minimum, maximum),
        })
    }

    /// The sizing field at a point of a scope whose uniform part is `constant`: intersected with
    /// every entity-local source of the request and with the scope's own graded sources
    /// `scope_sources`, each graded by distance to `point_m`.
    ///
    /// Curve, surface and volume stages all evaluate sizing through this function, so a point
    /// receives the same size whether a boundary curve, a face or the volume asks. An edge-local
    /// source (for example proximity across a thin gap) refines the faces and curves near its
    /// support even when they do not bound that edge; otherwise the volume next to such a face
    /// asks for cells finer than the face's own triangles allow.
    pub fn evaluate_at(
        &self,
        constant: MetricTensor3,
        scope_sources: &[LocalMetricSource],
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        let Some(tree) = &self.entity_local_tree else {
            return self.graded(
                constant,
                self.entity_local.iter().chain(scope_sources),
                point_m,
            );
        };
        // Same result as `graded` over the chained sources: the tree only skips request-wide
        // sources that the dominance test would drop, and `graded_nearest_first` draws the rest
        // in the same order: request-wide sources by canonical index ahead of the scope's own.
        if point_m.iter().any(|value| !value.is_finite()) {
            return Err(MetricContractError::invalid(
                "graded metric query",
                "point must be finite",
            ));
        }
        let reach_length = coarsest_length_bound(constant)?;
        self.graded_nearest_first(tree, constant, reach_length, scope_sources, point_m)
    }

    /// Evaluate `constant` intersected with every local source graded to `point_m`.
    pub fn evaluate_graded(
        &self,
        constant: MetricTensor3,
        sources: &[LocalMetricSource],
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        self.graded(constant, sources.iter(), point_m)
    }

    fn graded<'a>(
        &self,
        constant: MetricTensor3,
        sources: impl Iterator<Item = &'a LocalMetricSource> + Clone,
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        if sources.clone().next().is_none() {
            return Ok(constant);
        }
        if point_m.iter().any(|value| !value.is_finite()) {
            return Err(MetricContractError::invalid(
                "graded metric query",
                "point must be finite",
            ));
        }
        let slope = self.request.maximum_grading_ratio - 1.0;
        if slope <= 0.0 {
            // Without grading every local source applies at full strength everywhere.
            let mut metric = constant;
            for source in sources {
                metric = intersection::intersect(metric, source.metric)?;
            }
            metric.validate()?;
            return Ok(metric);
        }
        // Nearest sources first (ties keep canonical order): each one that tightens the metric
        // shrinks the distance beyond which a later source is isotropically coarser than the
        // metric's coarsest direction, so it is dominated and skipped. Sources already beyond
        // that distance under `constant` alone are dropped before the sort. Every consumer,
        // including the independent validator, evaluates through this function.
        let reach_length = coarsest_length_bound(constant)?;
        let order = sources
            .filter_map(|source| {
                let lower_bound = bounds_distance(source.bounds, point_m);
                (lower_size(source, slope, lower_bound) <= reach_length)
                    .then_some((lower_bound, source))
            })
            .collect::<Vec<_>>();
        self.graded_in_order(constant, reach_length, order, point_m)
    }

    /// Intersects `constant` with the admitted sources in `order`, nearest bounds first (ties
    /// in their order in `order`).
    ///
    /// The sources are drawn from a heap rather than sorted: a query near a field of repeated
    /// features admits thousands of sources, and most are dominated once the nearest few have
    /// tightened the metric. With a slope of at most one every source's graded size is at least
    /// `slope` times its bound distance (see `lower_size`), so once `slope * distance` exceeds
    /// the current reach every remaining source would be skipped, and the draw stops there.
    fn graded_in_order(
        &self,
        constant: MetricTensor3,
        mut reach_length: f64,
        order: Vec<(f64, &LocalMetricSource)>,
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        let slope = self.request.maximum_grading_ratio - 1.0;
        let mut metric = constant;
        let mut nearest = std::collections::BinaryHeap::from(
            order
                .iter()
                .enumerate()
                .map(|(position, (bound, _))| std::cmp::Reverse(NearestFirst(*bound, position)))
                .collect::<Vec<_>>(),
        );
        while let Some(std::cmp::Reverse(NearestFirst(lower_bound, position))) = nearest.pop() {
            if slope <= 1.0 && slope * lower_bound > reach_length {
                break;
            }
            if let Some(tightened) = self.tighten(
                metric,
                reach_length,
                order[position].1,
                lower_bound,
                point_m,
            )? {
                metric = tightened;
                reach_length = coarsest_length_bound(metric)?;
            }
        }
        metric.validate()?;
        Ok(metric)
    }

    /// [`Self::graded_in_order`] over the request-wide sources the tree may admit at `point_m`
    /// followed by `scope_sources`, without gathering them first.
    ///
    /// One heap holds tree nodes and sources by bound distance; a node goes before a source at
    /// the same distance, and sources keep their order in the gathered list (request-wide
    /// indices ascending, then the scope's sources). Sources therefore leave the heap in exactly
    /// the order `graded_in_order` draws them, and a node is opened only when a source below it
    /// could be drawn next. It skips and stops by [`dominated_reach`], so it passes over only
    /// sources whose intersection leaves the metric unchanged, and nodes beyond that reach are
    /// never opened. Near a field of repeated features, gathering every source within the reach
    /// of the uniform metric dominated a query.
    fn graded_nearest_first(
        &self,
        tree: &source_tree::SourceTree,
        constant: MetricTensor3,
        admitted_reach: f64,
        scope_sources: &[LocalMetricSource],
        point_m: [f64; 3],
    ) -> Result<MetricTensor3, MetricContractError> {
        use source_tree::TreeEntry;
        let slope = self.request.maximum_grading_ratio - 1.0;
        let request_wide = self.entity_local.len();
        // The draw may stop and skip by a tighter reach than `graded_in_order` uses, because
        // the sources it then skips leave the metric unchanged there too (see `dominated_reach`).
        let initial_reach = dominated_reach(constant, admitted_reach);
        let admitted = |source: &LocalMetricSource, reach: f64| {
            let lower_bound = bounds_distance(source.bounds, point_m);
            (lower_size(source, slope, lower_bound) <= reach).then_some(lower_bound)
        };
        let mut pending = std::collections::BinaryHeap::new();
        let push = |pending: &mut std::collections::BinaryHeap<_>, entry, reach: f64| match entry {
            TreeEntry::Node(distance, node) => {
                pending.push(std::cmp::Reverse(Pending(distance, false, node)));
            }
            TreeEntry::Source(index) => {
                if let Some(bound) = admitted(&self.entity_local[index], reach) {
                    pending.push(std::cmp::Reverse(Pending(bound, true, index)));
                }
            }
        };
        if let Some(root) = tree.root(point_m, initial_reach) {
            push(&mut pending, root, initial_reach);
        }
        for (offset, source) in scope_sources.iter().enumerate() {
            if let Some(bound) = admitted(source, initial_reach) {
                pending.push(std::cmp::Reverse(Pending(
                    bound,
                    true,
                    request_wide + offset,
                )));
            }
        }
        let mut metric = constant;
        let mut reach_length = initial_reach;
        while let Some(std::cmp::Reverse(Pending(lower_bound, is_source, key))) = pending.pop() {
            // Every entry left is at least this far away, so every source left is dominated.
            if slope <= 1.0 && slope * lower_bound > reach_length {
                break;
            }
            if !is_source {
                tree.expand(key, point_m, reach_length, &mut |entry| {
                    push(&mut pending, entry, reach_length)
                });
                continue;
            }
            let source = match key.checked_sub(request_wide) {
                None => &self.entity_local[key],
                Some(offset) => &scope_sources[offset],
            };
            if let Some(tightened) =
                self.tighten(metric, reach_length, source, lower_bound, point_m)?
            {
                metric = tightened;
                reach_length = dominated_reach(metric, coarsest_length_bound(metric)?);
            }
        }
        metric.validate()?;
        Ok(metric)
    }

    /// `metric` intersected with `source` graded to `point_m`, when the source is within
    /// `reach_length` there and tightens it.
    fn tighten(
        &self,
        metric: MetricTensor3,
        reach_length: f64,
        source: &LocalMetricSource,
        lower_bound: f64,
        point_m: [f64; 3],
    ) -> Result<Option<MetricTensor3>, MetricContractError> {
        let slope = self.request.maximum_grading_ratio - 1.0;
        if lower_size(source, slope, lower_bound) > reach_length {
            return Ok(None);
        }
        // Full strength across the element layer touching the support: the volume applies
        // an entity's sizing to every cell with a corner on it, so boundary facets touching
        // the entity must already satisfy it. Grading starts one characteristic length out.
        let size = match source.support {
            SourceSupport::Entity(support) => {
                let distance =
                    polyline_distance(&self.request.entity_supports[support].points_m, point_m);
                source.characteristic_length_m
                    + slope * (distance - source.characteristic_length_m).max(0.0)
            }
            SourceSupport::Located { index, .. } => located::located_size_within(
                &self.request.located_sources[index].samples,
                &self.located_chunks[index],
                source.characteristic_length_m,
                slope,
                point_m,
                reach_length,
            ),
        };
        if size > reach_length {
            return Ok(None);
        }
        let graded = scaled(source.metric, size / source.characteristic_length_m)?;
        let tightened = intersection::intersect(metric, graded)?;
        Ok((tightened != metric).then_some(tightened))
    }
}

/// Heap key of a nearest-first draw: bound distance, then nodes before sources, then the
/// node index or the source's position in the gathered order.
#[derive(Clone, Copy)]
struct Pending(f64, bool, usize);

impl PartialEq for Pending {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Pending {}

impl PartialOrd for Pending {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Pending {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .total_cmp(&other.0)
            .then(self.1.cmp(&other.1))
            .then(self.2.cmp(&other.2))
    }
}

/// Heap key: a source's bound distance, then its position in the admitted order.
#[derive(Clone, Copy)]
struct NearestFirst(f64, usize);

impl PartialEq for NearestFirst {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for NearestFirst {}

impl PartialOrd for NearestFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for NearestFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0).then(self.1.cmp(&other.1))
    }
}

/// A lower bound on a source's graded size from the distance to its support's bounds. With a
/// slope of at most one it is at least `slope * distance`: an entity support gives
/// `(1 - slope) c + slope d` beyond its length `c` and `c > d` within it, and a located support
/// gives at least `(1 - slope) c + slope d` for its narrowest size `c`.
fn lower_size(source: &LocalMetricSource, slope: f64, distance: f64) -> f64 {
    match source.support {
        SourceSupport::Entity(_) => {
            source.characteristic_length_m
                + slope * (distance - source.characteristic_length_m).max(0.0)
        }
        SourceSupport::Located { maximum_scale, .. } => located::located_size_lower_bound(
            source.characteristic_length_m,
            source.characteristic_length_m * maximum_scale,
            slope,
            distance,
        ),
    }
}

/// A length beyond which every isotropic size leaves `metric` unchanged when intersected: the
/// smaller of `bound` (from [`coarsest_length_bound`]) and the tensor's coarsest length from its
/// smallest eigenvalue, widened by [`DOMINATED_REACH_MARGIN`].
///
/// A source whose graded size `h` exceeds the coarsest length `1 / sqrt(lambda_min)` grades to
/// a tensor below `lambda_min * I`, which `metric` dominates, and `intersect` then returns
/// `metric` itself. The margin keeps that dominance clear of rounding in `dominates`, so a
/// source skipped here is one `graded_in_order` intersects without effect, and the result is
/// unchanged bit for bit. The row-sum bound alone can exceed the coarsest length many times
/// over for an anisotropic metric, which kept thousands of dominated sources in each draw.
fn dominated_reach(metric: MetricTensor3, bound: f64) -> f64 {
    let MetricTensor3 {
        xx,
        yy,
        zz,
        xy,
        xz,
        yz,
    } = metric;
    let trace = xx + yy + zz;
    let off = xy * xy + xz * xz + yz * yz;
    let mean = trace / 3.0;
    let spread = (xx - mean).powi(2) + (yy - mean).powi(2) + (zz - mean).powi(2) + 2.0 * off;
    let smallest = if spread == 0.0 {
        mean
    } else {
        // Smallest eigenvalue of a symmetric 3x3 matrix by the trigonometric method.
        let p = (spread / 6.0).sqrt();
        let [bxx, byy, bzz, bxy, bxz, byz] =
            [xx - mean, yy - mean, zz - mean, xy, xz, yz].map(|value| value / p);
        let determinant = bxx * (byy * bzz - byz * byz) - bxy * (bxy * bzz - byz * bxz)
            + bxz * (bxy * byz - byy * bxz);
        let angle = (determinant / 2.0).clamp(-1.0, 1.0).acos() / 3.0;
        mean + 2.0 * p * (angle + 2.0 * std::f64::consts::PI / 3.0).cos()
    };
    // Below the eigenvalue by far more than the method's rounding.
    let lower = smallest - DOMINATED_EIGENVALUE_SLACK * trace.abs();
    if !(lower.is_finite() && lower > 0.0) {
        return bound;
    }
    bound.min(lower.sqrt().recip() * DOMINATED_REACH_MARGIN)
}

/// Relative widening of the eigenvalue reach in [`dominated_reach`].
const DOMINATED_REACH_MARGIN: f64 = 1.0001;

/// Absolute slack, relative to the trace, below the computed smallest eigenvalue.
const DOMINATED_EIGENVALUE_SLACK: f64 = 1.0e-9;

/// Upper bound on the coarsest directional length of a tensor: its smallest eigenvalue is at
/// least `det / lambda_max^2`, and a row-sum bound dominates `lambda_max`.
pub(super) fn coarsest_length_bound(metric: MetricTensor3) -> Result<f64, MetricContractError> {
    metric.validate()?;
    let maximum = metric.maximum_row_density();
    let determinant = metric.xx * metric.yy * metric.zz + 2.0 * metric.xy * metric.xz * metric.yz
        - metric.xx * metric.yz * metric.yz
        - metric.yy * metric.xz * metric.xz
        - metric.zz * metric.xy * metric.xy;
    let minimum_eigenvalue = determinant / (maximum * maximum);
    let length = minimum_eigenvalue.sqrt().recip();
    if length.is_finite() && length > 0.0 {
        Ok(length)
    } else {
        Ok(f64::INFINITY)
    }
}

pub(super) fn scaled(
    metric: MetricTensor3,
    size_scale: f64,
) -> Result<MetricTensor3, MetricContractError> {
    let factor = (size_scale * size_scale).recip();
    let result = MetricTensor3 {
        xx: metric.xx * factor,
        yy: metric.yy * factor,
        zz: metric.zz * factor,
        xy: metric.xy * factor,
        xz: metric.xz * factor,
        yz: metric.yz * factor,
    };
    result.validate()?;
    Ok(result)
}

pub(super) fn bounds_distance(bounds: ([f64; 3], [f64; 3]), point: [f64; 3]) -> f64 {
    (0..3)
        .map(|axis| {
            let below = bounds.0[axis] - point[axis];
            let above = point[axis] - bounds.1[axis];
            below.max(above).max(0.0)
        })
        .map(|distance| distance * distance)
        .sum::<f64>()
        .sqrt()
}

pub(super) fn polyline_distance(points: &[[f64; 3]], point: [f64; 3]) -> f64 {
    let squared = |a: [f64; 3]| a.iter().map(|value| value * value).sum::<f64>();
    let difference = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    if points.len() == 1 {
        return squared(difference(point, points[0])).sqrt();
    }
    let mut best = f64::INFINITY;
    for pair in points.windows(2) {
        let segment = difference(pair[1], pair[0]);
        let offset = difference(point, pair[0]);
        let length = squared(segment);
        let fraction = if length > 0.0 {
            ((offset[0] * segment[0] + offset[1] * segment[1] + offset[2] * segment[2]) / length)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let nearest = [
            pair[0][0] + fraction * segment[0],
            pair[0][1] + fraction * segment[1],
            pair[0][2] + fraction * segment[2],
        ];
        best = best.min(squared(difference(point, nearest)));
    }
    best.sqrt()
}
