//! Ordered facet recovery over one mutable topology owner. Artifact types and
//! independent terminal verification remain in the parent and validation modules.
use super::working::LoggedSegmentSplit;
use super::*;

pub(in crate::cdt) fn construct_delaunay_facet_recovery(
    segment_recovery: DelaunaySegmentRecovery,
    constraints: &DelaunayConstraints,
    options: DelaunayFacetRecoveryOptions,
    cancellation: &dyn MeshingCancellationSignal,
) -> Result<DelaunayFacetRecovery, DelaunayFacetRecoveryError> {
    let mut working = FacetRecoveryWorking::new(&segment_recovery);
    let mut work = FacetRecoveryWork::new(options, cancellation);
    let mut facets = Vec::with_capacity(constraints.facets.len());
    let mut protection = FacetProtection::default();
    let mut protected_edges = recovered_segment_edges(&segment_recovery);
    let mut steiner_insertions = Vec::new();
    for constraint_index in 0..constraints.facets.len() {
        let progress_span = constraint_index.is_multiple_of(64).then(|| {
            tracing::info_span!(
                "meshing.tetrahedron.facet_recovery.progress",
                constraint_index,
                facet_count = constraints.facets.len()
            )
        });
        let _progress_guard = progress_span.as_ref().map(|span| span.enter());
        work.begin_constraint(constraint_index as u32)?;
        // Recovery mutates the tetrahedral topology. Deriving every support up front would leave
        // later facets holding diagonals that an earlier recovery may legitimately remove.
        let initial_support = facet_support_on(
            working.topology(),
            &working.segments,
            constraints,
            constraint_index as u32,
            &mut work,
        )?;
        let support_is_topological = initial_support.iter().all(|triangle| {
            triangle_edges(triangle.node_identities)
                .into_iter()
                .all(|edge| support_edge_exists(working.topology(), edge))
        });
        if !support_is_topological {
            let footprint = constraints.facets[constraint_index]
                .vertex_indices
                .map(|index| constraints.nodes[index as usize].identity);
            let mut capped = CappedFaces::new(
                &mut protection.faces,
                initial_support
                    .iter()
                    .map(|triangle| triangle.node_identities),
            );
            let recovered = try_recover_facet_patch_in_place(
                &mut working,
                footprint,
                &initial_support,
                capped.with_cap(),
                &protected_edges,
                constraint_index as u32,
                &mut work,
            )?;
            drop(capped);
            if recovered == PatchAdmission::Recovered {
                for triangle in &initial_support {
                    protection.insert(*triangle);
                }
                facets.push(DelaunayRecoveredFacet {
                    constraint_index: constraint_index as u32,
                    triangles: initial_support,
                });
                continue;
            }
        }
        let mut pending = initial_support
            .into_iter()
            .map(|triangle| PendingSupportTriangle {
                lineage_support: triangle.node_identities,
                triangle,
            })
            .collect::<VecDeque<_>>();
        if pending.len() as u64 > options.maximum_pending_support_triangles {
            return Err(resource(
                constraint_index as u32,
                "facet support queue exceeded its configured triangle limit",
            ));
        }
        let mut support = Vec::new();
        let mut refinement_rank = 0_u64;
        while let Some(pending_triangle) = pending.pop_front() {
            if !triangle_has_positive_area_on(
                working.topology(),
                pending_triangle.triangle.node_identities,
                constraint_index as u32,
            )? {
                continue;
            }
            work.clear_rejection();
            let mut refinement_rejection = None;
            let mut suspended = Vec::new();
            let edge_state =
                if working.support_edges_exist(pending_triangle.triangle.node_identities) {
                    SupportTriangleEdgeState::Ready
                } else {
                    let missing_edges = triangle_edges(pending_triangle.triangle.node_identities)
                        .into_iter()
                        .filter(|edge| !support_edge_exists(working.topology(), *edge))
                        .collect::<Vec<_>>();
                    suspended = facet_delaunay::encroached_by_edges(
                        working.topology(),
                        &support,
                        &missing_edges,
                    );
                    suspend(&mut protection, &suspended);
                    let protected_faces = protection.ordered_faces();
                    let context = || SupportRefinementContext {
                        protected_triangles: ProtectedTriangles::indexed(
                            &protection.triangles,
                            &protection.index,
                        ),
                        protected_faces: &protected_faces,
                        protected_face_set: &protection.faces,
                        protected_edges: &protected_edges,
                        constraint_index: constraint_index as u32,
                        refinement_rank,
                    };
                    match ensure_support_triangle_edges_in_place(
                        &mut working,
                        &pending_triangle,
                        context(),
                        &mut work,
                    )? {
                        Some(state) => state,
                        None => {
                            let in_place = work.last_rejection().map(str::to_owned);
                            let state = working.canonical_call(
                                constraint_index as u32,
                                &mut work,
                                |source, work| {
                                    ensure_support_triangle_edges(
                                        source,
                                        &pending_triangle,
                                        context(),
                                        work,
                                    )
                                },
                            )?;
                            if let (SupportTriangleEdgeState::Unavailable, Some(in_place)) =
                                (&state, in_place)
                            {
                                let canonical = work
                                    .last_rejection()
                                    .unwrap_or("no reason recorded")
                                    .to_owned();
                                work.reject(format!("{canonical}; in-place path: {in_place}"));
                            }
                            match state {
                                SupportTriangleEdgeState::Unavailable => {
                                    match split_segment_encroached_by_support_edge(
                                        &mut working,
                                        &pending_triangle,
                                        ProtectedTriangles::indexed(
                                            &protection.triangles,
                                            &protection.index,
                                        ),
                                        &protected_edges,
                                        constraint_index as u32,
                                        &mut work,
                                    )? {
                                        Some(protected_splits) => {
                                            SupportTriangleEdgeState::RefinedSegment {
                                                protected_splits,
                                            }
                                        }
                                        None => SupportTriangleEdgeState::Unavailable,
                                    }
                                }
                                state => state,
                            }
                        }
                    }
                };
            let vanished = settle_suspended(&working, &mut protection, &mut support, suspended);
            match edge_state {
                SupportTriangleEdgeState::Ready => push_vanished(&mut pending, &vanished),
                SupportTriangleEdgeState::Unavailable => {
                    push_vanished(&mut pending, &vanished);
                    refinement_rejection = work.last_rejection().map(str::to_owned);
                }
                SupportTriangleEdgeState::Split {
                    triangles,
                    insertions,
                    protected_splits,
                } => {
                    tracing::info!(
                        event_code = "meshing.tetrahedron.facet_recovery.support_split",
                        constraint_index,
                        refinement_rank,
                        child_count = triangles.len(),
                        inserted_node_count = insertions.len(),
                        "facet support split"
                    );
                    apply_splits_with_current(
                        &mut protection,
                        &mut facets,
                        &mut support,
                        constraint_index as u32,
                        protected_splits,
                    );
                    refinement_rank += 1;
                    push_split(
                        &working,
                        &mut pending,
                        SupportSplit {
                            split: pending_triangle,
                            children: triangles,
                            vanished,
                            insertions: &insertions,
                        },
                        &protected_edges,
                        options.maximum_pending_support_triangles,
                        constraint_index as u32,
                    )?;
                    steiner_insertions.extend(insertions);
                    continue;
                }
                SupportTriangleEdgeState::RefinedSegment { protected_splits } => {
                    push_vanished(&mut pending, &vanished);
                    let split_span = tracing::info_span!(
                        "meshing.tetrahedron.facet_recovery.segment_split",
                        constraint_index,
                        refined_segment_node_count = working.steiner_node_count(),
                        protected_facet_split_count = protected_splits.len(),
                    );
                    let _split_guard = split_span.enter();
                    tracing::info!(
                        event_code = "meshing.tetrahedron.facet_recovery.segment_split",
                        constraint_index,
                        refined_segment_node_count = working.steiner_node_count(),
                        protected_facet_split_count = protected_splits.len(),
                        "facet recovery split a protected segment"
                    );
                    apply_splits_with_current(
                        &mut protection,
                        &mut facets,
                        &mut support,
                        constraint_index as u32,
                        protected_splits,
                    );
                    requeue_after_segment_split(
                        &mut working,
                        &mut pending,
                        pending_triangle,
                        &mut protected_edges,
                        options.maximum_pending_support_triangles,
                        constraint_index as u32,
                    )?;
                    continue;
                }
            }
            let triangle = pending_triangle.triangle;
            if !triangle_has_positive_area_on(
                working.topology(),
                triangle.node_identities,
                constraint_index as u32,
            )? {
                continue;
            }
            if !face_exists(
                working.topology(),
                triangle.node_identities,
                constraint_index as u32,
                &mut work,
            )? && !working.edit(|topology| {
                try_recover_facet_with_local_edge_flip(
                    topology,
                    triangle.node_identities,
                    &protected_edges,
                    &protection.faces,
                    constraint_index as u32,
                    &mut work,
                )
                .map(|recovered| (recovered, recovered))
            })? {
                // The facet cavity runs on the working topology first; the canonical provider
                // decides only when the in-place path declines and cannot show that the
                // provider declines too. The provider's topology then becomes the working
                // topology inside canonical_call.
                let cavity_insertions = match working.atomic(|working| {
                    let recovered = try_recover_facet_with_cavity_in_place(
                        working,
                        triangle.node_identities,
                        &mut protection.faces,
                        &protected_edges,
                        constraint_index as u32,
                        &mut work,
                    )?;
                    let changed = matches!(recovered, InPlaceCavity::Recovered(_));
                    Ok((recovered, changed))
                })? {
                    InPlaceCavity::Recovered(insertions) => Some(insertions),
                    // Rebuilding the whole complex for the canonical provider here would cost
                    // O(mesh) per declined facet and end in the same decline.
                    InPlaceCavity::CanonicalDeclines => {
                        let reason = work
                            .last_rejection()
                            .unwrap_or("no reason recorded")
                            .to_owned();
                        work.reject(format!(
                            "{reason}; the canonical cavity provider declines the same plan"
                        ));
                        None
                    }
                    InPlaceCavity::Declined => {
                        let in_place = work.last_rejection().map(str::to_owned);
                        let canonical = working.canonical_call(
                            constraint_index as u32,
                            &mut work,
                            |source, work| {
                                Ok(try_recover_facet_with_cavity(
                                    source,
                                    triangle.node_identities,
                                    &protection.triangles,
                                    constraint_index as u32,
                                    work,
                                )?
                                .map(|updated| {
                                    source.topology = updated.topology;
                                    updated.steiner_insertions
                                }))
                            },
                        )?;
                        if let (None, Some(in_place)) = (&canonical, in_place) {
                            let reason = work
                                .last_rejection()
                                .unwrap_or("no reason recorded")
                                .to_owned();
                            work.reject(format!("{reason}; in-place cavity path: {in_place}"));
                        }
                        canonical
                    }
                };
                if let Some(insertions) = cavity_insertions {
                    steiner_insertions.extend(insertions);
                } else {
                    if let Some(protected_splits) = split_segment_encroached_by_apex(
                        &mut working,
                        &pending_triangle,
                        ProtectedTriangles::indexed(&protection.triangles, &protection.index),
                        &protected_edges,
                        constraint_index as u32,
                        &mut work,
                    )? {
                        apply_splits_with_current(
                            &mut protection,
                            &mut facets,
                            &mut support,
                            constraint_index as u32,
                            protected_splits,
                        );
                        requeue_after_segment_split(
                            &mut working,
                            &mut pending,
                            pending_triangle,
                            &mut protected_edges,
                            options.maximum_pending_support_triangles,
                            constraint_index as u32,
                        )?;
                        continue;
                    }
                    let recovery_rejection = work.last_rejection().map(str::to_owned);
                    let interior_suspended = match interior_support_node(
                        working.topology(),
                        &pending_triangle,
                        &protected_edges,
                        constraint_index as u32,
                        refinement_rank,
                        &mut work,
                    )? {
                        Some((node, _, _)) => facet_delaunay::encroached_by_point(
                            working.topology(),
                            &support,
                            node.coordinates_m.canonical_value(),
                        ),
                        None => Vec::new(),
                    };
                    work.clear_rejection();
                    suspend(&mut protection, &interior_suspended);
                    let protected_faces = protection.ordered_faces();
                    let interior_context = || SupportRefinementContext {
                        protected_triangles: ProtectedTriangles::indexed(
                            &protection.triangles,
                            &protection.index,
                        ),
                        protected_faces: &protected_faces,
                        protected_face_set: &protection.faces,
                        protected_edges: &protected_edges,
                        constraint_index: constraint_index as u32,
                        refinement_rank,
                    };
                    let interior = match working.atomic(|working| {
                        let state = refine_support_triangle_interior_in_place(
                            working,
                            &pending_triangle,
                            interior_context(),
                            &mut work,
                        )?;
                        let changed = matches!(
                            state,
                            Some(
                                SupportTriangleEdgeState::Split { .. }
                                    | SupportTriangleEdgeState::RefinedSegment { .. }
                            )
                        );
                        Ok((state, changed))
                    })? {
                        Some(state) => state,
                        None => {
                            let in_place = work.last_rejection().map(str::to_owned);
                            let state = working.canonical_call(
                                constraint_index as u32,
                                &mut work,
                                |source, work| {
                                    refine_support_triangle_interior(
                                        source,
                                        &pending_triangle,
                                        interior_context(),
                                        work,
                                    )
                                },
                            )?;
                            if let (SupportTriangleEdgeState::Unavailable, Some(in_place)) =
                                (&state, in_place)
                            {
                                let reason = work
                                    .last_rejection()
                                    .unwrap_or("no reason recorded")
                                    .to_owned();
                                work.reject(format!(
                                    "{reason}; in-place interior path: {in_place}"
                                ));
                            }
                            state
                        }
                    };
                    let vanished = settle_suspended(
                        &working,
                        &mut protection,
                        &mut support,
                        interior_suspended,
                    );
                    if !matches!(interior, SupportTriangleEdgeState::Split { .. }) {
                        push_vanished(&mut pending, &vanished);
                    }
                    match interior {
                        SupportTriangleEdgeState::Split {
                            triangles,
                            insertions,
                            protected_splits,
                        } => {
                            tracing::info!(
                                event_code = "meshing.tetrahedron.facet_recovery.interior_split",
                                constraint_index,
                                refinement_rank,
                                child_count = triangles.len(),
                                inserted_node_count = insertions.len(),
                                "facet interior split"
                            );
                            apply_splits_with_current(
                                &mut protection,
                                &mut facets,
                                &mut support,
                                constraint_index as u32,
                                protected_splits,
                            );
                            refinement_rank += 1;
                            push_split(
                                &working,
                                &mut pending,
                                SupportSplit {
                                    split: pending_triangle,
                                    children: triangles,
                                    vanished,
                                    insertions: &insertions,
                                },
                                &protected_edges,
                                options.maximum_pending_support_triangles,
                                constraint_index as u32,
                            )?;
                            steiner_insertions.extend(insertions);
                            continue;
                        }
                        SupportTriangleEdgeState::RefinedSegment { protected_splits } => {
                            tracing::info!(
                                event_code = "meshing.tetrahedron.facet_recovery.segment_split",
                                constraint_index,
                                refined_segment_node_count = working.steiner_node_count(),
                                protected_facet_split_count = protected_splits.len(),
                                "facet recovery split a protected segment"
                            );
                            apply_splits_with_current(
                                &mut protection,
                                &mut facets,
                                &mut support,
                                constraint_index as u32,
                                protected_splits,
                            );
                            requeue_after_segment_split(
                                &mut working,
                                &mut pending,
                                pending_triangle,
                                &mut protected_edges,
                                options.maximum_pending_support_triangles,
                                constraint_index as u32,
                            )?;
                            continue;
                        }
                        SupportTriangleEdgeState::Ready | SupportTriangleEdgeState::Unavailable => {
                        }
                    }
                    if let Some(protected_splits) = split_segment_encroached_by_interior_node(
                        &mut working,
                        &pending_triangle,
                        ProtectedTriangles::indexed(&protection.triangles, &protection.index),
                        &protected_edges,
                        constraint_index as u32,
                        &mut work,
                    )? {
                        apply_splits_with_current(
                            &mut protection,
                            &mut facets,
                            &mut support,
                            constraint_index as u32,
                            protected_splits,
                        );
                        requeue_after_segment_split(
                            &mut working,
                            &mut pending,
                            pending_triangle,
                            &mut protected_edges,
                            options.maximum_pending_support_triangles,
                            constraint_index as u32,
                        )?;
                        continue;
                    }
                    let recovery_rejection =
                        work.last_rejection()
                            .unwrap_or(recovery_rejection.as_deref().unwrap_or(
                            "neither the protected flip nor cavity recovery admitted a candidate",
                        ));
                    let detail = refinement_rejection.map_or_else(
                        || recovery_rejection.to_owned(),
                        |refinement| {
                            format!(
                                "support refinement rejected: {refinement}; facet recovery rejected: {recovery_rejection}"
                            )
                        },
                    );
                    let coordinates = triangle.node_identities.map(|identity| {
                        node_index(working.topology(), identity).map(|index| {
                            working.topology().nodes()[index]
                                .coordinates_m
                                .canonical_value()
                        })
                    });
                    return Err(error(
                        DelaunayFacetRecoveryErrorKind::UnsatisfiableConstraint,
                        Some(constraint_index as u32),
                        format!(
                            "facet support {:?} at {coordinates:?} is absent and recovery rejected every candidate: {detail}",
                            triangle.node_identities,
                        ),
                    ));
                }
            }
            protection.insert(triangle);
            support.push(triangle);
        }
        facets.push(DelaunayRecoveredFacet {
            constraint_index: constraint_index as u32,
            triangles: support,
        });
    }
    steiner_insertions.sort_by_key(|insertion| {
        (
            insertion.constraint_index,
            insertion.support_node_identities,
            insertion.insertion_round,
            insertion.candidate_rank,
            insertion.node_identity,
        )
    });
    let (topology, recovered_segments) = working.finish(&work)?;
    let recovery = DelaunayFacetRecovery {
        segment_recovery,
        recovered_segments,
        topology,
        facets,
        steiner_insertions,
    };
    Ok(recovery)
}

/// Applies protected-facet changes to every recovered facet, including the triangles the current
/// constraint has recovered so far.
fn apply_splits_with_current(
    protection: &mut FacetProtection,
    facets: &mut Vec<DelaunayRecoveredFacet>,
    support: &mut Vec<DelaunayRecoveredFacetTriangle>,
    constraint_index: u32,
    splits: Vec<super::conforming_split::ProtectedFacetSplit>,
) {
    facets.push(DelaunayRecoveredFacet {
        constraint_index,
        triangles: std::mem::take(support),
    });
    protection.apply_splits(facets, splits);
    *support = facets.pop().expect("current facet").triangles;
}

pub(super) fn support_edge_exists(
    topology: &impl TetrahedralTopology,
    endpoints: [StableDigest; 2],
) -> bool {
    let [Some(first), Some(second)] = endpoints.map(|id| topology.node_index(id)) else {
        return false;
    };
    topology.has_edge([first, second])
}

/// Lifts the protection of the current facet's recovered triangles that the next refinement
/// step can encroach (see [`facet_delaunay`]).
fn suspend(protection: &mut FacetProtection, triangles: &[DelaunayRecoveredFacetTriangle]) {
    for triangle in triangles {
        protection.remove(*triangle);
    }
}

/// Protects again each suspended triangle whose face survived the step. The others leave the
/// current facet's recovered support and are returned.
fn settle_suspended(
    working: &FacetRecoveryWorking,
    protection: &mut FacetProtection,
    support: &mut Vec<DelaunayRecoveredFacetTriangle>,
    suspended: Vec<DelaunayRecoveredFacetTriangle>,
) -> Vec<DelaunayRecoveredFacetTriangle> {
    let mut vanished = Vec::new();
    for triangle in suspended {
        let [Some(a), Some(b), Some(c)] = triangle
            .node_identities
            .map(|identity| working.topology().node_index(identity))
        else {
            vanished.push(triangle);
            continue;
        };
        if working.topology().face_incidence([a, b, c]).is_empty() {
            vanished.push(triangle);
        } else {
            protection.insert(triangle);
        }
    }
    support.retain(|triangle| !vanished.contains(triangle));
    vanished
}

/// Returns triangles that a step removed without a node in their circumcircle to the pending
/// support as they are.
fn push_vanished(
    pending: &mut VecDeque<PendingSupportTriangle>,
    vanished: &[DelaunayRecoveredFacetTriangle],
) {
    for triangle in vanished.iter().rev() {
        pending.push_front(PendingSupportTriangle {
            triangle: *triangle,
            lineage_support: triangle.node_identities,
        });
    }
}

/// Returns `pending_triangle` to the queue after a recovered segment edge was split, places the
/// split nodes on the unrecovered support and makes the refined segment intervals the protected
/// edges.
///
/// `protected_edges` holds the intervals of every chain as of the previous requeue. The working
/// state logs each split since then, so the new nodes and the changed intervals come from that
/// log; a canonical provider that replaced the segments, or a logged node that a chain already
/// held, makes this rebuild from every segment instead, with the same result.
fn requeue_after_segment_split(
    working: &mut FacetRecoveryWorking,
    pending: &mut VecDeque<PendingSupportTriangle>,
    pending_triangle: PendingSupportTriangle,
    protected_edges: &mut Vec<[StableDigest; 2]>,
    maximum_pending: u64,
    constraint_index: u32,
) -> Result<(), DelaunayFacetRecoveryError> {
    pending.push_front(pending_triangle);
    let logged = working.drain_segment_splits();
    let nodes = match logged
        .as_deref()
        .and_then(|splits| logged_segment_split_nodes(working, splits))
    {
        Some(nodes) => {
            let splits = logged.as_deref().unwrap_or_default();
            update_protected_edges(working, protected_edges, splits);
            nodes
        }
        None => {
            let nodes = segment_split_nodes(working, protected_edges);
            *protected_edges =
                super::support_refinement::recovered_segment_edges_of(&working.segments);
            nodes
        }
    };
    insert_segment_split_nodes(
        working,
        pending,
        &nodes,
        protected_edges,
        maximum_pending,
        constraint_index,
    )
}

/// Makes the sorted `protected_edges` match the maintained segment intervals on every interval
/// that a logged split touched; the other intervals did not change since the previous requeue.
pub(super) fn update_protected_edges(
    working: &FacetRecoveryWorking,
    protected_edges: &mut Vec<[StableDigest; 2]>,
    splits: &[LoggedSegmentSplit],
) {
    let mut touched = splits
        .iter()
        .flat_map(|split| {
            [
                [split.left, split.right],
                [split.left, split.identity],
                [split.identity, split.right],
            ]
        })
        .map(|mut edge| {
            edge.sort_unstable();
            edge
        })
        .collect::<Vec<_>>();
    touched.sort_unstable();
    touched.dedup();
    for edge in touched {
        let present = working.segment_edge_count(&edge) > 0;
        match protected_edges.binary_search(&edge) {
            Ok(index) if !present => {
                protected_edges.remove(index);
            }
            Err(index) if present => protected_edges.insert(index, edge),
            _ => {}
        }
    }
}

/// [`segment_split_nodes`] from the split log: only the chains that a logged split touched hold
/// nodes that are new since the previous requeue, and a node is new exactly when every chain
/// occurrence of it was logged. `None` when a logged node was already on a chain before (the
/// caller then rebuilds from every segment).
pub(super) fn logged_segment_split_nodes(
    working: &FacetRecoveryWorking,
    splits: &[LoggedSegmentSplit],
) -> Option<Vec<(StableDigest, [StableDigest; 2])>> {
    let mut occurrences = std::collections::BTreeMap::<StableDigest, u32>::new();
    for split in splits {
        *occurrences.entry(split.identity).or_default() += 1;
    }
    if occurrences
        .iter()
        .any(|(identity, count)| working.segment_node_count(identity) != *count)
    {
        return None;
    }
    let mut touched = splits
        .iter()
        .map(|split| split.segment_index)
        .collect::<Vec<_>>();
    touched.sort_unstable();
    touched.dedup();
    let mut nodes = Vec::new();
    for segment_index in touched {
        chain_split_nodes(
            &working.segments[segment_index].nodes,
            |identity| !occurrences.contains_key(identity),
            &mut nodes,
        );
    }
    Some(nodes)
}

/// Each node that is not on a chain of `previous_edges`, in segment and chain order, with the
/// edge it split: between the last node already placed before it and the next node that existed
/// before the split.
pub(super) fn segment_split_nodes(
    working: &FacetRecoveryWorking,
    previous_edges: &[[StableDigest; 2]],
) -> Vec<(StableDigest, [StableDigest; 2])> {
    let previous_nodes = previous_edges
        .iter()
        .flatten()
        .copied()
        .collect::<std::collections::BTreeSet<_>>();
    let mut nodes = Vec::new();
    for segment in &working.segments {
        chain_split_nodes(
            &segment.nodes,
            |identity| previous_nodes.contains(identity),
            &mut nodes,
        );
    }
    nodes
}

fn chain_split_nodes(
    chain: &[crate::cdt::DelaunayRecoveredSegmentNode],
    previous: impl Fn(&StableDigest) -> bool,
    nodes: &mut Vec<(StableDigest, [StableDigest; 2])>,
) {
    let mut placed = None;
    for (index, entry) in chain.iter().enumerate() {
        if previous(&entry.identity) {
            placed = Some(entry.identity);
            continue;
        }
        let next = chain[index + 1..]
            .iter()
            .find(|later| previous(&later.identity));
        if let (Some(left), Some(right)) = (placed, next) {
            nodes.push((entry.identity, [left, right.identity]));
        }
        placed = Some(entry.identity);
    }
}

/// Places the nodes that a segment split added on the current facet's unrecovered support: a
/// split node on the facet boundary enters the pending triangles by the same 2D Bowyer-Watson
/// step as a facet Steiner node, so no pending triangle keeps an edge that is no longer a
/// segment interval. Nodes off the pending triangles are skipped. `refined_edges` is sorted.
fn insert_segment_split_nodes(
    working: &FacetRecoveryWorking,
    pending: &mut VecDeque<PendingSupportTriangle>,
    nodes: &[(StableDigest, [StableDigest; 2])],
    refined_edges: &[[StableDigest; 2]],
    maximum_pending: u64,
    constraint_index: u32,
) -> Result<(), DelaunayFacetRecoveryError> {
    if nodes.is_empty() {
        return Ok(());
    }
    let region = pending.drain(..).collect::<Vec<_>>();
    let Some(triangles) = facet_delaunay::insert_segment_nodes(
        working.topology(),
        region.clone(),
        nodes,
        refined_edges,
    ) else {
        pending.extend(region);
        return Ok(());
    };
    if triangles.len() as u64 > maximum_pending {
        return Err(resource(
            constraint_index,
            "facet support queue exceeded its configured triangle limit",
        ));
    }
    pending.extend(triangles);
    Ok(())
}

/// A split support triangle, the children the split made, the recovered triangles the step
/// removed and the Steiner insertions that made the split.
struct SupportSplit<'a> {
    split: PendingSupportTriangle,
    children: Vec<PendingSupportTriangle>,
    vanished: Vec<DelaunayRecoveredFacetTriangle>,
    insertions: &'a [DelaunayFacetSteinerInsertion],
}

/// Queues the support that replaces a split support triangle. The split's new nodes are inserted
/// into the facet's unrecovered triangles (the split triangle, the recovered triangles the step
/// removed and the pending ones) by 2D Bowyer-Watson steps, so the pending support matches the
/// facet triangulation that the 3D Delaunay insertion produced and fan splits leave no slivers.
/// A split without new nodes, or a cavity that is not star-shaped from its node, keeps the
/// split's own children.
fn push_split(
    working: &FacetRecoveryWorking,
    pending: &mut VecDeque<PendingSupportTriangle>,
    support: SupportSplit<'_>,
    protected_edges: &[[StableDigest; 2]],
    maximum_pending: u64,
    constraint_index: u32,
) -> Result<(), DelaunayFacetRecoveryError> {
    let SupportSplit {
        split,
        children,
        vanished,
        insertions,
    } = support;
    if !insertions.is_empty() {
        let mut region = Vec::with_capacity(pending.len() + vanished.len() + 1);
        region.push(PendingSupportTriangle {
            triangle: split.triangle,
            lineage_support: split.lineage_support,
        });
        region.extend(vanished.iter().map(|triangle| PendingSupportTriangle {
            triangle: *triangle,
            lineage_support: triangle.node_identities,
        }));
        region.extend(pending.iter().map(|entry| PendingSupportTriangle {
            triangle: entry.triangle,
            lineage_support: entry.lineage_support,
        }));
        let nodes = insertions
            .iter()
            .map(|insertion| insertion.node_identity)
            .collect::<Vec<_>>();
        if let Some(triangles) =
            facet_delaunay::insert_nodes(working.topology(), region, &nodes, protected_edges)
        {
            if triangles.len() as u64 > maximum_pending {
                return Err(resource(
                    constraint_index,
                    "facet support queue exceeded its configured triangle limit",
                ));
            }
            pending.clear();
            pending.extend(triangles);
            return Ok(());
        }
        // The cavity is not star-shaped from a node: keep the split's own children.
        push_vanished(pending, &vanished);
    }
    ensure_pending_capacity(pending, children.len(), maximum_pending, constraint_index)?;
    for triangle in children.into_iter().rev() {
        pending.push_front(triangle);
    }
    Ok(())
}
