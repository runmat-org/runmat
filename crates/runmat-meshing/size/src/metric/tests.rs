use super::*;

#[test]
fn resolver_conservatively_intersects_only_incident_contributions() {
    let edge = id(PersistentEntityKind::Edge, "edge");
    let face = id(PersistentEntityKind::Face, "face");
    let region = id(PersistentEntityKind::Region, "region");
    let unit = MetricTensor3::isotropic_length_m(1.0).unwrap();
    let request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: unit,
        maximum_grading_ratio: 1.25,
        contributions: vec![
            MetricContribution {
                source: MetricSourceKind::Region,
                scope: MetricContributionScope::Region {
                    region_id: region.clone(),
                },
                metric: unit,
            },
            MetricContribution {
                source: MetricSourceKind::Curve,
                scope: MetricContributionScope::Entity {
                    entity_id: edge.clone(),
                },
                metric: MetricTensor3 {
                    xx: 4.0,
                    yy: 1.0,
                    zz: 1.0,
                    xy: 0.0,
                    xz: 0.0,
                    yz: 0.0,
                },
            },
            MetricContribution {
                source: MetricSourceKind::Face,
                scope: MetricContributionScope::Entity { entity_id: face },
                metric: unit,
            },
        ],
        cells_across_gap: None,
    };
    let resolver = ResolvedMetricField::new(&request).unwrap();
    let resolved = resolver.resolve(&BTreeSet::from([edge, region])).unwrap();
    assert_eq!(resolved.metric.xx, 4.0);
    assert_eq!(resolved.metric.yy, 1.0);
    assert_eq!(resolved.metric.zz, 1.0);
    assert_eq!(
        resolved.active_sources,
        vec![
            MetricSourceKind::Global,
            MetricSourceKind::Region,
            MetricSourceKind::Curve,
        ]
    );
    assert_eq!(resolved.clipped_contribution_count, 0);
    assert_eq!(resolved.rejected_contribution_count, 0);
    assert_eq!(resolved.applied_contribution_count, 2);
}

#[test]
fn contract_rejects_duplicate_and_ambiguous_global_contributions() {
    let unit = MetricTensor3::isotropic_length_m(1.0).unwrap();
    let contribution = MetricContribution {
        source: MetricSourceKind::Curve,
        scope: MetricContributionScope::Entity {
            entity_id: id(PersistentEntityKind::Edge, "edge"),
        },
        metric: unit,
    };
    let mut request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: unit,
        maximum_grading_ratio: 1.25,
        contributions: vec![contribution.clone(), contribution],
        cells_across_gap: None,
    };
    assert_eq!(
        request.validate().unwrap_err().field,
        "metric contributions"
    );

    request.contributions = vec![MetricContribution {
        source: MetricSourceKind::Global,
        scope: MetricContributionScope::Entity {
            entity_id: id(PersistentEntityKind::Edge, "edge"),
        },
        metric: unit,
    }];
    assert_eq!(
        request.validate().unwrap_err().field,
        "metric contribution source"
    );
}

#[test]
fn request_intersects_and_canonicalizes_derived_contributions() {
    let edge_a = id(PersistentEntityKind::Edge, "edge-a");
    let edge_b = id(PersistentEntityKind::Edge, "edge-b");
    let unit = MetricTensor3::isotropic_length_m(1.0).unwrap();
    let request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: unit,
        maximum_grading_ratio: 1.25,
        contributions: Vec::new(),
        cells_across_gap: None,
    };
    let contribution = |entity_id| MetricContribution {
        source: MetricSourceKind::Curve,
        scope: MetricContributionScope::Entity { entity_id },
        metric: unit,
    };

    let resolved = request
        .intersect_contributions([
            contribution(edge_b),
            contribution(edge_a.clone()),
            contribution(edge_a),
        ])
        .unwrap();

    assert_eq!(resolved.contributions.len(), 2);
    let MetricContributionScope::Entity { entity_id: first } = &resolved.contributions[0].scope
    else {
        panic!("derived curve contribution must remain entity-scoped")
    };
    let MetricContributionScope::Entity { entity_id: second } = &resolved.contributions[1].scope
    else {
        panic!("derived curve contribution must remain entity-scoped")
    };
    assert!(first < second);
}

fn id(kind: PersistentEntityKind, source: &str) -> PersistentEntityId {
    PersistentEntityId::new(kind, source.into(), vec!["root".into()])
}

#[test]
fn uniform_resolution_is_entity_independent_and_scoped_requests_cannot_claim_it() {
    let mut request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: MetricTensor3 {
            xx: 4.0,
            yy: 3.0,
            zz: 2.0,
            xy: 0.2,
            xz: 0.1,
            yz: -0.1,
        },
        maximum_grading_ratio: 1.0,
        contributions: Vec::new(),
        cells_across_gap: None,
    };
    let region = id(PersistentEntityKind::Region, "region");
    let field = ResolvedMetricField::new(&request).unwrap();
    assert_eq!(
        field.uniform_evaluation().unwrap().unwrap(),
        field.resolve(&BTreeSet::from([region.clone()])).unwrap()
    );
    request.contributions.push(MetricContribution {
        source: MetricSourceKind::Region,
        scope: MetricContributionScope::Region { region_id: region },
        metric: request.global_metric,
    });
    assert!(ResolvedMetricField::new(&request)
        .unwrap()
        .uniform_evaluation()
        .unwrap()
        .is_none());
    request.maximum_grading_ratio = 0.9;
    assert!(ResolvedMetricField::new(&request).is_err());
}

// witness: FEA-SHARED-RESOURCES-001/bounded_local_search @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: Up to4096 applicable scopes preserve every source count while repeated physical
//   tensors leave density unchanged, for diagonal and non-diagonal inputs. This finite component
//   family does not qualify arbitrary spatial metric fields or complete CAD/study cost.
#[test]
fn topology_multiplicity_preserves_density_and_all_constraint_provenance() {
    for tensor in [
        MetricTensor3::isotropic_length_m(0.125).unwrap(),
        MetricTensor3 {
            xx: 4.0,
            yy: 3.0,
            zz: 2.0,
            xy: 0.5,
            xz: 0.25,
            yz: -0.125,
        },
    ] {
        let mut request = MetricFieldRequest {
            wall_layers: Vec::new(),
            entity_supports: Vec::new(),
            located_sources: Vec::new(),
            combination: MetricCombinationRule::MostRestrictiveIntersection,
            global_metric: MetricTensor3::isotropic_length_m(1.0).unwrap(),
            maximum_grading_ratio: 1.5,
            contributions: Vec::new(),
            cells_across_gap: None,
        };
        let mut incident = BTreeSet::new();
        let mut reference = None;
        for count in [1, 16, 4096] {
            while request.contributions.len() < count {
                let entity = id(
                    PersistentEntityKind::Face,
                    &format!("face-{:05}", request.contributions.len()),
                );
                incident.insert(entity.clone());
                request.contributions.push(MetricContribution {
                    source: MetricSourceKind::Face,
                    scope: MetricContributionScope::Entity { entity_id: entity },
                    metric: tensor,
                });
            }
            let evaluation = ResolvedMetricField::new(&request)
                .unwrap()
                .resolve(&incident)
                .unwrap();
            assert_eq!(evaluation.applied_contribution_count, count as u32);
            if let Some(expected) = reference {
                assert_eq!(evaluation.metric, expected);
            } else {
                reference = Some(evaluation.metric);
            }
        }
    }
}

// witness: FEA-SHARED-RESOURCES-001/bounded_local_search @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: Diagonal maxima with equal cross terms and conservative sums for distinct
//   noncommuting tensors preserve sampled directional constraints and exact duplicate identity.
//   This is not a minimum-volume anisotropic intersection or an arbitrary floating-point proof.
#[test]
fn tensor_intersection_preserves_each_direction_and_equal_cross_terms() {
    let a = MetricTensor3 {
        xx: 4.0,
        yy: 3.0,
        zz: 2.0,
        xy: 0.5,
        xz: 0.25,
        yz: -0.125,
    };
    for b in [
        a,
        MetricTensor3 {
            xx: 8.0,
            yy: 2.0,
            zz: 5.0,
            ..a
        },
        MetricTensor3 {
            xy: -0.5,
            xz: -0.25,
            yz: 0.125,
            ..a
        },
    ] {
        let combined = intersection::intersect(a, b).unwrap();
        for x in -3..=3 {
            for y in -3..=3 {
                for z in -3..=3 {
                    let v = [x as f64, y as f64, z as f64];
                    let density = |m: MetricTensor3| {
                        m.xx * v[0] * v[0]
                            + m.yy * v[1] * v[1]
                            + m.zz * v[2] * v[2]
                            + 2.0 * (m.xy * v[0] * v[1] + m.xz * v[0] * v[2] + m.yz * v[1] * v[2])
                    };
                    assert!(density(combined) >= density(a));
                    assert!(density(combined) >= density(b));
                }
            }
        }
        if a == b {
            assert_eq!(combined, a);
        }
    }
}

// witness: FEA-SHARED-RESOURCES-001/bounded_local_search @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: Compact scope lookup matches exhaustive incident selection across source groups and
//   sparse incident sets. This preserves canonical selection; whole-stage allocation, cancellation
//   and native scaling require separate evidence.
#[test]
fn compact_scope_index_matches_exhaustive_incident_selection() {
    let unit = MetricTensor3::isotropic_length_m(1.0).unwrap();
    let mut request = MetricFieldRequest {
        wall_layers: Vec::new(),
        entity_supports: Vec::new(),
        located_sources: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: unit,
        maximum_grading_ratio: 1.5,
        contributions: Vec::new(),
        cells_across_gap: None,
    };
    for source in [
        MetricSourceKind::Region,
        MetricSourceKind::Curve,
        MetricSourceKind::Face,
    ] {
        for n in 0..128 {
            request.contributions.push(MetricContribution {
                source,
                scope: MetricContributionScope::Entity {
                    entity_id: id(PersistentEntityKind::Face, &format!("face-{n:03}")),
                },
                metric: unit,
            });
        }
    }
    let index = index::ContributionIndex::new(&request);
    for stride in [1, 3, 17, 200] {
        let incident = (0..150)
            .step_by(stride)
            .map(|n| id(PersistentEntityKind::Face, &format!("face-{n:03}")))
            .collect::<BTreeSet<_>>();
        let expected = request
            .contributions
            .iter()
            .enumerate()
            .filter_map(|(i, c)| {
                let entity = match &c.scope {
                    MetricContributionScope::Entity { entity_id } => entity_id,
                    MetricContributionScope::Region { region_id } => region_id,
                };
                incident.contains(entity).then_some(i)
            })
            .collect::<Vec<_>>();
        assert_eq!(index.applicable(&request, &incident), expected);
    }
}

fn graded_request(
    ratio: f64,
    supported: bool,
) -> (MetricFieldRequest, PersistentEntityId, PersistentEntityId) {
    let edge = id(PersistentEntityKind::Edge, "edge");
    let face = id(PersistentEntityKind::Face, "face");
    let request = MetricFieldRequest {
        wall_layers: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: MetricTensor3::isotropic_length_m(10.0).unwrap(),
        maximum_grading_ratio: ratio,
        located_sources: Vec::new(),
        contributions: vec![MetricContribution {
            source: MetricSourceKind::Proximity,
            scope: MetricContributionScope::Entity {
                entity_id: edge.clone(),
            },
            metric: MetricTensor3::isotropic_length_m(0.1).unwrap(),
        }],
        entity_supports: if supported {
            vec![MetricEntitySupport {
                entity_id: edge.clone(),
                points_m: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            }]
        } else {
            Vec::new()
        },
        cells_across_gap: None,
    };
    (request, edge, face)
}

fn length_at(
    resolver: &ResolvedMetricField,
    scope: &BTreeSet<PersistentEntityId>,
    point: [f64; 3],
) -> f64 {
    let constant = resolver.resolve_constant(scope).unwrap().metric;
    let local = resolver.local_sources(scope).unwrap();
    resolver
        .evaluate_graded(constant, &local, point)
        .unwrap()
        .xx
        .sqrt()
        .recip()
}

#[test]
fn supported_edge_sizing_is_fine_at_the_edge_and_coarsens_with_distance() {
    let (request, edge, face) = graded_request(1.3, true);
    let resolver = ResolvedMetricField::new(&request).unwrap();
    let scope = BTreeSet::from([edge, face]);
    assert_eq!(resolver.resolve_constant(&scope).unwrap().metric.xx, 0.01);
    let at_edge = length_at(&resolver, &scope, [0.5, 0.0, 0.0]);
    let near = length_at(&resolver, &scope, [0.5, 1.0, 0.0]);
    let far = length_at(&resolver, &scope, [0.5, 100.0, 0.0]);
    assert!((at_edge - 0.1).abs() < 1e-12);
    assert!((near - (0.1 + 0.3 * (1.0 - 0.1))).abs() < 1e-9);
    // Full strength across the element layer touching the edge.
    let layer = length_at(&resolver, &scope, [0.5, 0.1, 0.0]);
    assert!((layer - 0.1).abs() < 1e-12);
    // Capped by the uniform part: never coarser than the global size.
    assert!((far - 10.0).abs() < 1e-9);
    // Distance to the support segment, including past its end.
    let past_end = length_at(&resolver, &scope, [3.0, 0.0, 0.0]);
    assert!((past_end - (0.1 + 0.3 * (2.0 - 0.1))).abs() < 1e-9);
}

#[test]
fn unsupported_or_ungraded_edge_sizing_applies_uniformly() {
    for (ratio, supported) in [(1.3, false), (1.0, true)] {
        let (request, edge, face) = graded_request(ratio, supported);
        let resolver = ResolvedMetricField::new(&request).unwrap();
        let scope = BTreeSet::from([edge, face]);
        let far = length_at(&resolver, &scope, [0.5, 100.0, 0.0]);
        assert!(
            (far - 0.1).abs() < 1e-12,
            "ratio {ratio} supported {supported}"
        );
    }
}

#[test]
fn entity_supports_must_be_ordered_finite_edges_or_vertices() {
    let (mut request, _, face) = graded_request(1.3, true);
    request.entity_supports[0].points_m[0][1] = f64::NAN;
    assert!(request.validate().is_err());
    let (mut request, _, _) = graded_request(1.3, true);
    request.entity_supports[0].entity_id = face;
    assert!(request.validate().is_err());
    let (mut request, _, _) = graded_request(1.3, true);
    request
        .entity_supports
        .push(request.entity_supports[0].clone());
    assert!(request.validate().is_err());
}

// witness: FEA-SHARED-RESOURCES-001/bounded_local_search @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: A face that does not bound a supported edge receives that edge's sizing graded by
//   distance through `evaluate_at`, the same size an interior volume point at that location
//   receives, and keeps its own uniform size far from the support. This local fixture does not
//   discharge original-model meshing, physical quality, resource or scientific gates.
#[test]
fn every_scope_receives_entity_local_sizing_graded_by_distance() {
    let (request, edge, face) = graded_request(1.3, true);
    let resolver = ResolvedMetricField::new(&request).unwrap();
    let face_only = BTreeSet::from([face]);
    let constant = resolver.resolve_constant(&face_only).unwrap().metric;
    assert_eq!(constant.xx, 0.01, "the face does not bound the edge");
    let face_length = |point| {
        resolver
            .evaluate_at(constant, &[], point)
            .unwrap()
            .xx
            .sqrt()
            .recip()
    };
    let volume_length = |point| {
        resolver
            .evaluate_graded(constant, &resolver.all_local_sources().unwrap(), point)
            .unwrap()
            .xx
            .sqrt()
            .recip()
    };
    for point in [
        [0.5, 0.0, 0.0],
        [0.5, 1.0, 0.0],
        [3.0, 0.0, 0.0],
        [0.5, 100.0, 0.0],
    ] {
        assert_eq!(face_length(point), volume_length(point));
    }
    assert!((face_length([0.5, 1.0, 0.0]) - (0.1 + 0.3 * (1.0 - 0.1))).abs() < 1e-9);
    assert!((face_length([0.5, 100.0, 0.0]) - 10.0).abs() < 1e-9);
    // Incident scopes evaluate the same field.
    let incident = BTreeSet::from([edge, face_only.into_iter().next().unwrap()]);
    let incident_constant = resolver.resolve_constant(&incident).unwrap().metric;
    assert_eq!(
        resolver
            .evaluate_at(incident_constant, &[], [0.5, 1.0, 0.0])
            .unwrap(),
        resolver
            .evaluate_graded(
                incident_constant,
                &resolver.local_sources(&incident).unwrap(),
                [0.5, 1.0, 0.0]
            )
            .unwrap()
    );
}

/// Deterministic pseudo-random values in [0, 1).
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn point(&mut self, span: f64) -> [f64; 3] {
        [self.next() * span, self.next() * span, self.next() * span]
    }
}

/// A request with `edges` short supported edges and `located` gap sources (every fourth one
/// with a long sampled support) scattered through a cube of side `span` metres.
fn scattered_request(edges: usize, located: usize, ratio: f64, span: f64) -> MetricFieldRequest {
    let mut random = Lcg(7);
    let mut contributions = Vec::new();
    let mut entity_supports = Vec::new();
    for index in 0..edges {
        let entity_id = id(PersistentEntityKind::Edge, &format!("edge-{index:06}"));
        let start = random.point(span);
        let end = [
            start[0] + 0.02 * span * random.next(),
            start[1] + 0.02 * span * random.next(),
            start[2],
        ];
        contributions.push(MetricContribution {
            source: MetricSourceKind::Curve,
            scope: MetricContributionScope::Entity {
                entity_id: entity_id.clone(),
            },
            metric: MetricTensor3::isotropic_length_m(span * (0.001 + 0.01 * random.next()))
                .unwrap(),
        });
        entity_supports.push(MetricEntitySupport {
            entity_id,
            points_m: vec![start, end],
        });
    }
    let mut located_sources = (0..located)
        .map(|index| {
            let start = random.point(span);
            let count = if index % 4 == 0 { 300 } else { 3 };
            let step = 0.3 * span / count as f64;
            LocatedMetricSource {
                source: MetricSourceKind::Proximity,
                entity_id: id(PersistentEntityKind::Edge, &format!("gap-{index:06}")),
                metric: MetricTensor3::isotropic_length_m(span * (0.0005 + 0.002 * random.next()))
                    .unwrap(),
                samples: (0..count)
                    .map(|sample| LocatedMetricSample {
                        point_m: [
                            start[0] + step * sample as f64,
                            start[1] + 0.1 * span * (sample as f64 * 0.05).sin(),
                            start[2],
                        ],
                        size_scale: 1.0 + 20.0 * random.next(),
                    })
                    .collect(),
            }
        })
        .collect::<Vec<_>>();
    canonicalize_located(&mut located_sources);
    contributions.sort_by(compare_contributions);
    MetricFieldRequest {
        wall_layers: Vec::new(),
        combination: MetricCombinationRule::MostRestrictiveIntersection,
        global_metric: MetricTensor3::isotropic_length_m(0.05 * span).unwrap(),
        maximum_grading_ratio: ratio,
        contributions,
        entity_supports,
        located_sources,
        cells_across_gap: None,
    }
}

// The spatial index over request-wide sources and the chunked located-support search are
// accelerations only: `evaluate_at` must return bit-for-bit the tensor of the plain scan
// (`evaluate_graded` over every source, which visits each chunk), or meshes would change.
#[test]
fn indexed_evaluation_matches_the_full_scan_bit_for_bit() {
    for ratio in [1.3, 2.5] {
        let request = scattered_request(600, 120, ratio, 1.0);
        let resolver = ResolvedMetricField::new(&request).unwrap();
        assert!(resolver.entity_local_tree.is_some());
        let all = resolver.all_local_sources().unwrap();
        let scope = BTreeSet::from([
            id(PersistentEntityKind::Edge, "edge-000003"),
            id(PersistentEntityKind::Edge, "edge-000077"),
        ]);
        let scope_sources = resolver.local_sources(&scope).unwrap();
        let with_scope = all
            .iter()
            .chain(&scope_sources)
            .cloned()
            .collect::<Vec<_>>();
        let constants = [
            request.global_metric,
            MetricTensor3::isotropic_length_m(0.004).unwrap(),
            resolver.resolve_constant(&scope).unwrap().metric,
        ];
        let mut random = Lcg(11);
        let mut tightened = 0;
        for _ in 0..1500 {
            let point = random.point(1.2);
            for constant in constants {
                let indexed = resolver.evaluate_at(constant, &[], point).unwrap();
                assert_eq!(
                    indexed,
                    resolver.evaluate_graded(constant, &all, point).unwrap()
                );
                tightened += usize::from(indexed != constant);
                assert_eq!(
                    resolver
                        .evaluate_at(constant, &scope_sources, point)
                        .unwrap(),
                    resolver
                        .evaluate_graded(constant, &with_scope, point)
                        .unwrap()
                );
            }
        }
        assert!(tightened > 100, "the fixture must exercise local sizing");
    }
}

// A dense field of repeated features: most queries lie inside many sources' bounds (bound
// distance zero), so ties between equal bounds decide the draw order. The nearest-first draw
// must still return the tensor of the full scan bit for bit.
#[test]
fn nearest_first_draw_matches_the_full_scan_in_a_dense_field() {
    let request = scattered_request(4_000, 400, 1.3, 0.2);
    let resolver = ResolvedMetricField::new(&request).unwrap();
    let all = resolver.all_local_sources().unwrap();
    let mut random = Lcg(23);
    let mut tightened = 0;
    for _ in 0..1500 {
        let point = random.point(0.25);
        // A rotated anisotropic tensor (lengths about 3.5, 7.4 and 38 mm), whose row-sum reach
        // (88 mm) is more than twice its coarsest length.
        let anisotropic = MetricTensor3 {
            xx: 6.0e4,
            yy: 4.0e4,
            zz: 7.0e2,
            xy: 3.0e4,
            xz: 1.0e2,
            yz: -1.0e2,
        };
        for constant in [
            request.global_metric,
            MetricTensor3::isotropic_length_m(0.03).unwrap(),
            anisotropic,
        ] {
            let indexed = resolver.evaluate_at(constant, &[], point).unwrap();
            assert_eq!(
                indexed,
                resolver.evaluate_graded(constant, &all, point).unwrap()
            );
            tightened += usize::from(indexed != constant);
        }
    }
    assert!(tightened > 1000, "the fixture must exercise local sizing");
}

#[test]
fn chunked_located_size_equals_the_segment_scan() {
    let request = scattered_request(0, 40, 1.3, 1.0);
    let mut random = Lcg(3);
    let mut checked = 0;
    for (source, chunks) in request.located_sources.iter().map(|source| {
        let chunks = located::chunks(&source.samples);
        (source, chunks)
    }) {
        if chunks.is_empty() {
            continue;
        }
        let size = source.metric.conservative_minimum_length_m().unwrap();
        for slope in [0.3, 1.5] {
            for _ in 0..200 {
                let point = random.point(1.0);
                let exact = located::located_size(&source.samples, size, slope, point);
                let unbounded = located::located_size_within(
                    &source.samples,
                    &chunks,
                    size,
                    slope,
                    point,
                    f64::INFINITY,
                );
                assert_eq!(unbounded, exact);
                let cutoff = exact * (0.5 + random.next());
                let bounded = located::located_size_within(
                    &source.samples,
                    &chunks,
                    size,
                    slope,
                    point,
                    cutoff,
                );
                if exact <= cutoff {
                    assert_eq!(bounded, exact);
                } else {
                    assert!(bounded > cutoff);
                }
                checked += 1;
            }
        }
    }
    assert!(checked > 1000);
}

// Complexity guard on a scaled case: 40,000 request-wide edge sources and 20,000 queries, with
// the grading of a 2.5 ratio. The full scan tests every source at every query (8e8 tests); the
// index returns only the sources near each query.
#[test]
fn evaluation_cost_does_not_grow_with_far_away_sources() {
    let request = scattered_request(40_000, 0, 2.5, 1.0);
    let resolver = ResolvedMetricField::new(&request).unwrap();
    let tree = resolver.entity_local_tree.as_ref().unwrap();
    let reach = coarsest_length_bound_for_test(request.global_metric);
    let mut random = Lcg(5);
    let mut visited = 0usize;
    let started = std::time::Instant::now();
    for _ in 0..20_000 {
        let point = random.point(1.0);
        visited += tree.candidates(point, reach).len();
        resolver
            .evaluate_at(request.global_metric, &[], point)
            .unwrap();
    }
    let elapsed = started.elapsed();
    assert!(
        visited < 20_000 * 400,
        "the index returned {visited} candidates for 20000 queries over 40000 sources"
    );
    assert!(
        elapsed < std::time::Duration::from_secs(10),
        "20000 indexed evaluations took {elapsed:?}"
    );
}

fn coarsest_length_bound_for_test(metric: MetricTensor3) -> f64 {
    local::coarsest_length_bound(metric).unwrap()
}
