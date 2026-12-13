use super::*;
use crate::solve::nonlinear::{solid::continuum_qualification::fixture, NonlinearSolveOptions};

#[test]
fn cold_blocks_bind_original_history_predecessor_and_output_order() {
    for quadratic in [false, true] {
        let (model, mesh, _) = fixture::prepare(1, quadratic);
        let workload = NonlinearSolidWorkload {
            model,
            controls: NonlinearSolveOptions {
                increment_count: 2,
                max_accepted_increments: 8,
                max_newton_iters: 32,
                tolerance: 1e-9,
                linear_tolerance: 1e-12,
                max_line_search_backtracks: 16,
                ..NonlinearSolveOptions::default()
            },
        };
        let topology = Digest::from_bytes(*mesh.canonical_digest.bytes());
        let request = NonlinearSolidBlockRequest {
            workload: workload.identity().unwrap(),
            topology,
            block_ordinal: 0,
            first_output_ordinal: 1,
            accepted_block_limit: 1,
            predecessor: None,
        };
        let first = workload
            .execute_block(mesh.clone(), &request, None)
            .unwrap();
        let receipt = NonlinearSolidNumericalReceiptArtifact::new(&workload, &first).unwrap();
        let receipt_bytes = receipt.canonical_bytes().unwrap();
        assert!(receipt_bytes.len() as u64 <= NONLINEAR_SOLID_RECEIPT_MAX_ENCODED_BYTES);
        let cold_receipt =
            NonlinearSolidNumericalReceiptArtifact::from_canonical_bytes(&receipt_bytes).unwrap();
        cold_receipt.validate_against(&workload, &first).unwrap();
        assert!(
            cold_receipt.receipt().accepted_relative_increment_maximum
                <= workload.controls.tolerance
        );
        assert_eq!(
            cold_receipt.receipt().relative_increment_tolerance,
            workload.controls.tolerance
        );
        assert!(
            first.checkpoint().work().linear_solves()
                > first.checkpoint().work().newton_iterations()
        );
        assert_eq!(
            cold_receipt.receipt().cumulative_work,
            first.checkpoint().work()
        );
        assert!(!first.complete());
        let original_state = first.result().accepted_state.clone();
        let reference = NonlinearSolidBlockReference {
            artifact_digest: first.identity(),
            controller_digest: first.checkpoint().content_digest(),
        };
        let bytes = first.canonical_bytes().unwrap();
        drop(first);
        let cold =
            NonlinearSolidBlockArtifact::from_canonical_bytes(&bytes, reference.artifact_digest)
                .unwrap();
        assert_eq!(cold.result().accepted_state, original_state);
        let mut malformed = cold.result().clone();
        malformed.total_strain_snapshots[0].pop();
        // Construction rehashes the changed payload; rejection must come from shape,
        // not merely comparison with an obsolete digest.
        assert!(NonlinearSolidBlockArtifact::new(
            cold.request().clone(),
            crate::pipeline::nonlinear::NonlinearBlockOutput {
                result: malformed,
                checkpoint: cold.checkpoint().clone(),
                complete: cold.complete(),
            }
        )
        .is_err());
        let next = NonlinearSolidBlockRequest {
            block_ordinal: 1,
            first_output_ordinal: 2,
            accepted_block_limit: 8,
            predecessor: Some(reference),
            ..request.clone()
        };
        let last = workload
            .execute_block(mesh.clone(), &next, Some(&cold))
            .unwrap();
        assert!(cold_receipt.validate_against(&workload, &last).is_err());
        assert!(last.complete());
        let whole_request = NonlinearSolidBlockRequest {
            accepted_block_limit: 8,
            ..request.clone()
        };
        let whole = workload.execute_block(mesh, &whole_request, None).unwrap();
        assert_eq!(last.result().accepted_state, whole.result().accepted_state);
        assert_eq!(
            last.result().stress_snapshots.last(),
            whole.result().stress_snapshots.last()
        );
        assert_eq!(
            last.result().total_strain_snapshots.last(),
            whole.result().total_strain_snapshots.last()
        );
        for substitution in 0..4 {
            let mut altered = next.clone();
            match substitution {
                0 => altered.first_output_ordinal += 1,
                1 => altered.block_ordinal += 1,
                2 => {
                    altered.predecessor.as_mut().unwrap().controller_digest =
                        Digest::sha256(b"foreign")
                }
                _ => {
                    altered.predecessor.as_mut().unwrap().artifact_digest =
                        Digest::sha256(b"foreign")
                }
            }
            assert!(altered
                .validate_for(&workload, topology, Some(&cold))
                .is_err());
        }
        assert!(next.validate_for(&workload, topology, None).is_err());
        assert!(NonlinearSolidBlockArtifact::from_canonical_bytes(
            &bytes,
            Digest::sha256(b"foreign")
        )
        .is_err());
        // The artifact gives no `&mut` access; a changed payload can only arrive decoded,
        // with no derived digest, and its first validation refuses it.
        let damaged = cold.decoded_with_changed_result(|r| r.stress_snapshots[0][0] += 1.0);
        assert!(damaged.validate().is_err());
        assert!(damaged.source_result_identity().is_err());
        let skipped = cold.decoded_with_changed_result(|r| r.load_factors.clear());
        assert!(skipped.validate().is_err());
    }
}

#[test]
fn original_recovery_rejects_rehashed_terminal_projection_substitutions() {
    for quadratic in [false, true] {
        let (model, mesh, _) = fixture::prepare(1, quadratic);
        let workload = NonlinearSolidWorkload {
            model,
            controls: NonlinearSolveOptions {
                increment_count: 1,
                max_accepted_increments: 8,
                tolerance: 1e-9,
                linear_tolerance: 1e-12,
                ..NonlinearSolveOptions::default()
            },
        };
        let request = NonlinearSolidBlockRequest::initial(
            &workload,
            Digest::from_bytes(*mesh.canonical_digest.bytes()),
            8,
        )
        .unwrap();
        let original = workload
            .execute_block(mesh.clone(), &request, None)
            .unwrap();
        crate::pipeline::nonlinear::recover_original_nonlinear_block(
            &workload, &mesh, &original, 0,
        )
        .unwrap();
        for field in 0..6 {
            let mut result = original.result().clone();
            let values = match field {
                0 => &mut result.internal_force_snapshots,
                1 => &mut result.stress_snapshots,
                2 => &mut result.total_strain_snapshots,
                3 => &mut result.plastic_strain_snapshots,
                4 => &mut result.equivalent_plastic_strain_snapshots,
                5 => &mut result.von_mises_snapshots,
                _ => unreachable!(),
            };
            values.last_mut().unwrap()[0] += 1e-3;
            let altered = NonlinearSolidBlockArtifact::new(
                request.clone(),
                crate::pipeline::nonlinear::NonlinearBlockOutput {
                    result,
                    checkpoint: original.checkpoint().clone(),
                    complete: original.complete(),
                },
            )
            .unwrap();
            altered.validate().unwrap();
            let error = crate::pipeline::nonlinear::recover_original_nonlinear_block(
                &workload, &mesh, &altered, 0,
            )
            .unwrap_err();
            assert!(
                error.to_string().contains("terminal projection differs"),
                "{error}"
            );
        }
    }
}

// witness: FEA-NONLINEAR-GOVERNANCE-001/inequality_restart_converged_base @
//   nonlinear_structural/tet4/numerical_kernel; coverage: partial;
//   boundary: The default structural-nonlinear accuracy plan (mandatory algebraic global-equilibrium
//   residual bound) is decided by the achieved tangent-solve residual the receipt retains: allowed
//   at the authored target, refused (not indeterminate) when the target is below the achieved value;
//   one slab block, not contact or restart.
#[test]
fn default_nonlinear_plan_is_decided_by_achieved_tangent_solve_residuals() {
    use crate::execution::{AccuracyEvaluationRequest, AccuracySourceKind, AccuracySourceReceipt};
    use crate::results::accuracy::{
        evaluate_accuracy_artifact, AccuracyStatus, PublicationDecision,
    };
    use runmat_analysis_core::{AccuracyPlan, AccuracyTolerance};
    let (mut model, mesh, _) = fixture::prepare(1, false);
    model.sequence.steps[0].accuracy = AccuracyPlan::baseline("load.accuracy");
    let workload = NonlinearSolidWorkload {
        model,
        controls: NonlinearSolveOptions {
            increment_count: 2,
            max_accepted_increments: 8,
            max_newton_iters: 32,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            max_line_search_backtracks: 16,
            ..NonlinearSolveOptions::default()
        },
    };
    let request = NonlinearSolidBlockRequest {
        workload: workload.identity().unwrap(),
        topology: Digest::from_bytes(*mesh.canonical_digest.bytes()),
        block_ordinal: 0,
        first_output_ordinal: 1,
        accepted_block_limit: 8,
        predecessor: None,
    };
    let block = workload.execute_block(mesh, &request, None).unwrap();
    assert!(block.complete());
    let receipt = NonlinearSolidNumericalReceiptArtifact::from_canonical_bytes(
        &NonlinearSolidNumericalReceiptArtifact::new(&workload, &block)
            .unwrap()
            .canonical_bytes()
            .unwrap(),
    )
    .unwrap();
    let achieved = receipt.receipt().maximum_linear_relative_residual;
    assert!(achieved.is_finite() && achieved <= workload.controls.linear_tolerance);
    assert_eq!(
        achieved,
        block.checkpoint().maximum_linear_relative_residual()
    );
    let evaluate = |plan: AccuracyPlan| {
        let request = AccuracyEvaluationRequest::new(
            workload.producer_identity().unwrap(),
            AccuracySourceKind::NonlinearSolid,
            receipt.source_result(),
            None,
            plan,
        )
        .unwrap();
        let source = AccuracySourceReceipt::NonlinearSolid(receipt.clone());
        evaluate_accuracy_artifact(&request, source.evidence(&request).unwrap()).unwrap()
    };
    let authored = workload.model.sequence.steps[0].accuracy.clone();
    let allowed = evaluate(authored.clone());
    assert_eq!(allowed.gate().decision, PublicationDecision::Allow);
    assert_eq!(allowed.gate().status, AccuracyStatus::Satisfied);
    // Unavailable mandatory evidence still blocks: the J2 receipt carries no spatial
    // convergence study, so such a criterion is indeterminate and the default policy refuses.
    let mut unavailable = authored.clone();
    unavailable
        .criteria
        .push(runmat_analysis_core::AccuracyCriterion {
            criterion_id: "spatial_convergence".into(),
            target: runmat_analysis_core::AccuracyTarget::NumericalResult,
            contribution: runmat_analysis_core::ErrorContributionKind::SpatialDiscretization,
            tolerance: AccuracyTolerance::Relative(0.05),
            evidence: runmat_analysis_core::RequiredAccuracyEvidence::ConvergenceStudy,
            mandatory: true,
        });
    let blocked = evaluate(unavailable.clone());
    assert_eq!(blocked.gate().status, AccuracyStatus::Indeterminate);
    assert_eq!(blocked.gate().decision, PublicationDecision::Block);
    unavailable.unavailable_evidence =
        runmat_analysis_core::UnavailableEvidencePolicy::MarkIndeterminate;
    let labeled = evaluate(unavailable);
    assert_eq!(labeled.gate().status, AccuracyStatus::Indeterminate);
    assert_eq!(labeled.gate().decision, PublicationDecision::Allow);
    let mut unreachable = authored;
    unreachable.criteria[0].tolerance = AccuracyTolerance::Relative(achieved / 2.0);
    if achieved > 0.0 {
        let refused = evaluate(unreachable);
        assert_eq!(refused.gate().decision, PublicationDecision::Block);
        assert_eq!(refused.gate().status, AccuracyStatus::NotSatisfied);
    }
}

#[test]
fn publication_derives_each_large_digest_once_and_still_refuses_changed_payloads() {
    use crate::contracts::digest_memo::derivations;
    use crate::execution::{
        nonlinear_solid_state_publication_requests, CanonicalNonlinearSolidStatePayload,
        CanonicalSemanticState, CanonicalSemanticStatePayload,
    };
    use runmat_analysis_core::{
        StateCompleteness, StateId, StateKind, StateOutput, StatePersistence,
    };
    use std::sync::Arc;
    let (mut model, mesh, _) = fixture::prepare(1, false);
    model.sequence.steps[0].state_outputs = vec![StateOutput {
        state_id: StateId("j2-history".into()),
        kind: StateKind::MaterialHistory,
        completeness: StateCompleteness::Complete,
        persistence: StatePersistence::Canonical,
    }];
    let workload = NonlinearSolidWorkload {
        model,
        controls: NonlinearSolveOptions {
            increment_count: 1,
            max_accepted_increments: 8,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            ..NonlinearSolveOptions::default()
        },
    };
    let request = NonlinearSolidBlockRequest::initial(
        &workload,
        Digest::from_bytes(*mesh.canonical_digest.bytes()),
        8,
    )
    .unwrap();
    let block = workload.execute_block(mesh, &request, None).unwrap();
    assert!(block.complete());

    // Construction derived the block identity and the controller digest. Every later
    // validation on the publication path reuses them.
    let built = derivations();
    for _ in 0..4 {
        block.validate().unwrap();
        block.source_result_identity().unwrap();
        block.canonical_bytes().unwrap();
        NonlinearSolidNumericalReceiptArtifact::new(&workload, &block).unwrap();
    }
    let requests = nonlinear_solid_state_publication_requests(&workload, &block).unwrap();
    assert_eq!(requests.len(), 1);
    assert_eq!(derivations(), built);

    // A new state derives its content digest once; validation and encoding reuse it.
    let state =
        CanonicalSemanticState::from_nonlinear_solid_publication(&requests[0], &workload, &block)
            .unwrap();
    assert_eq!(derivations(), built + 1);
    for _ in 0..4 {
        state.validate().unwrap();
        state.clone().canonical_bytes().unwrap();
    }
    assert_eq!(derivations(), built + 1);

    // A decoded block derives its identity and controller digest once, from its own bytes.
    let cold = NonlinearSolidBlockArtifact::from_canonical_bytes(
        &block.canonical_bytes().unwrap(),
        block.identity(),
    )
    .unwrap();
    assert_eq!(derivations(), built + 3);
    cold.validate().unwrap();
    cold.source_result_identity().unwrap();
    assert_eq!(derivations(), built + 3);
    // A decoded state derives its content digest and its block's two digests once.
    let cold_state =
        CanonicalSemanticState::from_canonical_bytes(&state.canonical_bytes().unwrap()).unwrap();
    assert_eq!(derivations(), built + 6);
    cold_state.validate().unwrap();
    assert_eq!(derivations(), built + 6);
    assert_eq!(cold_state.identity, state.identity);

    // A changed result can only arrive decoded, with no derived digest, and is refused.
    let damaged = block.decoded_with_changed_result(|r| r.von_mises_snapshots[0][0] += 1.0);
    assert!(damaged.validate().is_err());
    assert!(damaged.source_result_identity().is_err());
    assert!(NonlinearSolidNumericalReceiptArtifact::new(&workload, &damaged).is_err());

    // A state's public fields can change; the memo is then re-derived or the state refused.
    let mut moved = state.clone();
    moved.topology_digest = Digest::sha256(b"foreign-topology");
    assert!(moved.validate().is_err());
    let mut stale = state.clone();
    stale.content_digest = Digest::sha256(b"stale-content");
    assert!(stale.validate().is_err());
    let mut substituted = state.clone();
    substituted.payload = CanonicalSemanticStatePayload::NonlinearSolid {
        state: Arc::new(CanonicalNonlinearSolidStatePayload {
            workload: Box::new(workload.clone()),
            block: Box::new(damaged),
        }),
    };
    assert!(substituted.validate().is_err());
    let CanonicalSemanticStatePayload::NonlinearSolid { state: shared } = &state.payload else {
        unreachable!("nonlinear state payload")
    };
    let mut equal = state.clone();
    equal.payload = CanonicalSemanticStatePayload::NonlinearSolid {
        state: Arc::new((**shared).clone()),
    };
    let before = derivations();
    equal.validate().unwrap();
    assert_eq!(
        derivations(),
        before + 1,
        "a new payload allocation is re-derived"
    );
}

#[test]
fn retained_block_profile_is_derived_once_and_never_undercharges() {
    use crate::contracts::profile_memo::derivations;
    use runmat_canonical_codec::{profile_serialized, CanonicalLimits};
    let (model, mesh, _) = fixture::prepare(1, false);
    let workload = NonlinearSolidWorkload {
        model,
        controls: NonlinearSolveOptions {
            increment_count: 1,
            max_accepted_increments: 8,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            ..NonlinearSolveOptions::default()
        },
    };
    let request = NonlinearSolidBlockRequest::initial(
        &workload,
        Digest::from_bytes(*mesh.canonical_digest.bytes()),
        8,
    )
    .unwrap();
    let block = workload.execute_block(mesh, &request, None).unwrap();
    let limits = CanonicalLimits::content_bounded(1 << 30, 65_536, 64);
    let direct = profile_serialized(&block, limits).unwrap();

    // A coordinator re-admits retention several times per phase, for every original and
    // replayed phase. The block is traversed once, however many admissions follow.
    let before = derivations();
    for _ in 0..64 {
        assert_eq!(block.serialized_profile(limits).unwrap(), direct);
    }
    assert_eq!(derivations(), before + 1);
    assert_eq!(block.clone().serialized_profile(limits).unwrap(), direct);
    assert_eq!(derivations(), before + 1);

    // A decoded block derives its own profile once, from its own content.
    let cold = NonlinearSolidBlockArtifact::from_canonical_bytes(
        &block.canonical_bytes().unwrap(),
        block.identity(),
    )
    .unwrap();
    assert_eq!(cold.serialized_profile(limits).unwrap(), direct);
    assert_eq!(cold.serialized_profile(limits).unwrap(), direct);
    assert_eq!(derivations(), before + 2);

    // Charging the block as its own contract never estimates less than profiling it
    // inside the retained tuple.
    let rest = (&request, Some(&workload.controls), 7_u64);
    let combined = profile_serialized(&(rest, Some(&block)), limits).unwrap();
    let separate =
        profile_serialized(&(rest, None::<&NonlinearSolidBlockArtifact>), limits).unwrap();
    assert!(
        separate.encoded_bytes_upper_bound + direct.encoded_bytes_upper_bound
            >= combined.encoded_bytes_upper_bound
    );
    assert!(
        separate.materialization_resident_bytes_estimate
            + direct.materialization_resident_bytes_estimate
            >= combined.materialization_resident_bytes_estimate
    );
}

#[test]
fn replay_scope_decodes_each_block_and_state_once_and_still_refuses_changed_bytes() {
    use crate::execution::decode_reuse::{decodes, DecodeReuse};
    use crate::execution::{nonlinear_solid_state_publication_requests, CanonicalSemanticState};
    use runmat_analysis_core::{
        StateCompleteness, StateId, StateKind, StateOutput, StatePersistence,
    };
    use std::sync::Arc;
    const BLOCKS: u64 = 3;
    let (mut model, mesh, _) = fixture::prepare(1, false);
    model.sequence.steps[0].state_outputs = vec![StateOutput {
        state_id: StateId("j2-history".into()),
        kind: StateKind::MaterialHistory,
        completeness: StateCompleteness::Complete,
        persistence: StatePersistence::Canonical,
    }];
    let workload = NonlinearSolidWorkload {
        model,
        controls: NonlinearSolveOptions {
            increment_count: BLOCKS as usize,
            max_accepted_increments: 8,
            max_newton_iters: 32,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            max_line_search_backtracks: 16,
            ..NonlinearSolveOptions::default()
        },
    };
    let mut request = NonlinearSolidBlockRequest {
        workload: workload.identity().unwrap(),
        topology: Digest::from_bytes(*mesh.canonical_digest.bytes()),
        block_ordinal: 0,
        first_output_ordinal: 1,
        accepted_block_limit: 1,
        predecessor: None,
    };
    let mut stored = Vec::new();
    let mut previous: Option<NonlinearSolidBlockArtifact> = None;
    for ordinal in 0..BLOCKS {
        if ordinal + 1 == BLOCKS {
            request.accepted_block_limit = 8;
        }
        let block = workload
            .execute_block(mesh.clone(), &request, previous.as_ref())
            .unwrap();
        stored.push((block.canonical_bytes().unwrap(), block.identity()));
        request = NonlinearSolidBlockRequest {
            block_ordinal: ordinal + 1,
            first_output_ordinal: request.first_output_ordinal + 1,
            predecessor: Some(NonlinearSolidBlockReference {
                artifact_digest: block.identity(),
                controller_digest: block.checkpoint().content_digest(),
            }),
            ..request.clone()
        };
        previous = Some(block);
    }
    let terminal = previous.unwrap();
    assert!(terminal.complete());
    let requests = nonlinear_solid_state_publication_requests(&workload, &terminal).unwrap();
    let state = CanonicalSemanticState::from_nonlinear_solid_publication(
        &requests[0],
        &workload,
        &terminal,
    )
    .unwrap();
    let state_bytes = state.canonical_bytes().unwrap();
    let decode = |ordinal: u64| {
        let (bytes, identity) = &stored[ordinal as usize];
        NonlinearSolidBlockArtifact::from_canonical_bytes(bytes, *identity)
    };
    // One publication: the root import reads each block as an output and again as the next
    // block's predecessor, then the state; each later projection replays its block prefix.
    let replay = || {
        for ordinal in 0..BLOCKS {
            decode(ordinal).unwrap();
            if ordinal > 0 {
                decode(ordinal - 1).unwrap();
            }
        }
        CanonicalSemanticState::from_canonical_bytes(&state_bytes).unwrap();
        for projected in 0..BLOCKS {
            for ordinal in 0..=projected {
                decode(ordinal).unwrap();
            }
        }
    };
    let before = decodes();
    replay();
    let cold = decodes() - before;
    // Without reuse: each block as an output (BLOCKS), every block but the first again as a
    // predecessor (BLOCKS - 1), the state once, and the prefixes 1 + 2 + ... + BLOCKS.
    assert_eq!(
        cold,
        BLOCKS + (BLOCKS - 1) + 1 + BLOCKS * (BLOCKS + 1) / 2
    );

    let reuse = Arc::new(DecodeReuse::default());
    let before = decodes();
    reuse.scope(|| {
        replay();
        replay();
    });
    // Each distinct block and state is decoded and validated once: linear in the block count.
    assert_eq!(decodes() - before, BLOCKS + 1);
    let reused = reuse.scope(|| decode(BLOCKS - 1).unwrap());
    assert_eq!(reused, terminal);
    assert_eq!(reused.identity(), terminal.identity());
    let reused_state = reuse
        .scope(|| CanonicalSemanticState::from_canonical_bytes(&state_bytes))
        .unwrap();
    assert_eq!(reused_state, state);

    reuse.scope(|| {
        // Changed bytes miss the reuse, are decoded afresh and refused.
        for (ordinal, (bytes, identity)) in stored.iter().enumerate() {
            let mut changed = bytes.clone();
            let middle = changed.len() / 2;
            changed[middle] ^= 1;
            assert!(
                NonlinearSolidBlockArtifact::from_canonical_bytes(&changed, *identity).is_err(),
                "changed block {ordinal} accepted"
            );
        }
        let mut changed = state_bytes.clone();
        let middle = changed.len() / 2;
        changed[middle] ^= 1;
        assert!(CanonicalSemanticState::from_canonical_bytes(&changed).is_err());
        // A reused block is never accepted under an identity it was not checked against.
        let (bytes, _) = &stored[0];
        assert!(NonlinearSolidBlockArtifact::from_canonical_bytes(bytes, stored[1].1).is_err());
    });
    // Leaving the scope restores plain decoding; clearing releases every held value.
    let before = decodes();
    decode(0).unwrap();
    assert_eq!(decodes() - before, 1);
    reuse.clear();
    let before = decodes();
    reuse.scope(|| decode(0).unwrap());
    assert_eq!(decodes() - before, 1);
}

#[test]
fn block_content_digest_is_derived_once_per_value_and_follows_decoded_content() {
    use crate::contracts::digest_memo::derivations;
    let (model, mesh, _) = fixture::prepare(1, false);
    let workload = NonlinearSolidWorkload {
        model,
        controls: NonlinearSolveOptions {
            increment_count: 1,
            max_accepted_increments: 8,
            tolerance: 1e-9,
            linear_tolerance: 1e-12,
            ..NonlinearSolveOptions::default()
        },
    };
    let request = NonlinearSolidBlockRequest::initial(
        &workload,
        Digest::from_bytes(*mesh.canonical_digest.bytes()),
        8,
    )
    .unwrap();
    let block = workload.execute_block(mesh, &request, None).unwrap();

    // A publication fingerprints its handoff before every block it materializes. The terminal
    // block's content digest is derived once per value, however many fingerprints follow.
    let before = derivations();
    let digest = block.content_digest().unwrap();
    for _ in 0..64 {
        assert_eq!(block.content_digest().unwrap(), digest);
    }
    assert_eq!(block.clone().content_digest().unwrap(), digest);
    assert_eq!(derivations(), before);
    assert_eq!(digest, block.identity());

    // A decoded value derives from its own content, once.
    let decoded = NonlinearSolidBlockArtifact::from_canonical_bytes(
        &block.canonical_bytes().unwrap(),
        block.identity(),
    )
    .unwrap();
    let before = derivations();
    for _ in 0..8 {
        assert_eq!(decoded.content_digest().unwrap(), digest);
    }
    assert_eq!(derivations(), before);

    // Changed content derives a different digest.
    let changed = block.decoded_with_changed_result(|result| result.load_factors[0] *= 0.5);
    assert_ne!(changed.content_digest().unwrap(), digest);
}
