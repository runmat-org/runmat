//! Refinement's per-triangle acceptance reuse reproduces a fresh sampling exactly.
use super::*;
use std::sync::atomic::{AtomicU64, Ordering};

struct CountedCheckpoints(AtomicU64);
impl GeometryEvaluationControl for CountedCheckpoints {
    fn checkpoint(&self) -> Result<(), GeometryEvaluationError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn consume_iterations(&self, _: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_search_work(&self, _: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
    fn consume_allocation_bytes(&self, _: u64) -> Result<(), GeometryEvaluationError> {
        Ok(())
    }
}

// witness: FEA-SHARED-RESOURCES-001/phase_lifetimes @
//   shared_infrastructure/canonical_mixed_topology/numerical_kernel;
//   boundary: A refinement-local memo replays each already sampled triangle; the report equals
//   a fresh sampling, including the sample count and the first sample at each face maximum.
#[test]
fn replayed_triangle_samples_reproduce_a_fresh_acceptance_report() {
    let fixture = fixture(None);
    let evaluator = evaluator(&fixture);
    let request = request();
    let geometry = evaluate_exact_face_geometry(
        &fixture.trimmed,
        &fixture.pslg,
        &fixture.topology,
        &request,
        &evaluator,
        &Control,
    )
    .unwrap();
    let topology = crate::ExactFaceRefinedTopology {
        pslg: fixture.pslg.clone(),
        constrained: fixture.constrained.clone(),
        trimmed: fixture.trimmed.clone(),
    };
    let quality = runmat_meshing_core::SurfaceQualityTargets {
        minimum_metric_edge_length: 0.01,
        minimum_metric_angle_degrees: 0.1,
        maximum_physical_aspect_ratio: 1000.0,
        maximum_chordal_deviation_m: runmat_types::physical::Length::new(0.0001),
        maximum_normal_deviation_degrees: 180.0,
    };
    let options = crate::ExactFaceAcceptanceOptions::default();
    let parameterization = crate::ExactFaceChartParameterization::EvaluatorParameters;
    let control = CountedCheckpoints(AtomicU64::new(0));
    let context = crate::ExactFaceRefinementContext::new(
        &fixture.topology,
        &request,
        &evaluator,
        &control,
        &NeverCancelled,
    );
    let view = || crate::acceptance::ExactFaceRefinedMeshView {
        topology: &topology,
        geometry: &geometry,
    };
    let sample = |reuse| {
        let before = control.0.load(Ordering::Relaxed);
        let report = crate::acceptance::sample_exact_face_mesh_in_parameterization(
            view(),
            context,
            quality,
            options,
            &parameterization,
            reuse,
        )
        .unwrap();
        (report, control.0.load(Ordering::Relaxed) - before)
    };
    let (fresh, fresh_checkpoints) = sample(None);
    let memo = crate::acceptance::TriangleAcceptanceMemo::new(&control);
    let (first, _) = sample(Some(&memo));
    assert_eq!(memo.len(), geometry.triangles.len());
    let (replayed, replayed_checkpoints) = sample(Some(&memo));
    assert_eq!(first, fresh);
    assert_eq!(replayed, fresh);
    assert!(fresh.sample_count > 0);
    // Replayed triangles evaluate no exact-surface samples.
    assert!(replayed_checkpoints < fresh_checkpoints);
}
