use super::*;
// Deterministic matrix/basis adapters for this numerical fixture only.
impl OrthogonalFrame {
    /// Unpivoted QR with R-diagonal sign correction. Independent Gaussian
    /// input therefore gives a Haar-distributed orthogonal frame.
    async fn factor(
        input: &SparseTensor,
        runtime: Option<&RuntimeContext>,
        owner: BuiltinCatalogIdentity,
        budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<Option<Self>> {
        let owned_runtime = capture_runtime(runtime, budget.as_deref(), owner)?;
        Self::factor_owned(input, owned_runtime, owner, budget, Shape::Square).await
    }
    /// Apply the same immutable Q to one caller-owned vector; no explicit Q
    /// matrix, input mirror, replacement runtime or scheduling budget.
    async fn direction_into(
        &self,
        column: usize,
        output: &mut [f64],
        mut budget: Option<&mut CpuCooperationBudget>,
    ) -> BuiltinResult<()> {
        let runtime = self.runtime.as_ref();
        require_budget(runtime, budget.as_deref(), self.owner)?;
        if column >= self.dimension() || output.len() != self.dimension() {
            return Err(failure(Error::DimensionMismatch, runtime, self.owner));
        }
        self.factor
            .check_owner_optional(runtime)
            .map_err(|e| failure(Error::Admission(e), runtime, self.owner))?;
        for value in output.iter_mut() {
            *value = 0.0;
            tick(&mut budget, runtime, self.owner).await?;
        }
        output[column] = 1.0;
        self.transform_into(output, budget).await
    }
}
#[test]
fn explicit_none_and_original_context_share_householder_frame_math() {
    futures::executor::block_on(async {
        let cancellation = runmat_execution::cancellation::CancellationSource::new();
        let runtime = RuntimeContext::with_cancellation(
            std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
            cancellation.token(),
        );
        let mut budget = runtime.cpu_cooperation();
        let matrix = SparseTensor::new(
            2,
            2,
            vec![0, 2, 4],
            vec![0, 1, 0, 1],
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
        let owner = BuiltinCatalogIdentity { name: "qr" };
        let foreign = crate::user_functions::test_support::exact_fixture_runtime();
        let mut foreign_budget = foreign.cpu_cooperation();
        assert!(
            OrthogonalFrame::random(2, Some(&runtime), owner, Some(&mut foreign_budget))
                .await
                .is_err()
        );
        let absent = OrthogonalFrame::factor(&matrix, None, owner, None)
            .await
            .unwrap()
            .unwrap();
        let original = OrthogonalFrame::factor(&matrix, Some(&runtime), owner, Some(&mut budget))
            .await
            .unwrap()
            .unwrap();
        let mut first = [0.0; 2];
        let mut second = [0.0; 2];
        absent.direction_into(0, &mut first, None).await.unwrap();
        absent.direction_into(1, &mut second, None).await.unwrap();
        assert!((first[0].hypot(first[1]) - 1.0).abs() < 1e-12);
        assert!((second[0].hypot(second[1]) - 1.0).abs() < 1e-12);
        assert!((first[0] * second[0] + first[1] * second[1]).abs() < 1e-12);
        let mut repeated = [0.0; 2];
        original
            .direction_into(0, &mut repeated, Some(&mut budget))
            .await
            .unwrap();
        assert_eq!(first, repeated);
        original
            .direction_into(1, &mut repeated, Some(&mut budget))
            .await
            .unwrap();
        assert_eq!(second, repeated);
        let mut sum = [1.0; 2];
        original
            .transform_into(&mut sum, Some(&mut budget))
            .await
            .unwrap();
        for axis in 0..2 {
            assert!((sum[axis] - first[axis] - second[axis]).abs() < 1e-12);
        }

        let plane = SparseTensor::new(
            3,
            2,
            vec![0, 2, 4],
            vec![0, 2, 1, 2],
            vec![1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();
        let span = OrthogonalSpan::factor(&plane, Some(&runtime), owner, Some(&mut budget))
            .await
            .unwrap()
            .unwrap();
        assert_eq!((span.dimension(), span.rank()), (3, 2));
        let mut embedded = [1.0, 0.0, 0.0];
        span.embed_into(&mut embedded, Some(&mut budget))
            .await
            .unwrap();
        assert!((embedded[2] - embedded[0] - embedded[1]).abs() < 1e-12);
        assert!((embedded.iter().fold(0.0_f64, |norm, &x| norm.hypot(x)) - 1.0).abs() < 1e-12);
        let mut outside = [1.0, 0.0, 1.0];
        assert!(span
            .embed_into(&mut outside, Some(&mut budget))
            .await
            .is_err());
        assert_eq!(outside, [1.0, 0.0, 1.0]);
        let replacement = runmat_execution::cancellation::CancellationSource::new();
        let _scope = runtime.scoped_cancellation_token(replacement.token());
        let mut rebound_budget = runtime.cpu_cooperation();
        repeated = [123.0; 2];
        assert!(original
            .direction_into(0, &mut repeated, Some(&mut rebound_budget))
            .await
            .is_err());
        assert_eq!(repeated, [123.0; 2]);
        original
            .direction_into(0, &mut repeated, Some(&mut budget))
            .await
            .unwrap();
        assert_eq!(first, repeated);
        cancellation.cancel(runmat_execution::CancellationReason::User);
        assert!(original
            .direction_into(0, &mut repeated, Some(&mut budget))
            .await
            .is_err());
    });
}
