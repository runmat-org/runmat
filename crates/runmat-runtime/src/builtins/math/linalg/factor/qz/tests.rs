use faer::{c64, Col, Mat};

use super::algorithm::{complex_qz, real_qz};
use super::eigvals::{complex_schur_values, real_schur_values};
use super::eigvectors::complex_eigenvectors;
use super::real_eigenvectors::real_eigenvectors;
use super::real_reorder::reorder_real_clusters;
use super::reorder::{reorder_clusters, ClusterOrder};

#[test]
fn qz_resource_geometry_rejects_overflow_before_matrix_construction() {
    use runmat_value::NumericDType;

    for mode in [super::Mode::Real, super::Mode::Complex] {
        for pencil in [false, true] {
            assert!(super::allocation::hessenberg_plan(
                usize::MAX,
                NumericDType::F64,
                mode,
                2,
                pencil,
                true,
            )
            .is_err());
        }
    }

    assert!(
        super::allocation::factor_plan(usize::MAX, NumericDType::F64, super::Mode::Real, 6)
            .is_err()
    );
    assert!(super::allocation::reorder_plan(
        usize::MAX,
        NumericDType::F64,
        super::Mode::Complex,
        4
    )
    .is_err());
    assert!(super::allocation::eigenvalues_plan(
        usize::MAX,
        NumericDType::F32,
        super::Mode::Real,
        true
    )
    .is_err());
}

fn close(a: c64, b: c64, tolerance: f64) {
    assert!(
        (a.re - b.re).hypot(a.im - b.im) <= tolerance,
        "{a:?} != {b:?}"
    );
}

fn check_pencil_reconstruction(
    original_a: &Mat<c64>,
    original_b: &Mat<c64>,
    form: &super::algorithm::ComplexQz,
) {
    check_pencil_factors(
        original_a,
        original_b,
        &form.aa,
        &form.bb,
        &form.left,
        &form.right,
    );
}

fn check_pencil_factors(
    original_a: &Mat<c64>,
    original_b: &Mat<c64>,
    aa: &Mat<c64>,
    bb: &Mat<c64>,
    left: &Mat<c64>,
    right: &Mat<c64>,
) {
    let n = original_a.nrows();
    for row in 0..n {
        for col in 0..n {
            let reconstruct = |schur: &Mat<c64>| {
                let mut value = c64::new(0.0, 0.0);
                for i in 0..n {
                    for j in 0..n {
                        let z = right[(col, j)];
                        value += left[(row, i)] * schur[(i, j)] * c64::new(z.re, -z.im);
                    }
                }
                value
            };
            close(reconstruct(aa), original_a[(row, col)], 1e-8);
            close(reconstruct(bb), original_b[(row, col)], 1e-8);
        }
    }
}

#[test]
fn hessenberg_pencil_stops_before_schur_and_preserves_both_transforms() {
    use super::algorithm::{complex_hessenberg_pair, real_hessenberg_pair};

    let real_a = Mat::from_fn(4, 4, |i, j| {
        ((i + 2) * (j + 3) + usize::from(i == j)) as f64
    });
    // A singular B must be reduced directly, without an inverse or solve.
    let real_b = Mat::from_fn(4, 4, |i, j| if j == 3 { 0. } else { (i + j + 1) as f64 });
    let real = real_hessenberg_pair(real_a.clone(), real_b.clone()).unwrap();
    for j in 0..4 {
        for i in 0..4 {
            if i > j + 1 {
                assert!(real.aa[(i, j)].abs() < 1e-10);
            }
            if i > j {
                assert!(real.bb[(i, j)].abs() < 1e-10);
            }
            for (original, factor) in [(&real_a, &real.aa), (&real_b, &real.bb)] {
                let mut reconstructed = 0.;
                for r in 0..4 {
                    for c in 0..4 {
                        reconstructed += real.left[(i, r)] * factor[(r, c)] * real.right[(j, c)];
                    }
                }
                assert!((original[(i, j)] - reconstructed).abs() < 1e-8);
            }
        }
    }
    let a = Mat::from_fn(4, 4, |i, j| {
        c64::new(real_a[(i, j)], (i as f64) - (j as f64))
    });
    let b = Mat::from_fn(4, 4, |i, j| {
        c64::new(real_b[(i, j)], if j == 3 { 0. } else { (i * j) as f64 })
    });
    let form = complex_hessenberg_pair(a.clone(), b.clone()).unwrap();
    check_pencil_factors(&a, &b, &form.aa, &form.bb, &form.left, &form.right);
    for j in 0..4 {
        for i in 0..4 {
            if i > j + 1 {
                close(form.aa[(i, j)], c64::new(0., 0.), 1e-10);
            }
            if i > j {
                close(form.bb[(i, j)], c64::new(0., 0.), 1e-10);
            }
        }
    }
    // A two-by-two Hessenberg matrix already has the required structure.
    // QZ would diagonalize/triangularize it and change these coefficients.
    let a = Mat::from_fn(2, 2, |i, j| c64::new([[1., 2.], [3., 4.]][i][j], 0.));
    let b = Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1. } else { 0. }, 0.));
    let form = complex_hessenberg_pair(a.clone(), b.clone()).unwrap();
    check_pencil_factors(&a, &b, &form.aa, &form.bb, &form.left, &form.right);
    assert!(form.aa[(1, 0)].re.hypot(form.aa[(1, 0)].im) > 1.);
}

#[test]
fn ordinary_hessenberg_reconstructs_with_unitary_transform_and_exact_structure() {
    let check_factors = |a: &Mat<c64>, h: &Mat<c64>, p: &Mat<c64>, tridiagonal: bool| {
        let n = a.nrows();
        for row in 0..n {
            for col in 0..n {
                if row > col + 1 || (tridiagonal && col > row + 1) {
                    assert_eq!(h[(row, col)], c64::new(0., 0.));
                }
                let mut reconstructed = c64::new(0., 0.);
                let mut gram = c64::new(0., 0.);
                for i in 0..n {
                    gram += c64::new(p[(i, row)].re, -p[(i, row)].im) * p[(i, col)];
                    for j in 0..n {
                        reconstructed +=
                            p[(row, i)] * h[(i, j)] * c64::new(p[(col, j)].re, -p[(col, j)].im);
                    }
                }
                close(reconstructed, a[(row, col)], 1e-8);
                close(gram, c64::new(if row == col { 1. } else { 0. }, 0.), 1e-8);
            }
        }
    };
    for n in 0..=4 {
        for complex in [false, true] {
            let a = Mat::from_fn(n, n, |i, j| {
                c64::new(
                    (i * j + i + j + 1) as f64,
                    if complex {
                        i as f64 - 2. * j as f64
                    } else {
                        0.
                    },
                )
            });
            let (h, p) = super::hessenberg::reduce_matrix(
                a.clone(),
                true,
                c64::new(0., 0.),
                c64::new(1., 0.),
            )
            .unwrap();
            let p = p.unwrap();
            check_factors(&a, &h, &p, false);
            let (one_output, unused) =
                super::hessenberg::reduce_matrix(a, false, c64::new(0., 0.), c64::new(1., 0.))
                    .unwrap();
            assert!(unused.is_none());
            for j in 0..n {
                for i in 0..n {
                    close(one_output[(i, j)], h[(i, j)], 1e-10);
                }
            }
        }
    }
    let real = Mat::from_fn(3, 3, |i, j| (i + j + 1) as f64);
    let (h, p) = super::hessenberg::reduce_matrix(real, true, 0., 1.).unwrap();
    assert_eq!((h[(2, 0)], h[(0, 2)]), (0., 0.));
    assert!(p.is_some());
    let hermitian = Mat::from_fn(4, 4, |i, j| {
        c64::new(
            (i + j + 1 + 4 * usize::from(i == j)) as f64,
            i as f64 - j as f64,
        )
    });
    let zero = c64::new(0., 0.);
    let one = c64::new(1., 0.);
    let (h, p) = super::hessenberg::reduce_matrix(hermitian.clone(), true, zero, one).unwrap();
    check_factors(&hermitian, &h, &p.unwrap(), true);
    let (only_h, p) = super::hessenberg::reduce_matrix(hermitian, false, zero, one).unwrap();
    assert!(p.is_none());
    for j in 0..4 {
        for i in 0_usize..4 {
            assert_eq!(h[(i, j)], only_h[(i, j)]);
            assert_eq!(h[(i, j)], h[(j, i)].conj());
        }
    }
    // An arbitrarily small authored asymmetry is still a real upper entry.
    let perturbation = f64::EPSILON;
    let almost_symmetric = Mat::from_fn(3, 3, |i, j| match (i, j) {
        (0, 2) => perturbation,
        _ if i == j => 1.,
        _ => 0.,
    });
    let (h, _) = super::hessenberg::reduce_matrix(almost_symmetric, false, 0., 1.).unwrap();
    assert_eq!(h[(0, 2)], perturbation);
}

#[test]
fn hess_public_outputs_keep_order_precision_storage_and_input_rejections() {
    use runmat_value::{ComplexTensor, IntValue, NumericDType, SparseTensor, Tensor, Value};

    let call = |a, rest: Vec<Value>, count| {
        let _count = crate::output_count::push_output_count(Some(count)).unwrap();
        futures::executor::block_on(super::hess::hess_builtin(
            None,
            a,
            crate::call::BuiltinArguments::from_borrowed(&rest, None).unwrap(),
        ))
    };
    let single = Value::Tensor(Tensor::from_f32(vec![1., 3., 2., 4.], vec![2, 2]).unwrap());
    let Value::OutputList(output) = call(single.clone(), vec![], 2).unwrap() else {
        panic!("two outputs");
    };
    let output: Vec<_> = output.try_into_owned().unwrap().into_iter().collect();
    for value in &output {
        let Value::Tensor(value) = value else {
            panic!("real output");
        };
        assert_eq!(value.numeric_dtype(), NumericDType::F32);
    }
    let Value::Tensor(p) = &output[0] else {
        unreachable!();
    };
    let Value::Tensor(h) = &output[1] else {
        unreachable!();
    };
    assert_eq!(p.materialize_f64(), vec![1., 0., 0., 1.]);
    assert_eq!(h.materialize_f64(), vec![1., 3., 2., 4.]);
    let complex = Value::ComplexTensor(
        ComplexTensor::from_f32(vec![(1., 1.), (3., 0.), (2., 0.), (4., -1.)], vec![2, 2]).unwrap(),
    );
    let Value::OutputList(output) = call(complex, vec![], 1).unwrap() else {
        panic!("one output");
    };
    assert!(matches!(&output[0],Value::ComplexTensor(t) if t.numeric_dtype()==NumericDType::F32));
    let double_b = Value::Tensor(Tensor::new(vec![1., 0., 0., 1.], vec![2, 2]).unwrap());
    // Mixed single and double operands produce single factors.
    let Value::OutputList(output) = call(single.clone(), vec![double_b.clone()], 4).unwrap() else {
        panic!("four outputs");
    };
    for value in output.iter() {
        assert!(matches!(value,Value::Tensor(t) if t.numeric_dtype()==NumericDType::F32));
    }
    let Value::OutputList(output) = call(double_b, vec![single], 2).unwrap() else {
        panic!("two outputs");
    };
    for value in output.iter() {
        assert!(matches!(value,Value::Tensor(t) if t.numeric_dtype()==NumericDType::F32));
    }
    // Sparse operands reduce through their dense values; every factor is full.
    let dense =
        Value::Tensor(Tensor::new(vec![4., 1., 2., 0., 3., 5., 1., 0., 6.], vec![3, 3]).unwrap());
    // Column-major [4 0 1; 1 3 0; 2 5 6] in compressed-column form.
    let sparse = Value::SparseTensor(
        SparseTensor::new(
            3,
            3,
            vec![0, 3, 5, 7],
            vec![0, 1, 2, 1, 2, 0, 2],
            vec![4., 1., 2., 3., 5., 1., 6.],
        )
        .unwrap(),
    );
    let Value::OutputList(from_sparse) = call(sparse.clone(), vec![], 2).unwrap() else {
        panic!("sparse pair");
    };
    let Value::OutputList(from_dense) = call(dense.clone(), vec![], 2).unwrap() else {
        panic!("dense pair");
    };
    for (s, d) in from_sparse.iter().zip(from_dense.iter()) {
        let (Value::Tensor(s), Value::Tensor(d)) = (s, d) else {
            panic!("full double factors from sparse input");
        };
        assert_eq!(s.as_f64_slice(), d.as_f64_slice());
    }
    let Value::OutputList(pencil) = call(sparse, vec![dense], 4).unwrap() else {
        panic!("sparse pencil");
    };
    assert!(pencil.iter().all(|value| matches!(value, Value::Tensor(_))));
    let a = Value::ComplexTensor(
        ComplexTensor::new(
            (0..16).map(|k| ((k + 1) as f64, (k % 3) as f64)).collect(),
            vec![4, 4],
        )
        .unwrap(),
    );
    let b = Value::ComplexTensor(
        ComplexTensor::new(
            (0..16)
                .map(|k| ((k % 5 + 1) as f64, (k % 2) as f64))
                .collect(),
            vec![4, 4],
        )
        .unwrap(),
    );
    let original_a = super::complex_matrix(&a, 4).unwrap();
    let original_b = super::complex_matrix(&b, 4).unwrap();
    let Value::OutputList(output) = call(a, vec![b], 4).unwrap() else {
        panic!("complex pencil factors");
    };
    let aa = super::complex_matrix(&output[0], 4).unwrap();
    let bb = super::complex_matrix(&output[1], 4).unwrap();
    let q = super::complex_matrix(&output[2], 4).unwrap();
    let z = super::complex_matrix(&output[3], 4).unwrap();
    for row in 0..4 {
        for col in 0..4 {
            for (original, factor) in [(&original_a, &aa), (&original_b, &bb)] {
                let mut transformed = c64::new(0., 0.);
                for i in 0..4 {
                    for j in 0..4 {
                        transformed += q[(row, i)] * original[(i, j)] * z[(j, col)];
                    }
                }
                close(transformed, factor[(row, col)], 1e-8);
            }
        }
    }
    for bad in [
        Value::Int(IntValue::I32(1)),
        Value::Bool(true),
        Value::Tensor(Tensor::new(vec![1., 2.], vec![1, 2]).unwrap()),
        Value::Tensor(Tensor::new(vec![1.; 8], vec![2, 2, 2]).unwrap()),
    ] {
        let error = call(bad, vec![], 1).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:hess:InvalidInput"));
    }
    for nonfinite in [f64::NAN, f64::INFINITY] {
        let error = call(Value::Num(nonfinite), vec![], 1).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:hess:Numerical"));
    }
    let huge = f32::MAX;
    let outside_single = vec![0., huge, huge, 0., 2., 0., 0., 0., 3.];
    let real = Value::Tensor(Tensor::from_f32(outside_single.clone(), vec![3, 3]).unwrap());
    let complex = Value::ComplexTensor(
        ComplexTensor::from_f32(
            outside_single.into_iter().map(|real| (real, 0.)).collect(),
            vec![3, 3],
        )
        .unwrap(),
    );
    for input in [real.clone(), complex] {
        // Its first subdiagonal is the norm of two finite single values,
        // which fits the internal double kernel but not a returned single.
        let error = call(input, vec![], 1).unwrap_err();
        assert_eq!(error.identifier(), Some("RunMat:hess:Numerical"));
        assert!(error.message().contains("requested precision"));
    }
    let identity = Value::Tensor(
        Tensor::from_f32(vec![1., 0., 0., 0., 1., 0., 0., 0., 1.], vec![3, 3]).unwrap(),
    );
    // An unrequested BB can exceed single precision without changing the
    // representable AA. Requesting both factors must fail atomically.
    assert!(call(identity.clone(), vec![real.clone()], 1).is_ok());
    let error = call(identity, vec![real], 2).unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:hess:Numerical"));
    assert!(error.message().contains("requested precision"));
    assert!(call(Value::Num(1.), vec![], 3).is_err());
    assert!(call(Value::Num(1.), vec![Value::Num(1.)], 5).is_err());
    assert!(call(Value::Num(1.), vec![Value::Num(1.), Value::Num(1.)], 1).is_err());
    let Value::OutputList(empty) = call(
        Value::Tensor(Tensor::new(vec![], vec![0, 0]).unwrap()),
        vec![],
        2,
    )
    .unwrap() else {
        panic!("empty pair");
    };
    assert!(empty
        .iter()
        .all(|value| matches!(value,Value::Tensor(t) if t.shape()==[0,0])));
}

#[test]
fn hess_finite_admission_denies_before_backend_materialization() {
    use crate::context::{
        host_effect::ManagedHostEffectLedger, RuntimeContext, RuntimeParallelResources,
        RuntimeParallelService, RuntimeServicePorts,
    };
    use runmat_value::{NumericDType, Tensor, Value};
    use std::rc::Rc;

    struct Parallel(ManagedHostEffectLedger);
    impl RuntimeParallelService for Parallel {
        fn supports(&self, _: crate::context::ParallelCapability) -> bool {
            false
        }
        fn placement_resources(&self) -> RuntimeParallelResources {
            let snapshot = self.0.snapshot();
            RuntimeParallelResources {
                memory_available_bytes: Some(snapshot.free_bytes()),
                epoch: snapshot.epoch,
                ..Default::default()
            }
        }
        fn managed_host_effect_ledger(&self) -> Option<ManagedHostEffectLedger> {
            Some(self.0.clone())
        }
    }
    let finite_context = |ledger: &ManagedHostEffectLedger| {
        RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
            .with_service_ports(
                RuntimeServicePorts::default().with_parallel(Rc::new(Parallel(ledger.clone()))),
            )
    };
    let ledger = ManagedHostEffectLedger::new(1);
    let context = finite_context(&ledger);
    let arguments = crate::call::BuiltinArguments::from_borrowed(&[], None).unwrap();
    let error = futures::executor::block_on(super::hess::hess_builtin(
        Some(context),
        Value::Tensor(Tensor::new(vec![1.; 9], vec![3, 3]).unwrap()),
        arguments,
    ))
    .unwrap_err();
    assert_eq!(error.identifier(), Some("RunMat:hess:HostAllocation"));
    assert!(std::error::Error::source(&error).is_some());
    assert_eq!(ledger.snapshot().live_claimed_bytes, 0);
    assert_eq!(ledger.snapshot().live_reserved_bytes, 0);

    // n exceeds the pinned faer Hessenberg block size. This exercises both
    // numerical scratch stages with the direct managed pencil quote.
    let ledger = ManagedHostEffectLedger::new(1024 * 1024);
    let context = finite_context(&ledger);
    let _active = context.enter();
    let n = 40;
    let matrix = |column: fn(usize, usize) -> f64| {
        Value::Tensor(
            Tensor::new(
                (0..n)
                    .flat_map(|j| (0..n).map(move |i| column(i, j)))
                    .collect(),
                vec![n, n],
            )
            .unwrap(),
        )
    };
    for count in [0, 4] {
        let _count = crate::output_count::push_output_count(Some(count)).unwrap();
        let before = ledger.snapshot();
        let a = matrix(|i, j| ((i * 13 + j * 17) % 31) as f64 / 17.);
        let b = [matrix(|i, j| {
            if i == j {
                8.
            } else {
                ((i + j * 7) % 13) as f64 / 31.
            }
        })];
        let arguments = crate::call::BuiltinArguments::from_borrowed(&b, Some(&context)).unwrap();
        let Value::OutputList(result) = futures::executor::block_on(super::hess::hess_builtin(
            Some(context.clone()),
            a,
            arguments,
        ))
        .unwrap() else {
            panic!("expected exact requested outputs")
        };
        assert!(result.is_exact());
        assert_eq!(result.len(), count);
        if count != 0 {
            for (index, first_kept) in [2, 1].into_iter().enumerate() {
                let Value::Tensor(factor) = &result[index] else {
                    panic!("expected real factor")
                };
                let data = factor.as_f64_slice().unwrap();
                for j in 0..n {
                    for i in (j + first_kept)..n {
                        assert!(data[i + j * n].abs() < 1e-10);
                    }
                }
            }
        }
        let planned = super::allocation::hessenberg_plan(
            n,
            NumericDType::F64,
            super::Mode::Real,
            count,
            true,
            true,
        )
        .unwrap();
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            before.live_reserved_bytes + planned.retained_output_bytes()
        );
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            before.live_claimed_bytes + planned.retained_output_bytes()
        );
        drop(result);
        assert_eq!(
            ledger.snapshot().live_reserved_bytes,
            before.live_reserved_bytes
        );
        assert_eq!(
            ledger.snapshot().live_claimed_bytes,
            before.live_claimed_bytes
        );
    }
}

#[test]
fn complex_qz_reconstructs_singular_b_without_inverse() {
    let a = Mat::from_fn(2, 2, |i, j| {
        let values = [[2.0, 0.0], [1.0, 3.0]];
        c64::new(values[j][i], 0.0)
    });
    let b = Mat::from_fn(2, 2, |i, j| {
        let values = [[1.0, 0.0], [0.0, 0.0]];
        c64::new(values[j][i], 0.0)
    });
    let form = complex_qz(a.clone(), b.clone()).expect("singular B is a valid QZ pencil");
    check_pencil_reconstruction(&a, &b, &form);
}

#[test]
fn complex_qz_reorder_moves_selected_infinite_eigenvalue_with_both_unitaries() {
    let a = Mat::from_fn(2, 2, |i, j| {
        let values = [[2.0, 0.0], [0.0, 3.0]];
        c64::new(values[j][i], 0.0)
    });
    let b = Mat::from_fn(2, 2, |i, j| {
        let values = [[1.0, 0.0], [0.0, 0.0]];
        c64::new(values[j][i], 0.0)
    });
    let mut form = complex_qz(a.clone(), b.clone()).expect("QZ");
    let selected = (0..2)
        .map(|i| {
            if form.bb[(i, i)].re.hypot(form.bb[(i, i)].im) == 0.0 {
                0
            } else {
                1
            }
        })
        .collect::<Vec<_>>();
    reorder_clusters(&mut form, &selected, ClusterOrder::SelectedFirst)
        .expect("separated diagonal blocks can exchange");
    assert_eq!(form.bb[(0, 0)].re.hypot(form.bb[(0, 0)].im), 0.0);
    check_pencil_reconstruction(&a, &b, &form);
}

#[test]
fn ordeig_retains_real_conjugate_block_order_and_infinity() {
    let a = Mat::<f64>::from_fn(3, 3, |i, j| match (i, j) {
        (0, 1) => -1.0,
        (1, 0) => 1.0,
        (2, 2) => 4.0,
        _ => 0.0,
    });
    let b = Mat::<f64>::from_fn(3, 3, |i, j| if i == j && i != 2 { 1.0 } else { 0.0 });
    let values = real_schur_values(&a, &b).expect("quasi-triangular pencil");
    assert_eq!(values.len(), 3);
    assert!(values[0].0.abs() < 1e-10 && values[1].0.abs() < 1e-10);
    assert!((values[0].1.abs() - 1.0).abs() < 1e-10);
    assert!((values[1].1.abs() - 1.0).abs() < 1e-10);
    assert!(values[0].1 * values[1].1 < 0.0);
    assert!(values[2].0.is_infinite());

    let complex_a = Mat::from_fn(1, 1, |_, _| c64::new(0.0, 0.0));
    let complex_b = Mat::from_fn(1, 1, |_, _| c64::new(0.0, 0.0));
    let indeterminate = complex_schur_values(&complex_a, &complex_b).expect("singular pencil");
    assert!(indeterminate[0].0.is_nan());

    let huge = Mat::from_fn(1, 1, |_, _| c64::new(1e308, 1e308));
    let finite_ratio = complex_schur_values(&huge, &huge).expect("scaled ratio");
    assert!((finite_ratio[0].0 - 1.0).abs() < 1e-12);
    assert!(finite_ratio[0].1.abs() < 1e-12);
}

#[test]
fn retained_qz_factors_yield_ordered_left_and_right_eigenvectors() {
    let a = Mat::from_fn(2, 2, |i, j| {
        let entries = [[2.0, 1.0], [0.0, 3.0]];
        c64::new(entries[i][j], 0.0)
    });
    let b = Mat::from_fn(2, 2, |i, j| {
        if i == j {
            c64::new(1.0, 0.0)
        } else {
            c64::new(0.0, 0.0)
        }
    });
    let form = complex_qz(a.clone(), b.clone()).expect("QZ");
    let vectors = complex_eigenvectors(&form, true).expect("retained-factor solves");
    let left = vectors.left.expect("left requested");
    for k in 0..2 {
        let alpha = form.alpha[k];
        let beta = form.beta[k];
        for row in 0..2 {
            let mut right_residual = c64::new(0.0, 0.0);
            let mut left_residual = c64::new(0.0, 0.0);
            for col in 0..2 {
                right_residual +=
                    (beta * a[(row, col)] - alpha * b[(row, col)]) * vectors.right[(col, k)];
                let l = left[(col, k)];
                left_residual +=
                    c64::new(l.re, -l.im) * (beta * a[(col, row)] - alpha * b[(col, row)]);
            }
            assert!(right_residual.re.hypot(right_residual.im) < 1e-8);
            assert!(left_residual.re.hypot(left_residual.im) < 1e-8);
        }
    }
}

#[test]
fn retained_real_qz_pair_encodes_conjugate_eigenvectors_without_refactorization() {
    let a = Mat::<f64>::from_fn(2, 2, |i, j| match (i, j) {
        (0, 1) => -1.0,
        (1, 0) => 1.0,
        _ => 0.0,
    });
    let b = Mat::<f64>::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
    let form = real_qz(a.clone(), b.clone()).expect("real QZ");
    let vectors = real_eigenvectors(&form, true).expect("retained real block solves");
    let left = vectors.left.expect("left requested");
    for selected in 0..2 {
        let pair_sign = if selected == 0 { 1.0 } else { -1.0 };
        let alpha = c64::new(form.alpha_re[selected], form.alpha_im[selected]);
        let beta = c64::new(form.beta[selected], 0.0);
        for row in 0..2 {
            let mut right_residual = c64::new(0.0, 0.0);
            let mut left_residual = c64::new(0.0, 0.0);
            for col in 0..2 {
                let v = c64::new(vectors.right[(col, 0)], pair_sign * vectors.right[(col, 1)]);
                let w = c64::new(left[(col, 0)], pair_sign * left[(col, 1)]);
                right_residual += (beta * c64::new(a[(row, col)], 0.0)
                    - alpha * c64::new(b[(row, col)], 0.0))
                    * v;
                left_residual += c64::new(w.re, -w.im)
                    * (beta * c64::new(a[(col, row)], 0.0) - alpha * c64::new(b[(col, row)], 0.0));
            }
            assert!(right_residual.re.hypot(right_residual.im) < 1e-8);
            assert!(left_residual.re.hypot(left_residual.im) < 1e-8);
        }
    }
}

#[test]
fn defective_pencil_can_publish_dependent_but_residual_valid_vectors() {
    let form = super::algorithm::ComplexQz {
        aa: Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) | (1, 1) => c64::new(2.0, 0.0),
            (0, 1) => c64::new(1.0, 0.0),
            _ => c64::new(0.0, 0.0),
        }),
        bb: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0)),
        left: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0)),
        right: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0)),
        alpha: Col::from_fn(2, |_| c64::new(2.0, 0.0)),
        beta: Col::from_fn(2, |_| c64::new(1.0, 0.0)),
    };
    let vectors = complex_eigenvectors(&form, true).expect("defective basis is permitted");
    let left = vectors.left.expect("left requested");
    for col in 0..2 {
        assert!(vectors.right[(1, col)].re.hypot(vectors.right[(1, col)].im) < 1e-12);
        assert!(left[(0, col)].re.hypot(left[(0, col)].im) < 1e-12);
    }
}

#[test]
fn retained_eigenvector_residual_uses_the_pencil_scale() {
    let tiny = 1e-300;
    let form = super::algorithm::ComplexQz {
        aa: Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 0) | (0, 1) => c64::new(tiny, 0.0),
            (1, 1) => c64::new(2.0 * tiny, 0.0),
            _ => c64::new(0.0, 0.0),
        }),
        bb: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { tiny } else { 0.0 }, 0.0)),
        left: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0)),
        right: Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0)),
        alpha: Col::from_fn(2, |i| c64::new(if i == 0 { tiny } else { 2.0 * tiny }, 0.0)),
        beta: Col::from_fn(2, |_| c64::new(tiny, 0.0)),
    };
    let vectors = complex_eigenvectors(&form, true).expect("scaled retained-factor solve");
    assert!((vectors.right[(0, 1)].re - vectors.right[(1, 1)].re).abs() < 1e-12);
}

#[test]
fn tiny_nonzero_schur_coefficients_keep_their_eigenvector_direction() {
    let tiny = 1e-20;
    let identity_complex = Mat::from_fn(2, 2, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0));
    let complex = super::algorithm::ComplexQz {
        aa: Mat::from_fn(2, 2, |i, j| {
            c64::new(
                if (i, j) == (0, 1) || (i, j) == (1, 1) {
                    tiny
                } else {
                    0.0
                },
                0.0,
            )
        }),
        bb: identity_complex.clone(),
        left: identity_complex.clone(),
        right: identity_complex,
        alpha: Col::from_fn(2, |i| c64::new(if i == 1 { tiny } else { 0.0 }, 0.0)),
        beta: Col::from_fn(2, |_| c64::new(1.0, 0.0)),
    };
    let vectors = complex_eigenvectors(&complex, true).expect("tiny triangular solve");
    assert!((vectors.right[(0, 1)].re - vectors.right[(1, 1)].re).abs() < 1e-12);
    assert!(vectors.right[(0, 1)].re.abs() > 0.5);

    let identity_real = Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 });
    let real = super::algorithm::RealQz {
        aa: Mat::from_fn(2, 2, |i, j| match (i, j) {
            (0, 1) => -tiny,
            (1, 0) => tiny,
            _ => 0.0,
        }),
        bb: identity_real.clone(),
        left: identity_real.clone(),
        right: identity_real,
        alpha_re: Col::from_fn(2, |_| 0.0),
        alpha_im: Col::from_fn(2, |i| if i == 0 { tiny } else { -tiny }),
        beta: Col::from_fn(2, |_| 1.0),
    };
    let vectors = real_eigenvectors(&real, true).expect("tiny conjugate block");
    assert!(vectors.right[(0, 0)].abs() > 0.5);
    assert!(vectors.right[(1, 1)].abs() > 0.5);
}

#[test]
fn rounded_homogeneous_values_admit_small_backward_error_but_not_wrong_direction() {
    let rounded = 1.0 + 4.0 * f64::EPSILON;
    let complex = super::algorithm::ComplexQz {
        aa: Mat::from_fn(1, 1, |_, _| c64::new(1.0, 1.0)),
        bb: Mat::from_fn(1, 1, |_, _| c64::new(1.0, 0.0)),
        left: Mat::from_fn(1, 1, |_, _| c64::new(1.0, 0.0)),
        right: Mat::from_fn(1, 1, |_, _| c64::new(1.0, 0.0)),
        alpha: Col::from_fn(1, |_| c64::new(rounded, 1.0)),
        beta: Col::from_fn(1, |_| c64::new(1.0, 0.0)),
    };
    let vectors = complex_eigenvectors(&complex, true).expect("rounded complex pencil");
    assert_eq!(vectors.right.ncols(), 1);
    assert_eq!(vectors.left.expect("left vector").ncols(), 1);

    let real = super::algorithm::RealQz {
        aa: Mat::from_fn(1, 1, |_, _| 1.0),
        bb: Mat::from_fn(1, 1, |_, _| 1.0),
        left: Mat::from_fn(1, 1, |_, _| 1.0),
        right: Mat::from_fn(1, 1, |_, _| 1.0),
        alpha_re: Col::from_fn(1, |_| rounded),
        alpha_im: Col::from_fn(1, |_| 0.0),
        beta: Col::from_fn(1, |_| 1.0),
    };
    let vectors = real_eigenvectors(&real, true).expect("rounded real pencil");
    assert_eq!(vectors.right.ncols(), 1);
    assert_eq!(vectors.left.expect("left vector").ncols(), 1);

    // The V5 tiny-coefficient direction witness remains stringent: a row
    // with only the wrong off-diagonal contribution has relative error one.
    assert!(!super::eigvectors::homogeneous_row_residual(
        [(c64::new(1e-20, 0.0), c64::new(0.0, 0.0))],
        1e-12,
    ));
}

#[test]
fn real_ordqz_moves_infinite_block_past_conjugate_pair_without_complexifying() {
    let a = Mat::<f64>::from_fn(3, 3, |i, j| match (i, j) {
        (0, 1) => -1.0,
        (1, 0) => 1.0,
        (2, 2) => 3.0,
        _ => 0.0,
    });
    let b = Mat::<f64>::from_fn(3, 3, |i, j| if i == j && i != 2 { 1.0 } else { 0.0 });
    let mut form = real_qz(a.clone(), b.clone()).expect("real QZ");
    reorder_real_clusters(&mut form, &[1, 1, 0], ClusterOrder::SelectedFirst)
        .expect("separated real Schur blocks");
    assert!(form.bb[(0, 0)].abs() < 1e-8);
    for row in 0..3 {
        for col in 0..3 {
            let reconstruct = |schur: &Mat<f64>| {
                (0..3)
                    .flat_map(|i| (0..3).map(move |j| (i, j)))
                    .map(|(i, j)| form.left[(row, i)] * schur[(i, j)] * form.right[(col, j)])
                    .sum::<f64>()
            };
            assert!((reconstruct(&form.aa) - a[(row, col)]).abs() < 1e-8);
            assert!((reconstruct(&form.bb) - b[(row, col)]).abs() < 1e-8);
            if row > col + 1 {
                assert!(form.aa[(row, col)].abs() < 1e-8);
            }
            if row > col {
                assert!(form.bb[(row, col)].abs() < 1e-8);
            }
        }
    }
}

#[test]
fn real_ordqz_selector_keeps_conjugate_pair_in_one_cluster() {
    let a = Mat::<f64>::from_fn(3, 3, |i, j| match (i, j) {
        (0, 1) => -1.0,
        (1, 0) => 1.0,
        (2, 2) => 2.0,
        _ => 0.0,
    });
    let mut logical = vec![1, 0, 1];
    super::ordqz::pair_labels(&mut logical, &a, ClusterOrder::SelectedFirst);
    assert_eq!(logical, [0, 0, 1]);
    let mut clusters = vec![1, 3, 2];
    super::ordqz::pair_labels(&mut clusters, &a, ClusterOrder::NumericDescending);
    assert_eq!(clusters, [3, 3, 2]);
}

#[test]
fn numeric_ordqz_clusters_descend_in_both_factor_domains() {
    let real_a = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { (i + 1) as f64 } else { 0.0 });
    let real_b = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
    let identity_real = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { 1.0 } else { 0.0 });
    let mut real = super::algorithm::RealQz {
        aa: real_a,
        bb: real_b,
        left: identity_real.clone(),
        right: identity_real,
        alpha_re: Col::from_fn(3, |i| (i + 1) as f64),
        alpha_im: Col::zeros(3),
        beta: Col::from_fn(3, |_| 1.0),
    };
    reorder_real_clusters(&mut real, &[1, 3, 2], ClusterOrder::NumericDescending)
        .expect("real numeric clusters");
    assert!((real.aa[(0, 0)] / real.bb[(0, 0)] - 2.0).abs() < 1e-12);

    let complex_a = Mat::<c64>::from_fn(3, 3, |i, j| {
        c64::new(if i == j { (i + 1) as f64 } else { 0.0 }, 0.0)
    });
    let complex_b = Mat::<c64>::from_fn(3, 3, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0));
    let identity_complex =
        Mat::<c64>::from_fn(3, 3, |i, j| c64::new(if i == j { 1.0 } else { 0.0 }, 0.0));
    let mut complex = super::algorithm::ComplexQz {
        aa: complex_a,
        bb: complex_b,
        left: identity_complex.clone(),
        right: identity_complex,
        alpha: Col::from_fn(3, |i| c64::new((i + 1) as f64, 0.0)),
        beta: Col::from_fn(3, |_| c64::new(1.0, 0.0)),
    };
    reorder_clusters(&mut complex, &[1, 3, 2], ClusterOrder::NumericDescending)
        .expect("complex numeric clusters");
    let ratio = super::eigvals::complex_schur_values(&complex.aa, &complex.bb)
        .expect("reordered complex Schur form");
    assert!((ratio[0].0 - 2.0).abs() < 1e-12);
}

#[test]
fn real_retained_vectors_accept_zero_rhs_free_component() {
    let form = super::algorithm::RealQz {
        aa: Mat::from_fn(2, 2, |i, j| {
            if i == j {
                if i == 0 {
                    1e300
                } else {
                    1.0
                }
            } else {
                0.0
            }
        }),
        bb: Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 }),
        left: Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 }),
        right: Mat::from_fn(2, 2, |i, j| if i == j { 1.0 } else { 0.0 }),
        alpha_re: Col::from_fn(2, |i| if i == 0 { 1e300 } else { 1.0 }),
        alpha_im: Col::zeros(2),
        beta: Col::from_fn(2, |_| 1.0),
    };
    let vectors = real_eigenvectors(&form, true).expect("zero RHS has a free zero component");
    let left = vectors.left.expect("left vectors requested");
    assert!(left[(1, 0)].abs() < 1e-12);
    assert!(vectors.right[(1, 0)].abs() < 1e-12);
}

#[test]
fn tiny_non_schur_lower_band_is_not_admitted_as_roundoff() {
    let tiny = 1e-300;
    let real_a = Mat::<f64>::from_fn(3, 3, |i, j| {
        if matches!((i, j), (0, 1) | (1, 2) | (2, 0)) {
            tiny
        } else {
            0.0
        }
    });
    let real_b = Mat::<f64>::from_fn(3, 3, |i, j| if i == j { tiny } else { 0.0 });
    assert!(real_schur_values(&real_a, &real_b).is_err());
    let complex_a = Mat::<c64>::from_fn(3, 3, |i, j| c64::new(real_a[(i, j)], 0.0));
    let complex_b = Mat::<c64>::from_fn(3, 3, |i, j| c64::new(real_b[(i, j)], 0.0));
    assert!(complex_schur_values(&complex_a, &complex_b).is_err());
}
