use super::*;
use crate::builtins::common::broadcast::PreparedBroadcastPlan;
use crate::context::host_allocation::HostAllocationPlan;
use runmat_builtins::BuiltinPreparationOperation;

#[test]
fn real_cast_bounds_both_precision_directions_without_aliasing_widths() {
    let shape = [2, 3];
    for (source, target) in [
        (NumericClass::Double, NumericClass::Single),
        (NumericClass::Single, NumericClass::Double),
    ] {
        let input = FusionHostResourceInput {
            shape: &shape,
            class: source,
        };
        let output = FusionHostResourceInput {
            shape: &shape,
            class: target,
        };
        let query = FusionHostResourceQuery {
            inputs: &[input],
            output,
            output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
        };
        let bound = real_cast(&query).expect("native floating cast has an exact bound");
        let dtype = match target {
            NumericClass::Single => NumericDType::F32,
            NumericClass::Double => NumericDType::F64,
            _ => unreachable!(),
        };
        assert_eq!(
            bound.retained_bytes,
            crate::context::host_allocation::HostAllocationPlan::retained_tensor_bytes(
                dtype, &shape,
            )
            .unwrap()
        );
        assert_eq!(bound.scratch_bytes, payload(input).unwrap() + 32);
        assert_eq!(
            prepared_scratch_bytes(BuiltinPreparationOperation::FloatingCast(target), &query,),
            Some(0)
        );
        assert!(real_map(&query).is_none());
        assert!(real_cast(&FusionHostResourceQuery {
            output_domain: FusionHostOutputDomain::Exact(NumericDomain::Complex),
            ..query
        })
        .is_none());
    }
}

#[test]
fn real_owner_bounds_keep_class_broadcast_pairs_and_overflow_explicit() {
    for class in [NumericClass::Single, NumericClass::Double] {
        for extent in [0, 7] {
            let shape = [1, extent];
            let input = FusionHostResourceInput {
                shape: &shape,
                class,
            };
            let unary = FusionHostResourceQuery {
                inputs: &[input],
                output: input,
                output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
            };
            let direct = real_map(&unary).unwrap();
            let promoting = real_promoting_map(&unary).unwrap();
            assert_eq!(
                prepared_scratch_bytes(BuiltinPreparationOperation::Unary, &unary),
                Some(0)
            );
            assert_eq!(
                prepared_scratch_bytes(
                    BuiltinPreparationOperation::RealUnary(
                        runmat_types::RealUnaryPredicate::Nonnegative,
                    ),
                    &unary,
                ),
                Some(0)
            );
            let identity = intrinsic(OperatorKind::UnaryPlus, &unary).unwrap();
            assert_eq!(identity.retained_bytes, 0);
            assert_eq!(identity.scratch_bytes, 0);
            let dtype = dtype(class).unwrap();
            let real = HostAllocationPlan::retained_tensor_bytes(dtype, &shape).unwrap();
            let complex = HostAllocationPlan::retained_complex_tensor_bytes(dtype, &shape).unwrap();
            assert_eq!(direct.retained_bytes, real);
            assert_eq!(promoting.retained_bytes, real);
            let complex_bound = real_promoting_map(&FusionHostResourceQuery {
                output_domain: FusionHostOutputDomain::Exact(NumericDomain::Complex),
                ..unary
            })
            .unwrap();
            let dual_bound = real_promoting_map(&FusionHostResourceQuery {
                output_domain: FusionHostOutputDomain::RealOrComplex,
                ..unary
            })
            .unwrap();
            assert_eq!(complex_bound.retained_bytes, complex);
            assert_eq!(dual_bound.retained_bytes, real + complex);
            assert_eq!(
                promoting.scratch_bytes - direct.scratch_bytes,
                payload(input).unwrap() * 2
            );
            let scalar = FusionHostResourceInput {
                shape: &[1, 1],
                class: NumericClass::Double,
            };
            let binary = FusionHostResourceQuery {
                inputs: &[scalar, input],
                output: input,
                output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
            };
            let native = real_binary(&binary).unwrap();
            let power = real_power(&binary).unwrap();
            let prepared_broadcast =
                PreparedBroadcastPlan::quoted_for_shapes(scalar.shape, input.shape, input.shape)
                    .unwrap();
            assert_eq!(
                prepared_scratch_bytes(BuiltinPreparationOperation::ElementwiseBinary, &binary,),
                Some(prepared_broadcast)
            );
            assert_eq!(
                prepared_scratch_bytes(BuiltinPreparationOperation::RealPower, &binary),
                Some(prepared_broadcast)
            );
            assert_eq!(native.retained_bytes, real);
            assert_eq!(power.retained_bytes, real);
            let complex_power = real_power(&FusionHostResourceQuery {
                output_domain: FusionHostOutputDomain::Exact(NumericDomain::Complex),
                ..binary
            })
            .unwrap();
            let dual_power = real_power(&FusionHostResourceQuery {
                output_domain: FusionHostOutputDomain::RealOrComplex,
                ..binary
            })
            .unwrap();
            assert_eq!(complex_power.retained_bytes, complex);
            assert_eq!(dual_power.retained_bytes, real + complex);
            assert_eq!(
                power.scratch_bytes - native.scratch_bytes,
                payload(input).unwrap() * 2
            );
            assert!(native.scratch_bytes >= payload(input).unwrap() + 8);
            assert!(intrinsic(OperatorKind::MatrixMultiply, &binary).is_some());
        }
    }
    let huge = FusionHostResourceInput {
        shape: &[usize::MAX, usize::MAX, 2],
        class: NumericClass::Double,
    };
    assert!(real_map(&FusionHostResourceQuery {
        inputs: &[huge],
        output: huge,
        output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
    })
    .is_none());
    let integer = FusionHostResourceInput {
        shape: &[1, 3],
        class: NumericClass::Int32,
    };
    assert!(real_map(&FusionHostResourceQuery {
        inputs: &[integer],
        output: integer,
        output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
    })
    .is_none());
    let matrix = FusionHostResourceInput {
        shape: &[2, 2],
        class: NumericClass::Single,
    };
    assert!(intrinsic(
        OperatorKind::MatrixMultiply,
        &FusionHostResourceQuery {
            inputs: &[matrix, matrix],
            output: matrix,
            output_domain: FusionHostOutputDomain::Exact(NumericDomain::Real),
        }
    )
    .is_none());
}
