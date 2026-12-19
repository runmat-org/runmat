use crate::*;
pub const QUADPROG_INTEGER_CAPABILITIES:&[BuiltinIntegerCapabilityDescriptor]=&[
    BuiltinIntegerCapabilityDescriptor {
        form:"quadprog(integer-valued numeric solver data)",
        inputs:&[BuiltinIntegerInputCapability{name:"H, f, constraint, initial-point and bound data",classes:&ALL_INTEGER_CLASSES,
            availability:BuiltinIntegerInputAvailability::RunMatOnly,scalar_double:BuiltinIntegerScalarDoubleRule::NotApplicable,
            notes:"Native integer data must be exactly representable as binary64; lossy values reject before numerical conversion."}],
        computation_domain:BuiltinIntegerComputationDomain::FloatingPoint,output_class:BuiltinIntegerOutputClassRule::Double,
        overflow:BuiltinIntegerOverflowRule::Error,backend:BuiltinIntegerBackendRule::GatherFallback,
        overload:BuiltinIntegerOverloadKind::Multiple,notes:"RunMat numeric boundary; not MATLAB integer-overload parity or exact-integer optimization.",
    },
    BuiltinIntegerCapabilityDescriptor {
        form:"quadprog(...,options)",
        inputs:&[BuiltinIntegerInputCapability{name:"MaxIter",classes:&ALL_INTEGER_CLASSES,
            availability:BuiltinIntegerInputAvailability::RunMatOnly,scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,
            notes:"Nonnegative structural counts decode exactly and must fit u32; zero is honored."}],
        computation_domain:BuiltinIntegerComputationDomain::Structural,output_class:BuiltinIntegerOutputClassRule::Double,
        overflow:BuiltinIntegerOverflowRule::Error,backend:BuiltinIntegerBackendRule::GatherFallback,
        overload:BuiltinIntegerOverloadKind::StructuralParameter,notes:"Original total invocation iteration budget, including any auxiliary feasibility phase.",
    },
    BuiltinIntegerCapabilityDescriptor {
        form:"quadprog(...,integer_tolerances)",
        inputs:&[BuiltinIntegerInputCapability{name:"TolFun and TolCon",classes:&ALL_INTEGER_CLASSES,
            availability:BuiltinIntegerInputAvailability::RunMatOnly,scalar_double:BuiltinIntegerScalarDoubleRule::Allowed,
            notes:"Positive finite tolerances cross an exact-binary64 numeric boundary under the numeric-option extension."}],
        computation_domain:BuiltinIntegerComputationDomain::FloatingPoint,output_class:BuiltinIntegerOutputClassRule::Double,
        overflow:BuiltinIntegerOverflowRule::Error,backend:BuiltinIntegerBackendRule::GatherFallback,
        overload:BuiltinIntegerOverloadKind::StructuralParameter,notes:"Tolerances are not iteration counts and are never relaxed by a lower floor.",
    },
];
const fn input(
    name: &'static str,
    ty: BuiltinParamType,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const INPUTS: [BuiltinParamDescriptor; 10] = [
    input(
        "H",
        BuiltinParamType::NumericArray,
        "Real symmetric positive semidefinite quadratic coefficient matrix, dense or sparse.",
    ),
    input(
        "f",
        BuiltinParamType::NumericArray,
        "Linear objective coefficients; [] is the zero vector.",
    ),
    input(
        "A",
        BuiltinParamType::NumericArray,
        "Linear inequality coefficients.",
    ),
    input(
        "b",
        BuiltinParamType::NumericArray,
        "Linear inequality right-hand sides.",
    ),
    input(
        "Aeq",
        BuiltinParamType::NumericArray,
        "Linear equality coefficients.",
    ),
    input(
        "beq",
        BuiltinParamType::NumericArray,
        "Linear equality right-hand sides.",
    ),
    input(
        "lb",
        BuiltinParamType::NumericArray,
        "Lower bounds; omitted trailing elements are unbounded.",
    ),
    input(
        "ub",
        BuiltinParamType::NumericArray,
        "Upper bounds; omitted trailing elements are unbounded.",
    ),
    input(
        "x0",
        BuiltinParamType::NumericArray,
        "Validated initial point; ignored by interior-point-convex.",
    ),
    input(
        "options",
        BuiltinParamType::Any,
        "Consumed quadprog options or [].",
    ),
];
const OUTPUTS:[BuiltinParamDescriptor;5]=[
    input("x",BuiltinParamType::Any,"Decision column, or a new immutable QuadprogWarmStart in the ws form; evaluated current iterate on an active-set stop, empty on terminal failure."),
    input("fval",BuiltinParamType::NumericArray,"0.5*x'*H*x + f'*x, or [] when unavailable."),
    input("exitflag",BuiltinParamType::NumericScalar,"Verified optimization status."),
    input("output",BuiltinParamType::Any,"Actual iteration, algorithm and numerical diagnostic information."),
    input("lambda",BuiltinParamType::Any,"Recovered original-row eqlin/ineqlin/lower/upper multipliers at a verified optimum; [] otherwise."),
];
const PROBLEM: [BuiltinParamDescriptor; 1] = [input(
    "problem",
    BuiltinParamType::Any,
    "Scalar problem struct with H, f, solver, options and optional constraint fields.",
)];
const WARM_INPUTS: [BuiltinParamDescriptor; 9] = [
    input(
        "H",
        BuiltinParamType::NumericArray,
        "Original quadratic matrix.",
    ),
    input(
        "f",
        BuiltinParamType::NumericArray,
        "Original linear coefficients, or [].",
    ),
    input(
        "A",
        BuiltinParamType::NumericArray,
        "Inequality matrix, or [].",
    ),
    input(
        "b",
        BuiltinParamType::NumericArray,
        "Inequality right-hand sides, or [].",
    ),
    input(
        "Aeq",
        BuiltinParamType::NumericArray,
        "Equality matrix, or [].",
    ),
    input(
        "beq",
        BuiltinParamType::NumericArray,
        "Equality right-hand sides, or [].",
    ),
    input("lb", BuiltinParamType::NumericArray, "Lower bounds, or []."),
    input("ub", BuiltinParamType::NumericArray, "Upper bounds, or []."),
    input(
        "ws",
        BuiltinParamType::Any,
        "Immutable QuadprogWarmStart supplying X and active-set Options.",
    ),
];
pub const QUADPROG_ERROR_INVALID_ARGUMENT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.QUADPROG.INVALID_ARGUMENT",
    identifier: Some("RunMat:quadprog:InvalidArgument"),
    when: "Invalid arity or requested output count.",
    message: "quadprog: invalid argument",
};
pub const QUADPROG_ERROR_INVALID_INPUT: BuiltinErrorDescriptor = BuiltinErrorDescriptor {
    code: "RM.QUADPROG.INVALID_INPUT",
    identifier: Some("RunMat:quadprog:InvalidInput"),
    when: "Invalid numeric geometry, problem fields, or unsupported option.",
    message: "quadprog: invalid input",
};
pub const QUADPROG_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f,A,b,Aeq,beq,lb,ub,x0,options)",
            inputs: &INPUTS,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f)",
            inputs: INPUTS.split_at(2).0,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f,A,b)",
            inputs: INPUTS.split_at(4).0,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f,A,b,Aeq,beq)",
            inputs: INPUTS.split_at(6).0,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f,A,b,Aeq,beq,lb,ub)",
            inputs: INPUTS.split_at(8).0,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(H,f,A,b,Aeq,beq,lb,ub,x0)",
            inputs: INPUTS.split_at(9).0,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[x,fval,exitflag,output,lambda] = quadprog(problem)",
            inputs: &PROBLEM,
            outputs: &OUTPUTS,
        },
        BuiltinSignatureDescriptor {
            label: "[wsout,fval,exitflag,output,lambda] = quadprog(H,f,A,b,Aeq,beq,lb,ub,ws)",
            inputs: &WARM_INPUTS,
            outputs: &OUTPUTS,
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        QUADPROG_ERROR_INVALID_ARGUMENT,
        QUADPROG_ERROR_INVALID_INPUT,
    ],
};
