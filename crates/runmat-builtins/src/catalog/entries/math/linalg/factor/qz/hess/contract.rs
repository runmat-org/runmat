use crate::*;

const fn matrix(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const A: [BuiltinParamDescriptor; 1] = [matrix(
    "A",
    "Finite square single or double matrix, full or sparse.",
)];
const AB: [BuiltinParamDescriptor; 2] = [
    matrix(
        "A",
        "Finite square single or double matrix, full or sparse.",
    ),
    matrix(
        "B",
        "Finite single or double matrix of the same order, full or sparse.",
    ),
];
const H: [BuiltinParamDescriptor; 1] = [matrix("H", "Upper Hessenberg form.")];
const PH: [BuiltinParamDescriptor; 2] = [
    matrix("P", "Unitary transform satisfying A=P*H*P'."),
    matrix("H", "Upper Hessenberg form."),
];
const PENCIL: [BuiltinParamDescriptor; 4] = [
    matrix("AA", "Upper Hessenberg first factor."),
    matrix("BB", "Upper triangular second factor."),
    matrix("Q", "Left transform satisfying Q*A*Z=AA."),
    matrix("Z", "Right transform satisfying Q*B*Z=BB."),
];
const SIGNATURES: [BuiltinSignatureDescriptor; 3] = [
    BuiltinSignatureDescriptor {
        label: "H = hess(A)",
        inputs: &A,
        outputs: &H,
    },
    BuiltinSignatureDescriptor {
        label: "[P,H] = hess(A)",
        inputs: &A,
        outputs: &PH,
    },
    BuiltinSignatureDescriptor {
        label: "[AA,BB,Q,Z] = hess(A,B)",
        inputs: &AB,
        outputs: &PENCIL,
    },
];
const ERRORS: [BuiltinErrorDescriptor; 3] = [
    BuiltinErrorDescriptor { code: "RM.HESS.INVALID_INPUT", identifier: Some("RunMat:hess:InvalidInput"),
        when: "Input count, output count, dimensions, storage, placement or class is unsupported.",
        message: "hess: expected finite same-order single or double matrices" },
    BuiltinErrorDescriptor { code: "RM.HESS.NUMERICAL", identifier: Some("RunMat:hess:Numerical"),
        when: "Coefficients are nonfinite, a requested factor overflows the result precision, or the numerical workspace cannot be constructed.", message: "hess: Hessenberg reduction failed" },
    BuiltinErrorDescriptor { code: "RM.HESS.HOST_ALLOCATION", identifier: Some("RunMat:hess:HostAllocation"),
        when: "The selected host cannot admit the reduction workspace and requested factors.", message: "hess: host allocation failed" },
];
pub const HESS_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &SIGNATURES,
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &ERRORS,
};
