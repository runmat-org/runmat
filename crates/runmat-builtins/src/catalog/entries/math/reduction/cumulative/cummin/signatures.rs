use crate::*;
const CUMMIN_OUTPUT_M: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "M",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Cumulative minimum values.",
    },
    BuiltinParamDescriptor {
        name: "I",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "One-based double indices along the scan dimension.",
    },
];

const CUMMIN_PARAM_A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Dense real or complex single/double, real integer, or logical scalar or N-D array; sparse, distributed and complex-integer inputs are unsupported.",
};

super::super::controls::scan_signatures!(
    CUMMIN_SIGNATURES,
    "[M, I] = cummin",
    CUMMIN_PARAM_A,
    CUMMIN_OUTPUT_M,
    crate::CumulativeKind::Minimum
);
