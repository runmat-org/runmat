use crate::*;
const CUMPROD_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cumulative product result.",
}];

const CUMPROD_PARAM_A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Dense real or complex single/double, real integer, or logical scalar or N-D array; sparse, distributed and complex-integer inputs are unsupported.",
};

super::super::controls::scan_signatures!(
    CUMPROD_SIGNATURES,
    "B = cumprod",
    CUMPROD_PARAM_A,
    CUMPROD_OUTPUT,
    crate::CumulativeKind::Product
);
