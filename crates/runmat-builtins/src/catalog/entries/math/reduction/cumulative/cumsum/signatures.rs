use crate::*;
const CUMSUM_OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "B",
    ty: BuiltinParamType::NumericArray,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Cumulative sum result.",
}];

const CUMSUM_PARAM_A: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "A",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description:
        "Real or complex floating-point, real integer or logical arrays, including sparse matrices.",
};

super::super::controls::scan_signatures!(
    CUMSUM_SIGNATURES,
    "B = cumsum",
    CUMSUM_PARAM_A,
    CUMSUM_OUTPUT,
    crate::CumulativeKind::Sum
);
