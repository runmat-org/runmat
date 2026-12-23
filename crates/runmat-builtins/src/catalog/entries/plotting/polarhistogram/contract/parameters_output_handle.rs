use crate::*;

pub(super) const OUTPUT_HANDLE: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "h",
    ty: BuiltinParamType::NumericScalar,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Handle to the created polar histogram chart.",
}];

pub(super) const INPUT_THETA: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "theta",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Angular sample data in radians.",
}];

pub(super) const INPUT_THETA_BINS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "theta",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Angular sample data in radians.",
    },
    BuiltinParamDescriptor {
        name: "bins",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Bin count scalar or explicit edge vector in radians.",
    },
];

pub(super) const INPUT_ARGS: [BuiltinParamDescriptor; 2] = [
    BuiltinParamDescriptor {
        name: "first",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Angular data or target polar axes.",
    },
    BuiltinParamDescriptor {
        name: "args",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Further data and display options.",
    },
];

pub(super) const POLARHISTOGRAM_INPUTS_MANUAL: [BuiltinParamDescriptor; 5] = [
    BuiltinParamDescriptor {
        name: "BinEdges",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "BinEdges option name.",
    },
    BuiltinParamDescriptor {
        name: "edges",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Bin boundaries.",
    },
    BuiltinParamDescriptor {
        name: "BinCounts",
        ty: BuiltinParamType::StringScalar,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "BinCounts option name.",
    },
    BuiltinParamDescriptor {
        name: "counts",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Bin counts.",
    },
    BuiltinParamDescriptor {
        name: "properties",
        ty: BuiltinParamType::NameValuePairs,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional display properties.",
    },
];
