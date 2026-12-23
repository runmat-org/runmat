use crate::*;

pub(super) const FILL3_OUTPUT_HANDLE: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "h",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Handle or row-vector of handles for created patch objects.",
}];

pub(super) const FILL3_INPUTS_X_Y_Z_C: [BuiltinParamDescriptor; 4] = [
    BuiltinParamDescriptor {
        name: "X",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon X coordinates.",
    },
    BuiltinParamDescriptor {
        name: "Y",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon Y coordinates.",
    },
    BuiltinParamDescriptor {
        name: "Z",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon Z coordinates.",
    },
    BuiltinParamDescriptor {
        name: "C",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Color specification.",
    },
];

pub(super) const FILL3_INPUTS_MULTI_GROUP: [BuiltinParamDescriptor; 5] = [
    FILL3_INPUTS_X_Y_Z_C[0],
    FILL3_INPUTS_X_Y_Z_C[1],
    FILL3_INPUTS_X_Y_Z_C[2],
    FILL3_INPUTS_X_Y_Z_C[3],
    BuiltinParamDescriptor {
        name: "groups",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional X, Y, Z, C polygon groups.",
    },
];

pub(super) const FILL3_INPUTS_MULTI_GROUP_PROPS: [BuiltinParamDescriptor; 5] = [
    FILL3_INPUTS_X_Y_Z_C[0],
    FILL3_INPUTS_X_Y_Z_C[1],
    FILL3_INPUTS_X_Y_Z_C[2],
    FILL3_INPUTS_X_Y_Z_C[3],
    BuiltinParamDescriptor {
        name: "groups",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional polygon groups and name/value properties.",
    },
];

pub(super) const FILL3_INPUTS_AX_X_Y_Z_C: [BuiltinParamDescriptor; 5] = [
    BuiltinParamDescriptor {
        name: "ax",
        ty: BuiltinParamType::AxesHandle,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Target axes handle.",
    },
    BuiltinParamDescriptor {
        name: "X",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon X coordinates.",
    },
    BuiltinParamDescriptor {
        name: "Y",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon Y coordinates.",
    },
    BuiltinParamDescriptor {
        name: "Z",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Polygon Z coordinates.",
    },
    BuiltinParamDescriptor {
        name: "C",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Color specification.",
    },
];

pub(super) const FILL3_INPUTS_AX_MULTI_GROUP: [BuiltinParamDescriptor; 6] = [
    FILL3_INPUTS_AX_X_Y_Z_C[0],
    FILL3_INPUTS_AX_X_Y_Z_C[1],
    FILL3_INPUTS_AX_X_Y_Z_C[2],
    FILL3_INPUTS_AX_X_Y_Z_C[3],
    FILL3_INPUTS_AX_X_Y_Z_C[4],
    BuiltinParamDescriptor {
        name: "groups",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional X, Y, Z, C polygon groups.",
    },
];

pub(super) const FILL3_INPUTS_AX_MULTI_GROUP_PROPS: [BuiltinParamDescriptor; 6] = [
    FILL3_INPUTS_AX_X_Y_Z_C[0],
    FILL3_INPUTS_AX_X_Y_Z_C[1],
    FILL3_INPUTS_AX_X_Y_Z_C[2],
    FILL3_INPUTS_AX_X_Y_Z_C[3],
    FILL3_INPUTS_AX_X_Y_Z_C[4],
    BuiltinParamDescriptor {
        name: "groups",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Additional polygon groups and name/value properties.",
    },
];
