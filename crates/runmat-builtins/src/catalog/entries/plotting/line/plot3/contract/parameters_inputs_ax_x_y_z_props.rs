use crate::*;

pub(super) const PLOT3_INPUTS_AX_X_Y_Z_PROPS: [BuiltinParamDescriptor; 5] = [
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
        description: "X data.",
    },
    BuiltinParamDescriptor {
        name: "Y",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Y data.",
    },
    BuiltinParamDescriptor {
        name: "Z",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Z data.",
    },
    BuiltinParamDescriptor {
        name: "props",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Name/value style properties.",
    },
];

pub(super) const PLOT3_INPUTS_MULTI_SERIES: [BuiltinParamDescriptor; 4] = [
    super::parameters_output_handle::PLOT3_INPUTS_X_Y_Z[0],
    super::parameters_output_handle::PLOT3_INPUTS_X_Y_Z[1],
    super::parameters_output_handle::PLOT3_INPUTS_X_Y_Z[2],
    BuiltinParamDescriptor {
        name: "series",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Line specifications and additional X, Y, Z series.",
    },
];

pub(super) const PLOT3_INPUTS_AX_MULTI_SERIES: [BuiltinParamDescriptor; 5] = [
    super::parameters_output_handle::PLOT3_INPUTS_AX_X_Y_Z[0],
    super::parameters_output_handle::PLOT3_INPUTS_AX_X_Y_Z[1],
    super::parameters_output_handle::PLOT3_INPUTS_AX_X_Y_Z[2],
    super::parameters_output_handle::PLOT3_INPUTS_AX_X_Y_Z[3],
    BuiltinParamDescriptor {
        name: "series",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Variadic,
        default: None,
        description: "Line specifications and additional X, Y, Z series.",
    },
];
