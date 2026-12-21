use crate::*;

pub(super) const OUTPUT_AX_H1_H2: [BuiltinParamDescriptor; 3] = [
    BuiltinParamDescriptor {
        name: "ax",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Two axes handles [left right].",
    },
    BuiltinParamDescriptor {
        name: "h1",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Line handle or handles for the left axes.",
    },
    BuiltinParamDescriptor {
        name: "h2",
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Line handle or handles for the right axes.",
    },
];

const fn required(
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

pub(super) const AX: BuiltinParamDescriptor = required(
    "ax",
    BuiltinParamType::AxesHandle,
    "Target axes for the left data set.",
);
pub(super) const X1: BuiltinParamDescriptor = required(
    "X1",
    BuiltinParamType::NumericArray,
    "X data for the left axes.",
);
pub(super) const Y1: BuiltinParamDescriptor = required(
    "Y1",
    BuiltinParamType::NumericArray,
    "Y data for the left axes.",
);
pub(super) const X2: BuiltinParamDescriptor = required(
    "X2",
    BuiltinParamType::NumericArray,
    "X data for the right axes.",
);
pub(super) const Y2: BuiltinParamDescriptor = required(
    "Y2",
    BuiltinParamType::NumericArray,
    "Y data for the right axes.",
);
pub(super) const FUN: BuiltinParamDescriptor = required(
    "fun",
    BuiltinParamType::Callable,
    "Plotting function for both axes.",
);
pub(super) const FUN1: BuiltinParamDescriptor = required(
    "fun1",
    BuiltinParamType::Callable,
    "Plotting function for the left axes.",
);
pub(super) const FUN2: BuiltinParamDescriptor = required(
    "fun2",
    BuiltinParamType::Callable,
    "Plotting function for the right axes.",
);
