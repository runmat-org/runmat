use super::parameters_inputs_ax_x_y_s::{
    SCATTER_INPUTS_AX_X_Y_PROPS, SCATTER_INPUTS_AX_X_Y_S, SCATTER_INPUTS_AX_X_Y_STYLE,
    SCATTER_INPUTS_AX_X_Y_S_C,
};
use super::parameters_output_handle::{
    SCATTER_INPUTS_AX_X_Y, SCATTER_INPUTS_X_Y, SCATTER_INPUTS_X_Y_PROPS, SCATTER_INPUTS_X_Y_S,
    SCATTER_INPUTS_X_Y_STYLE, SCATTER_INPUTS_X_Y_S_C, SCATTER_OUTPUT_HANDLE,
};
use crate::*;

macro_rules! signatures {
    ($name:literal) => {
        [
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(X, Y)"),
                inputs: &SCATTER_INPUTS_X_Y,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(X, Y, S)"),
                inputs: &SCATTER_INPUTS_X_Y_S,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(X, Y, S, C)"),
                inputs: &SCATTER_INPUTS_X_Y_S_C,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(X, Y, LineSpec)"),
                inputs: &SCATTER_INPUTS_X_Y_STYLE,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(X, Y, Name, Value, ...)"),
                inputs: &SCATTER_INPUTS_X_Y_PROPS,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(ax, X, Y)"),
                inputs: &SCATTER_INPUTS_AX_X_Y,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(ax, X, Y, S)"),
                inputs: &SCATTER_INPUTS_AX_X_Y_S,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(ax, X, Y, S, C)"),
                inputs: &SCATTER_INPUTS_AX_X_Y_S_C,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(ax, X, Y, LineSpec)"),
                inputs: &SCATTER_INPUTS_AX_X_Y_STYLE,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
            BuiltinSignatureDescriptor {
                label: concat!("h = ", $name, "(ax, X, Y, Name, Value, ...)"),
                inputs: &SCATTER_INPUTS_AX_X_Y_PROPS,
                outputs: &SCATTER_OUTPUT_HANDLE,
            },
        ]
    };
}
pub(super) const SCATTER_SIGNATURES: [BuiltinSignatureDescriptor; 10] = signatures!("scatter");
pub(super) const SWARM_SIGNATURES: [BuiltinSignatureDescriptor; 10] = signatures!("swarmchart");

const BUBBLE_SIZE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Scalar or vector of values determining relative bubble areas.",
    ..SCATTER_INPUTS_X_Y_S[2]
};
const BUBBLE_TAIL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "style",
    ty: BuiltinParamType::Any,
    description: "Optional color data and marker properties.",
    ..SCATTER_INPUTS_X_Y_PROPS[2]
};
const BUBBLE_OUTPUT: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "BubbleChart object.",
    ..SCATTER_OUTPUT_HANDLE[0]
};
pub(super) const BUBBLE_SIGNATURES: [BuiltinSignatureDescriptor; 2] = [
    BuiltinSignatureDescriptor {
        label: "h = bubblechart(X, Y, S, ...)",
        inputs: &[
            SCATTER_INPUTS_X_Y[0],
            SCATTER_INPUTS_X_Y[1],
            BUBBLE_SIZE,
            BUBBLE_TAIL,
        ],
        outputs: &[BUBBLE_OUTPUT],
    },
    BuiltinSignatureDescriptor {
        label: "h = bubblechart(ax, X, Y, S, ...)",
        inputs: &[
            SCATTER_INPUTS_AX_X_Y[0],
            SCATTER_INPUTS_X_Y[0],
            SCATTER_INPUTS_X_Y[1],
            BUBBLE_SIZE,
            BUBBLE_TAIL,
        ],
        outputs: &[BUBBLE_OUTPUT],
    },
];
