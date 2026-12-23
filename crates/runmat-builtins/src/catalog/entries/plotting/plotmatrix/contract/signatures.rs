use super::parameters_param_s::*;
use crate::*;

// Each form supports the same output prefix. With two data matrices
// the diagonal histogram handles are empty.
pub(super) const SIGNATURES: [BuiltinSignatureDescriptor; 4] = [
    BuiltinSignatureDescriptor {
        label: "[S, AX, BigAx, H, HAx] = plotmatrix(X[, LineSpec])",
        inputs: &[PARAM_X, PARAM_LINE_SPEC],
        outputs: &OUTPUT_MULTI,
    },
    BuiltinSignatureDescriptor {
        label: "[S, AX, BigAx, H, HAx] = plotmatrix(X, Y[, LineSpec])",
        inputs: &[PARAM_X, PARAM_Y, PARAM_LINE_SPEC],
        outputs: &OUTPUT_MULTI,
    },
    BuiltinSignatureDescriptor {
        label: "[S, AX, BigAx, H, HAx] = plotmatrix(ax, X[, LineSpec])",
        inputs: &[TARGET, PARAM_X, PARAM_LINE_SPEC],
        outputs: &OUTPUT_MULTI,
    },
    BuiltinSignatureDescriptor {
        label: "[S, AX, BigAx, H, HAx] = plotmatrix(ax, X, Y[, LineSpec])",
        inputs: &[TARGET, PARAM_X, PARAM_Y, PARAM_LINE_SPEC],
        outputs: &OUTPUT_MULTI,
    },
];
