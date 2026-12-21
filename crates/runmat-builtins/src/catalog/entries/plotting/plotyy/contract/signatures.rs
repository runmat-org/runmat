use super::parameters_output_ax_h1_h2::*;
use crate::*;

pub(super) const SIGNATURES: [BuiltinSignatureDescriptor; 6] = [
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(X1,Y1,X2,Y2)",
        inputs: &[X1, Y1, X2, Y2],
        outputs: &OUTPUT_AX_H1_H2,
    },
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(X1,Y1,X2,Y2,fun)",
        inputs: &[X1, Y1, X2, Y2, FUN],
        outputs: &OUTPUT_AX_H1_H2,
    },
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(X1,Y1,X2,Y2,fun1,fun2)",
        inputs: &[X1, Y1, X2, Y2, FUN1, FUN2],
        outputs: &OUTPUT_AX_H1_H2,
    },
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(ax,X1,Y1,X2,Y2)",
        inputs: &[AX, X1, Y1, X2, Y2],
        outputs: &OUTPUT_AX_H1_H2,
    },
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(ax,X1,Y1,X2,Y2,fun)",
        inputs: &[AX, X1, Y1, X2, Y2, FUN],
        outputs: &OUTPUT_AX_H1_H2,
    },
    BuiltinSignatureDescriptor {
        label: "[ax,h1,h2] = plotyy(ax,X1,Y1,X2,Y2,fun1,fun2)",
        inputs: &[AX, X1, Y1, X2, Y2, FUN1, FUN2],
        outputs: &OUTPUT_AX_H1_H2,
    },
];
