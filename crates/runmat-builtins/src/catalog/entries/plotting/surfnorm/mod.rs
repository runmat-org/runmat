use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
use crate::*;
use runmat_types::*;

const fn matrix(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::AxesHandle,
    ..matrix("ax", "Target axes.")
};
const X: BuiltinParamDescriptor = matrix("X", "Horizontal coordinates matching Z.");
const Y: BuiltinParamDescriptor = matrix("Y", "Vertical coordinates matching Z.");
const Z: BuiltinParamDescriptor = matrix(
    "Z",
    "Heights on a grid of at least three rows and three columns.",
);
const PROPS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    ..matrix("props", "Surface property names and values.")
};

const GRID_OUTPUTS: &[BuiltinParamDescriptor] = &[
    matrix("Nx", "X components of the vertex normals."),
    matrix("Ny", "Y components of the vertex normals."),
    matrix("Nz", "Z components of the vertex normals."),
];
const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: GRID_OUTPUTS,
    }
}

pub const SURFNORM_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "surfnorm" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    descriptor: &BuiltinDescriptor {
        signatures: &[
            signature("surfnorm(Z,...)", &[Z, PROPS]),
            signature("surfnorm(X,Y,Z,...)", &[X, Y, Z, PROPS]),
            signature("surfnorm(ax,Z,...)", &[AX, Z, PROPS]),
            signature("surfnorm(ax,X,Y,Z,...)", &[AX, X, Y, Z, PROPS]),
        ],
        output_mode: BuiltinOutputMode::ByRequestedOutputCount,
        completion_policy: BuiltinCompletionPolicy::Public,
        errors: &[
            BuiltinErrorDescriptor {
                code: "RM.SURFNORM.INVALID_ARGUMENT",
                identifier: Some("RunMat:surfnorm:InvalidArgument"),
                message: "surfnorm: invalid coordinates",
                when: "Coordinates must be real matrices of equal size with at least three rows and columns.",
            },
            BuiltinErrorDescriptor {
                code: "RM.SURFNORM.OUTPUT_COUNT",
                identifier: Some("RunMat:surfnorm:TooManyOutputs"),
                message: "surfnorm: expected at most three outputs",
                when: "More than three outputs are requested.",
            },
        ],
    },
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("surfnorm"),
        slug: Some("surfnorm"),
        keywords: &["normals", "surface", "vertex"],
        related: &["surf", "quiver3"],
        summary: "Compute surface normals or draw them on a surface.",
        description: "With no outputs, surfnorm draws a surface and its normals. Request up to three outputs to get the components of the unnormalized normals at each grid vertex without drawing. When you supply only Z, the column and row indices define X and Y.",
        examples: &[BuiltinExample::checked(
            "Compute normals for a flat grid",
            "[nx,ny,nz] = surfnorm(ones(3,4));",
            "assert(all(nx(:)==0) && all(ny(:)==0) && all(nz(:)>0));",
            BuiltinExampleHarness::BrowserGraphics,
        )],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    contract: BuiltinContractDeclaration {
        inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
        ..super::surf::SURF_CATALOG_ENTRY.contract
    },
    integer_capabilities: &[],
    suppress_auto_output: true,
    ..super::surf::SURF_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&SURFNORM_CATALOG_ENTRY];

/// Accumulate the known dimensions so that both the checker and execution
/// enforce the same minimum stencil size and coordinate agreement.
#[derive(Default)]
pub struct SurfnormGrid(pub [Option<usize>; 2]);

impl SurfnormGrid {
    pub fn include(&mut self, dims: &[Option<usize>]) -> Result<(), &'static str> {
        if dims.len() != 2 || dims.iter().flatten().any(|n| *n < 3) {
            return Err("expected matrices with at least three rows and three columns");
        }
        for (axis, size) in self.0.iter_mut().zip(dims) {
            if let Some(n) = size {
                if axis.is_some_and(|previous| previous != *n) {
                    return Err("X, Y and Z must have the same size");
                }
                *axis = Some(*n);
            }
        }
        Ok(())
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let args = &request.arguments;
    // Both coordinate forms have odd arity. Property pairs preserve this.
    let offset =
        usize::from(args.len().is_multiple_of(2) && args.first().is_some_and(possible_axes_target));
    let data = &args[offset..];
    let mut diagnostics = Vec::new();
    if data.len().is_multiple_of(2) {
        diagnostics.push(argument_error(
            "RM-CATALOG-SURFNORM-ARITY",
            "Expected Z or X,Y,Z followed by property pairs",
            offset,
        ));
    }
    let mut grid = SurfnormGrid::default();
    let mut class = NumericClass::Double;
    for (i, arg) in data.iter().take(3).enumerate() {
        if i == 1 && arg.numeric().is_none() {
            break;
        }
        if let Some(num) = arg.numeric().filter(|n| n.domain != NumericDomain::Complex) {
            if num.class == NumericClass::Single {
                class = NumericClass::Single;
            }
        } else if !matches!(arg.kind, ValueKindFact::Unknown) {
            diagnostics.push(argument_error(
                "RM-CATALOG-SURFNORM-DATA",
                "Expected real numeric coordinates",
                i + offset,
            ));
        }
        if let Some(dims) = arg.shape.known_dims() {
            if let Err(msg) = grid.include(&dims) {
                diagnostics.push(argument_error("RM-CATALOG-SURFNORM-SHAPE", msg, i + offset));
            }
        }
    }
    let mut output = ValueFact::proven(
        ValueKindFact::Numeric(NumericFact {
            class,
            domain: NumericDomain::Real,
        }),
        ShapeFact::from(grid.0.to_vec()),
        StorageFact::Dense,
    );
    output.residency = ResidencyFact::Host;
    finish_fixed_outputs(
        entry,
        request,
        vec![output.clone(), output.clone(), output],
        diagnostics,
    )
}
