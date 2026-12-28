use super::super::TRIPLOT_CATALOG_ENTRY;
use super::parameters_output_handle::{
    PARAM_AX, PARAM_PROPS, PARAM_TR, PARAM_TRI, PARAM_X, PARAM_Y,
};
use crate::*;

const Z: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "Z",
    description: "Vertex heights.",
    ..PARAM_Y
};
const C: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "C",
    description: "Color data.",
    arity: BuiltinParamArity::Optional,
    ..PARAM_Y
};
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    description: "Patch property names and values.",
    ..PARAM_PROPS
};

const fn surface(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: &[BuiltinParamDescriptor {
            name: "h",
            ty: BuiltinParamType::NumericScalar,
            arity: BuiltinParamArity::Required,
            default: None,
            description: "Graphics handle.",
        }],
    }
}
macro_rules! entry {
    ($name:literal, $code:literal, $summary:literal $(, $planar:expr)*) => {
        BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity {name:$name},
            provenance: BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor {
                signatures:&[
                    $($planar,)*
                    surface(concat!($name,"(TRI,X,Y,Z,C,...)"),&[PARAM_TRI,PARAM_X,PARAM_Y,Z,C,OPTIONS]),
                    surface(concat!($name,"(ax,TRI,X,Y,Z,C,...)"),&[PARAM_AX,PARAM_TRI,PARAM_X,PARAM_Y,Z,C,OPTIONS]),
                    surface(concat!($name,"(TR,C,...)"),&[PARAM_TR,C,OPTIONS]),
                    surface(concat!($name,"(ax,TR,C,...)"),&[PARAM_AX,PARAM_TR,C,OPTIONS]),
                ],
                output_mode:BuiltinOutputMode::Fixed, completion_policy:BuiltinCompletionPolicy::Public,
                errors:&[BuiltinErrorDescriptor {
                    code:concat!("RM.",$code,".INVALID_ARGUMENT"),identifier:Some(concat!("RunMat:",$name,":InvalidArgument")),
                    message:concat!($name,": invalid argument"),when:"Connectivity, coordinates or patch options are invalid.",
                }, COORDINATE_ERROR_TOO_MANY_OUTPUTS],
            },
            documentation:BuiltinDocumentation {
                authority:BuiltinDocumentationAuthority::Catalog, title:Some($name), slug:Some($name),
                keywords:&["triangulation","patch","surface"], related:&["triplot","patch"],
                summary:$summary,description:"Each row of TRI gives three one-based vertex indices. Supply the coordinates as vectors or pass a triangulation with its own points.",
                examples:&[BuiltinExample::checked("Draw two triangles",concat!("h = ",$name,"([1 2 3;1 3 4],[0 1 1 0],[0 0 1 1],[0 1 0 1]);"),"assert(isgraphics(h));",BuiltinExampleHarness::BrowserGraphics)],
                status:Some(BuiltinDocumentationStatus::Partial), ..BuiltinDocumentation::EMPTY
            },
            extensions:&[],integer_capabilities:&[],..TRIPLOT_CATALOG_ENTRY
        }
    };
}
pub const TRIMESH_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "trimesh",
    "TRIMESH",
    "Draw the edges of a triangular mesh.",
    surface(
        "trimesh(TRI,X,Y,...)",
        &[PARAM_TRI, PARAM_X, PARAM_Y, OPTIONS]
    ),
    surface(
        "trimesh(ax,TRI,X,Y,...)",
        &[PARAM_AX, PARAM_TRI, PARAM_X, PARAM_Y, OPTIONS]
    )
);
pub const TRISURF_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "trisurf",
    "TRISURF",
    "Draw a surface made of triangular faces."
);
