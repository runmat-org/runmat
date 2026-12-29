//! Streamline call forms shared by inference and execution.
use crate::catalog::inference::{argument_error, finish_fixed_outputs, possible_axes_target};
use crate::*;
use runmat_types::*;

#[derive(Clone, Copy, Debug)]
pub struct StreamGridForm {
    pub dimensions: usize,
    pub explicit: bool,
    pub options: bool,
}
impl StreamGridForm {
    pub fn select(name: &str, count: usize, rank: Option<usize>) -> Option<Self> {
        let dimensions = match name {
            "stream2" => 2,
            "stream3" => 3,
            "streamline" => match count {
                4 | 5 => 2,
                6 | 7 if rank == Some(2) => 2,
                6 | 7 | 9 | 10 => 3,
                _ => return None,
            },
            _ => return None,
        };
        let explicit = count >= 3 * dimensions;
        let base = if explicit {
            3 * dimensions
        } else {
            2 * dimensions
        };
        (count == base || count == base + 1).then_some(Self {
            dimensions,
            explicit,
            options: count > base,
        })
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let name = entry.identity.name;
    let draw = name == "streamline";
    let mut diagnostics = Vec::new();
    let args = &request.arguments;
    let valid = (0..=usize::from(draw)).any(|i| {
        if args.len() <= i || (i == 1 && !possible_axes_target(&args[0])) {
            return false;
        }
        let data = &args[i..];
        let n = data
            .iter()
            .position(|v| matches!(v.kind, ValueKindFact::String | ValueKindFact::Character))
            .unwrap_or(data.len());
        if n == 0 || (n != data.len() && (!draw || !(data.len() - n).is_multiple_of(2))) {
            return false;
        }
        // A vertex cell can be followed by arbitrary name/value pairs.
        // Their names may be unknown until the call executes.
        if draw
            && matches!(
                data[0].kind,
                ValueKindFact::Cell(_) | ValueKindFact::Unknown
            )
            && data.len() % 2 == 1
            && data[1..].iter().step_by(2).all(|v| {
                matches!(
                    v.kind,
                    ValueKindFact::Unknown | ValueKindFact::Character | ValueKindFact::String
                )
            })
        {
            return true;
        }
        let dims = data[0].shape.known_dims();
        let Some(form) = StreamGridForm::select(name, n, dims.as_ref().map(|d| d.len())) else {
            return false;
        };
        if data[..n].iter().any(|a| {
            !matches!(a.kind, ValueKindFact::Unknown)
                && a.numeric()
                    .is_none_or(|v| v.domain == NumericDomain::Complex)
        }) {
            return false;
        }
        let count = form.dimensions * if form.explicit { 2 } else { 1 };
        let mut sizes = [None; 3];
        for arg in &data[..count] {
            if let Some(shape) = arg.shape.known_dims() {
                if shape.len() != form.dimensions {
                    return false;
                }
                for (known, size) in sizes.iter_mut().zip(shape.iter().copied()) {
                    if let Some(v) = size {
                        if v < 2 || known.is_some_and(|k| k != v) {
                            return false;
                        }
                        *known = Some(v);
                    }
                }
            }
        }
        true
    });
    if !valid {
        diagnostics.push(argument_error(
            "RM-STREAM-GRID",
            "Expected matching vector fields, starting coordinates and optional step settings",
            0,
        ));
    }
    let output = if draw {
        ValueFact::unknown(DynamicReason::RuntimeValue)
    } else {
        ValueFact::proven(
            ValueKindFact::Cell(CellFact {
                element: Box::new(ValueFact::unknown(DynamicReason::RuntimeValue)),
                elements: vec![],
                elements_complete: false,
            }),
            ShapeFact::from(vec![Some(1), None]),
            StorageFact::Unknown,
        )
    };
    finish_fixed_outputs(entry, request, vec![output], diagnostics)
}
const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const X: BuiltinParamDescriptor = param("X", "Grid coordinate along x.");
const Y: BuiltinParamDescriptor = param("Y", "Grid coordinate along y.");
const Z: BuiltinParamDescriptor = param("Z", "Grid coordinate along z.");
const U: BuiltinParamDescriptor = param("U", "Vector component along x.");
const V: BuiltinParamDescriptor = param("V", "Vector component along y.");
const W: BuiltinParamDescriptor = param("W", "Vector component along z.");
const STARTX: BuiltinParamDescriptor = param("startX", "Starting coordinate along x.");
const STARTY: BuiltinParamDescriptor = param("startY", "Starting coordinate along y.");
const STARTZ: BuiltinParamDescriptor = param("startZ", "Starting coordinate along z.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..param("options", "Step size or [step maxvert].")
};
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::AxesHandle,
    ..param("ax", "Target axes.")
};
const VERTS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..param("verts", "Cell array of vertex matrices.")
};
const STYLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    ..param("properties", "Line property names and values.")
};
const H: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..param("h", "Line handles.")
};
// Computing vertices never opens a figure or invokes a graphics callback.
const VERTEX_CONTRACT: BuiltinContractDeclaration = BuiltinContractDeclaration {
    purity: BuiltinPurity::Pure,
    async_behavior: BuiltinAsyncBehavior::NeverSuspends,
    effects: &[runmat_types::EffectKind::MayThrow],
    capabilities: &[],
    ..super::surf::SURF_CATALOG_ENTRY.contract
};

macro_rules! entry {
 ($name:literal,$summary:literal,$example:literal,$check:literal,$plot:expr,$forms:expr)=>{BuiltinCatalogEntry{
    identity:BuiltinCatalogIdentity{name:$name},provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
    descriptor:&BuiltinDescriptor{signatures:$forms,output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,errors:&[COORDINATE_ERROR_TOO_MANY_OUTPUTS]},
    documentation:BuiltinDocumentation{authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),slug:Some($name),keywords:&["vector field","streamlines"],summary:$summary,
    description:"Pass one array per vector component and one starting coordinate per dimension. Prepend monotonic meshgrid arrays to set the coordinates. The default step is 0.1 and each path stops after at most 10000 vertices.",
    examples:&[BuiltinExample::checked("Follow a constant field",$example,$check,if $plot { BuiltinExampleHarness::BrowserGraphics } else { BuiltinExampleHarness::Portable })],
    status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY},
    contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..if $plot { super::surf::SURF_CATALOG_ENTRY.contract } else { VERTEX_CONTRACT }},
    integer_capabilities:&[],extensions:&[],suppress_auto_output:$plot,..super::surf::SURF_CATALOG_ENTRY
 }};
}
pub const STREAM2_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "stream2",
    "Compute 2-D streamline vertices.",
    "p=stream2(ones(3),zeros(3),1,2,[0.5 3]);",
    "assert(isequal(size(p{1}),[3 2]));",
    false,
    &[
        BuiltinSignatureDescriptor {
            label: "stream2(U,V,startX,startY,options)",
            inputs: &[U, V, STARTX, STARTY, OPTIONS],
            outputs: &[VERTS]
        },
        BuiltinSignatureDescriptor {
            label: "stream2(X,Y,U,V,startX,startY,options)",
            inputs: &[X, Y, U, V, STARTX, STARTY, OPTIONS],
            outputs: &[VERTS]
        },
    ]
);
pub const STREAM3_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "stream3",
    "Compute 3-D streamline vertices.",
    "p=stream3(ones(3,3,3),zeros(3,3,3),zeros(3,3,3),1,2,2,[0.5 3]);",
    "assert(isequal(size(p{1}),[3 3]));",
    false,
    &[
        BuiltinSignatureDescriptor {
            label: "stream3(U,V,W,startX,startY,startZ,options)",
            inputs: &[U, V, W, STARTX, STARTY, STARTZ, OPTIONS],
            outputs: &[VERTS]
        },
        BuiltinSignatureDescriptor {
            label: "stream3(X,Y,Z,U,V,W,startX,startY,startZ,options)",
            inputs: &[X, Y, Z, U, V, W, STARTX, STARTY, STARTZ, OPTIONS],
            outputs: &[VERTS]
        },
    ]
);
pub const STREAMLINE_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "streamline",
    "Draw streamlines from a vector field or a cell array of vertices.",
    "p=streamline(ones(3),zeros(3),1,2,[0.5 3]);",
    "assert(isgraphics(p,'line'));",
    true,
    &[
        BuiltinSignatureDescriptor {
            label: "streamline(verts,properties)",
            inputs: &[VERTS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(U,V,startX,startY,options,properties)",
            inputs: &[U, V, STARTX, STARTY, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(X,Y,U,V,startX,startY,options,properties)",
            inputs: &[X, Y, U, V, STARTX, STARTY, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(U,V,W,startX,startY,startZ,options,properties)",
            inputs: &[U, V, W, STARTX, STARTY, STARTZ, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(X,Y,Z,U,V,W,startX,startY,startZ,options,properties)",
            inputs: &[X, Y, Z, U, V, W, STARTX, STARTY, STARTZ, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(ax,verts,properties)",
            inputs: &[AX, VERTS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(ax,U,V,startX,startY,options,properties)",
            inputs: &[AX, U, V, STARTX, STARTY, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(ax,X,Y,U,V,startX,startY,options,properties)",
            inputs: &[AX, X, Y, U, V, STARTX, STARTY, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(ax,U,V,W,startX,startY,startZ,options,properties)",
            inputs: &[AX, U, V, W, STARTX, STARTY, STARTZ, OPTIONS, STYLE],
            outputs: &[H]
        },
        BuiltinSignatureDescriptor {
            label: "streamline(ax,X,Y,Z,U,V,W,startX,startY,startZ,options,properties)",
            inputs: &[AX, X, Y, Z, U, V, W, STARTX, STARTY, STARTZ, OPTIONS, STYLE],
            outputs: &[H]
        },
    ]
);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &STREAM2_CATALOG_ENTRY,
    &STREAM3_CATALOG_ENTRY,
    &STREAMLINE_CATALOG_ENTRY,
];
