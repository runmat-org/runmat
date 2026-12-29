use super::annotations::RECTANGLE_CATALOG_ENTRY;
use crate::{
    catalog::inference::{argument_error, finish_fixed},
    *,
};
use runmat_types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArrowPlot {
    Compass,
    Feather,
    Polar,
}
impl ArrowPlot {
    pub fn from_builtin(name: &str) -> Self {
        match name {
            "compass" => Self::Compass,
            "feather" => Self::Feather,
            "compassplot" => Self::Polar,
            _ => unreachable!("arrow builtin"),
        }
    }
    pub fn handle(self) -> StaticClassIdentity {
        if self == Self::Polar {
            standard::GRAPHICS_POLAR_COMPASS
        } else {
            standard::GRAPHICS_LINE
        }
    }
    pub fn series_by_rows(self, matrix: &[usize], vector_len: usize) -> Result<bool, &'static str> {
        match matrix {
            [rows, _] if *rows == vector_len => Ok(false),
            [_, cols] if *cols == vector_len => Ok(true),
            _ => Err("vector length must match one of the matrix dimensions"),
        }
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = Vec::new();
    let kind = ArrowPlot::from_builtin(entry.identity.name);
    if !entry
        .descriptor
        .accepts_input_count(request.arguments.len())
    {
        diagnostics.push(argument_error(
            "RM-CATALOG-ARROW-INPUTS",
            "expected arrow coordinates",
            0,
        ));
    }
    if let Some(first) = request.arguments.first() {
        if !matches!(
            first.kind,
            ValueKindFact::Numeric(_) | ValueKindFact::Object(_) | ValueKindFact::Unknown
        ) || first.shape.known_dims().is_some_and(|d| d.len() > 2)
        {
            diagnostics.push(argument_error(
                "RM-CATALOG-ARROW-DATA",
                "expected a vector or matrix of coordinates, a table, or an axes target",
                0,
            ));
        }
    }
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(kind.handle().owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            ShapeFact::from(vec![None, Some(1)]),
            StorageFact::Opaque,
        ),
        diagnostics,
    )
}
const fn arg(
    name: &'static str,
    ty: BuiltinParamType,
    description: &'static str,
) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty,
        description,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const AX: BuiltinParamDescriptor = arg("ax", BuiltinParamType::AxesHandle, "Target axes.");
const U: BuiltinParamDescriptor = arg(
    "U",
    BuiltinParamType::NumericArray,
    "Horizontal components.",
);
const V: BuiltinParamDescriptor = arg("V", BuiltinParamType::NumericArray, "Vertical components.");
const Z: BuiltinParamDescriptor = arg(
    "Z",
    BuiltinParamType::NumericArray,
    "Real and imaginary components of the arrows.",
);
const THETA: BuiltinParamDescriptor = arg(
    "theta",
    BuiltinParamType::NumericArray,
    "Angles in radians.",
);
const R: BuiltinParamDescriptor = arg("rho", BuiltinParamType::NumericArray, "Arrow radii.");
const TABLE: BuiltinParamDescriptor = arg("tbl", BuiltinParamType::Any, "Source table.");
const A: BuiltinParamDescriptor = arg("thetavar", BuiltinParamType::Any, "Angle variables.");
const B: BuiltinParamDescriptor = arg("rhovar", BuiltinParamType::Any, "Radius variables.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..arg(
        "props",
        BuiltinParamType::NameValuePairs,
        "Appearance properties.",
    )
};
const STYLE: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..arg(
        "LineSpec",
        BuiltinParamType::StyleSpec,
        "Arrow line, marker and color.",
    )
};
const HANDLE_OUTPUTS: &[BuiltinParamDescriptor] =
    &[arg("h", BuiltinParamType::Any, "Graphics handles.")];
const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: HANDLE_OUTPUTS,
    }
}
macro_rules! entry {
    ($name:literal,$code:literal,$summary:literal,$description:literal,$example:literal,$check:literal,$signatures:expr) => {
        BuiltinCatalogEntry {
            identity: BuiltinCatalogIdentity { name: $name },
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            descriptor: &BuiltinDescriptor {
                signatures: $signatures,
                output_mode: BuiltinOutputMode::Fixed,
                completion_policy: BuiltinCompletionPolicy::Public,
                errors: &[
                    BuiltinErrorDescriptor {
                        code: concat!("RM.", $code, ".INVALID_ARGUMENT"),
                        identifier: Some(concat!("RunMat:", $name, ":InvalidArgument")),
                        message: concat!($name, ": invalid argument"),
                        when: "Coordinates, style or target are invalid.",
                    },
                    BuiltinErrorDescriptor {
                        code: concat!("RM.", $code, ".TOO_MANY_OUTPUTS"),
                        identifier: Some(concat!("RunMat:", $name, ":TooManyOutputs")),
                        message: concat!($name, ": too many outputs"),
                        when: "More than one output is requested.",
                    },
                ],
            },
            contract: BuiltinContractDeclaration {
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),
                ..RECTANGLE_CATALOG_ENTRY.contract
            },
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                keywords: &["arrows", "vectors"],
                related: &["quiver", "polarplot"],
                summary: $summary,
                description: $description,
                examples: &[BuiltinExample::checked(
                    "Draw two arrows",
                    $example,
                    $check,
                    BuiltinExampleHarness::BrowserGraphics,
                )],
                status: Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY
            },
            ..RECTANGLE_CATALOG_ENTRY
        }
    };
}
pub const COMPASS_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "compass",
    "COMPASS",
    "Draw arrows from the origin on a circular grid.",
    "Supply Cartesian components or complex numbers. Each arrow has its own line handle.",
    "h = compass([1 -1],[2 3]);",
    "assert(numel(h)==2);",
    &[
        signature("h = compass(Z,LineSpec)", &[Z, STYLE]),
        signature("h = compass(U,V,LineSpec)", &[U, V, STYLE]),
        signature("h = compass(ax,Z,LineSpec)", &[AX, Z, STYLE]),
        signature("h = compass(ax,U,V,LineSpec)", &[AX, U, V, STYLE]),
    ]
);
pub const FEATHER_CATALOG_ENTRY: BuiltinCatalogEntry = entry!(
    "feather",
    "FEATHER",
    "Draw arrows from successive points on the horizontal axis.",
    "Supply Cartesian components or complex numbers. The last line handle represents the baseline.",
    "h = feather([1 -1],[2 3]);",
    "assert(numel(h)==3);",
    &[
        signature("h = feather(Z,LineSpec,...)", &[Z, STYLE, OPTIONS]),
        signature("h = feather(U,V,LineSpec,...)", &[U, V, STYLE, OPTIONS]),
        signature("h = feather(ax,Z,LineSpec,...)", &[AX, Z, STYLE, OPTIONS]),
        signature(
            "h = feather(ax,U,V,LineSpec,...)",
            &[AX, U, V, STYLE, OPTIONS]
        ),
    ]
);
pub const COMPASSPLOT_CATALOG_ENTRY:BuiltinCatalogEntry=entry!("compassplot","COMPASSPLOT","Draw sets of arrows in polar coordinates.","Supply angles in radians and radii, complex coordinates, or table variable selectors. Matrix columns produce separate sets. When a vector matches only the matrix width, each row produces one set.","h = compassplot([0 pi/2],[2 3]);","assert(isgraphics(h));",&[
    signature("h = compassplot(Z,...)",&[Z,OPTIONS]),
    signature("h = compassplot(theta,rho,...)",&[THETA,R,OPTIONS]),
    signature("h = compassplot(tbl,thetavar,rhovar,...)",&[TABLE,A,B,OPTIONS]),
    signature("h = compassplot(ax,Z,...)",&[AX,Z,OPTIONS]),
    signature("h = compassplot(ax,theta,rho,...)",&[AX,THETA,R,OPTIONS]),
    signature("h = compassplot(ax,tbl,thetavar,rhovar,...)",&[AX,TABLE,A,B,OPTIONS]),
]);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &COMPASS_CATALOG_ENTRY,
    &COMPASSPLOT_CATALOG_ENTRY,
    &FEATHER_CATALOG_ENTRY,
];
