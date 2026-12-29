use crate::*;

const fn input(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::AxesHandle,
    ..input("ax", "Target axes.")
};
const V: BuiltinParamDescriptor = input(
    "values",
    "Bar lengths with one series per column, or a vector for one series.",
);
const P: BuiltinParamDescriptor = input("positions", "Distinct positions for the rows.");
const BARS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    ..input("options", "Width, group style and color.")
};
const T: BuiltinParamDescriptor = input("T", "Four one-based vertex indices per tetrahedron.");
const X: BuiltinParamDescriptor = input("X", "Three coordinates per vertex.");
const TR: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..input("TR", "A triangulation with points and connectivity.")
};
const C: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Optional,
    ..input("C", "One colormap index per tetrahedron.")
};
const PROPS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::NameValuePairs,
    arity: BuiltinParamArity::Variadic,
    ..input("properties", "Patch property names and values.")
};
const HANDLE_OUTPUTS: &[BuiltinParamDescriptor] =
    &[input("h", "One handle per series or tetrahedron.")];
const fn form(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: HANDLE_OUTPUTS,
    }
}

macro_rules! solid {
    ($name:literal, $code:literal, $signatures:expr, $summary:literal, $details:literal, $example:literal, $check:literal) => {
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
                        when: "Geometry, dimensions or chart options are invalid.",
                    },
                    COORDINATE_ERROR_TOO_MANY_OUTPUTS,
                ],
            },
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                keywords: &["3-D", "geometry"],
                related: &["surf", "patch"],
                summary: $summary,
                description: $details,
                examples: &[BuiltinExample::checked(
                    $summary,
                    $example,
                    $check,
                    BuiltinExampleHarness::BrowserGraphics,
                )],
                status: Some(BuiltinDocumentationStatus::Partial),
                ..BuiltinDocumentation::EMPTY
            },
            integer_capabilities: &[],
            ..super::bar::BAR_CATALOG_ENTRY
        }
    };
}
pub const BAR3_CATALOG_ENTRY:BuiltinCatalogEntry=solid!(
    "bar3","BAR3",
    &[
        form("bar3(z,...)",&[V,BARS]),
        form("bar3(y,z,...)",&[P,V,BARS]),
        form("bar3(ax,z,...)",&[AX,V,BARS]),
        form("bar3(ax,y,z,...)",&[AX,P,V,BARS]),
    ],
    "Draw vertical bars in three dimensions.",
    "Supply heights alone or specify y positions first. Each column of a matrix creates a surface series. Choose detached, grouped or stacked bars and optionally supply the width and color.",
    "h = bar3([1 2; 3 4],0.6,'grouped');",
    "assert(numel(h)==2);"
);
pub const BAR3H_CATALOG_ENTRY:BuiltinCatalogEntry=solid!(
    "bar3h","BAR3H",
    &[
        form("bar3h(y,...)",&[V,BARS]),
        form("bar3h(z,y,...)",&[P,V,BARS]),
        form("bar3h(ax,y,...)",&[AX,V,BARS]),
        form("bar3h(ax,z,y,...)",&[AX,P,V,BARS]),
    ],
    "Draw horizontal bars in three dimensions.",
    "Bars extend along the y-axis. Supply z positions before the lengths or use row indices. Each column of a matrix creates a surface series. Choose detached, grouped or stacked bars and optionally supply the width and color.",
    "h = bar3h([1 2; 3 4],'stacked');",
    "assert(numel(h)==2);"
);
pub const TETRAMESH_CATALOG_ENTRY:BuiltinCatalogEntry=solid!(
    "tetramesh","TETRAMESH",
    &[
        form("tetramesh(T,X,C,...)",&[T,X,C,PROPS]),
        form("tetramesh(TR,C,...)",&[TR,C,PROPS]),
    ],
    "Draw a tetrahedral mesh.",
    "Supply the vertex indices and point coordinates or a triangulation. Each tetrahedron creates one patch. Set a color index per cell or pass patch properties such as FaceAlpha and EdgeColor.",
    "h = tetramesh([1 2 3 4],[0 0 0;1 0 0;0 1 0;0 0 1],'FaceAlpha',0.5);",
    "assert(isgraphics(h,'patch'));"
);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &BAR3_CATALOG_ENTRY,
    &BAR3H_CATALOG_ENTRY,
    &TETRAMESH_CATALOG_ENTRY,
];
