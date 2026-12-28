use crate::*;

const fn input(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const AX: BuiltinParamDescriptor = BuiltinParamDescriptor {
    ty: BuiltinParamType::AxesHandle,
    ..input("ax", "Target axes.")
};
const X: BuiltinParamDescriptor = input("X", "X locations matching Z.");
const Y: BuiltinParamDescriptor = input("Y", "Y locations matching Z.");
const Z: BuiltinParamDescriptor = input("Z", "Vector or matrix of stem heights.");
const TABLE: BuiltinParamDescriptor = input("tbl", "Source table or timetable.");
const XV: BuiltinParamDescriptor = input("xvar", "Variable for the x-axis.");
const YV: BuiltinParamDescriptor = input("yvar", "Variable for the y-axis.");
const ZV: BuiltinParamDescriptor = input("zvar", "Variable for the heights.");
const OPTIONS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..input(
        "options",
        "Line specification, filled markers and stem properties.",
    )
};
const STEM_OUTPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    ty: BuiltinParamType::NumericScalar,
    ..input("h", "Stem chart handle.")
}];
const fn signature(
    label: &'static str,
    inputs: &'static [BuiltinParamDescriptor],
) -> BuiltinSignatureDescriptor {
    BuiltinSignatureDescriptor {
        label,
        inputs,
        outputs: STEM_OUTPUTS,
    }
}

pub const STEM3_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        signature("stem3(Z,...)", &[Z, OPTIONS]),
        signature("stem3(X,Y,Z,...)", &[X, Y, Z, OPTIONS]),
        signature(
            "stem3(tbl,xvar,yvar,zvar,...)",
            &[TABLE, XV, YV, ZV, OPTIONS],
        ),
        signature("stem3(ax,Z,...)", &[AX, Z, OPTIONS]),
        signature("stem3(ax,X,Y,Z,...)", &[AX, X, Y, Z, OPTIONS]),
        signature(
            "stem3(ax,tbl,xvar,yvar,zvar,...)",
            &[AX, TABLE, XV, YV, ZV, OPTIONS],
        ),
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        BuiltinErrorDescriptor {
            code: "RM.STEM3.INVALID_ARGUMENT",
            identifier: Some("RunMat:stem3:InvalidArgument"),
            message: "stem3: invalid input",
            when: "The data sizes, table selectors or appearance options are invalid.",
        },
        COORDINATE_ERROR_TOO_MANY_OUTPUTS,
    ],
};

pub const STEM3_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "stem3" },
    descriptor: &STEM3_DESCRIPTOR,
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("stem3"),
        slug: Some("stem3"),
        keywords: &["stem", "discrete", "3-D"],
        related: &["stem", "plot3", "scatter3"],
        summary: "Draw vertical stems at points in the xy-plane.",
        description: "Pass heights alone to place each stem at its column and row indices. Supply equally sized X, Y and Z arrays for custom locations or select three variables from a table. Use 'filled' for solid markers.",
        examples: &[BuiltinExample::checked(
            "Draw stems on a grid",
            "h = stem3([1 4; -2 3], 'filled');",
            "assert(isequal(get(h,'ZData'),[1 4; -2 3]));",
            BuiltinExampleHarness::BrowserGraphics,
        )],
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    integer_capabilities: &[],
    ..super::stem::STEM_CATALOG_ENTRY
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[&STEM3_CATALOG_ENTRY];
