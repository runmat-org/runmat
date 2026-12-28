//! Axes-relative filled regions. The checker and renderer use the same bounds layout.
use super::annotations::XLINE_CATALOG_ENTRY;
use crate::{
    catalog::inference::{argument_error, finish_fixed, possible_axes_target},
    *,
};
use runmat_types::{
    standard, CallInference, CallRequest, NumericDomain, ObjectFact, ShapeFact, StorageFact,
    ValueFact, ValueKindFact,
};

#[derive(Debug, Clone, Copy)]
pub enum RegionLayout {
    Rows(usize),
    Columns(usize),
    Vectors(usize),
}
impl RegionLayout {
    pub fn count(self) -> usize {
        match self {
            Self::Rows(n) | Self::Columns(n) | Self::Vectors(n) => n,
        }
    }
    pub fn parse(first: &[usize], second: Option<&[usize]>) -> Result<Self, &'static str> {
        let vector = |dims: &[usize]| match dims {
            [] => Ok(1),
            [n] | [1, n] | [n, 1] => Ok(*n),
            _ => Err("region endpoints must be vectors"),
        };
        let layout = if let Some(second) = second {
            let n = vector(first)?;
            if vector(second)? != n {
                return Err("region endpoint vectors must have equal length");
            }
            Self::Vectors(n)
        } else {
            match first {
                [2, n] => Self::Columns(*n),
                [n, 2] => Self::Rows(*n),
                _ => return Err("expected a 2-by-n or n-by-2 region matrix"),
            }
        };
        if layout.count() == 0 {
            return Err("expected at least one region");
        }
        Ok(layout)
    }
}

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    let mut diagnostics = vec![];
    let args = &request.arguments;
    let mut candidates = Vec::new();
    for offset in 0..=1 {
        if args.len() <= offset || (offset == 1 && !possible_axes_target(&args[0])) {
            continue;
        }
        let data = &args[offset..];
        let n = if data.len().is_multiple_of(2) { 2 } else { 1 };
        if data[n..].iter().step_by(2).any(|arg| {
            !matches!(
                arg.kind,
                ValueKindFact::Unknown | ValueKindFact::Character | ValueKindFact::String
            )
        }) {
            continue;
        }
        if data[..n].iter().any(|a| match &a.kind {
            ValueKindFact::Numeric(f) => {
                f.domain != NumericDomain::Real || a.storage == StorageFact::Sparse
            }
            ValueKindFact::Unknown => false,
            ValueKindFact::Object(o) => o.runtime_class.as_ref().is_some_and(|id| {
                !id.is(standard::DATETIME)
                    && !id.is(standard::DURATION)
                    && !id.is(standard::CATEGORICAL)
            }),
            _ => true,
        }) {
            continue;
        }
        let dims = data[..n]
            .iter()
            .map(|a| {
                a.shape
                    .known_dims()?
                    .iter()
                    .copied()
                    .collect::<Option<Vec<_>>>()
            })
            .collect::<Option<Vec<_>>>();
        if let Some(dims) = dims {
            if let Ok(layout) = RegionLayout::parse(&dims[0], dims.get(1).map(Vec::as_slice)) {
                candidates.push(Some(layout.count()));
            }
        } else {
            candidates.push(None)
        }
    }
    if candidates.is_empty() {
        diagnostics.push(argument_error(
            "RM-CATALOG-REGION-BOUNDS",
            "expected a region matrix or two endpoint vectors and optional property pairs",
            0,
        ));
    }
    let count = if candidates.len() == 1 {
        candidates[0]
    } else {
        None
    };
    finish_fixed(
        entry,
        request,
        ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(standard::GRAPHICS_CONSTANT_REGION.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: Some(true),
            }),
            ShapeFact::from(vec![count, Some(1)]),
            StorageFact::Opaque,
        ),
        diagnostics,
    )
}

const fn input(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        description,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
    }
}
const AX: BuiltinParamDescriptor = input("ax", "Target axes.");
const MATRIX: BuiltinParamDescriptor = input("bounds", "One interval per column or row.");
const A: BuiltinParamDescriptor = input("a", "Starting coordinates.");
const B: BuiltinParamDescriptor = input("b", "Ending coordinates.");
const PROPS: BuiltinParamDescriptor = BuiltinParamDescriptor {
    arity: BuiltinParamArity::Variadic,
    ..input("props", "Region property names and values.")
};
const GRID_OUTPUTS: &[BuiltinParamDescriptor] = &[input("h", "ConstantRegion handles.")];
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
macro_rules! region {
    ($name:literal,$code:literal,$summary:literal)=>{
        BuiltinCatalogEntry{
            identity:BuiltinCatalogIdentity{name:$name},
            provenance:BuiltinCatalogProvenance::new(file!(),module_path!()),
            descriptor:&BuiltinDescriptor{
                signatures:&[
                    signature(concat!("h = ",$name,"(bounds,...)"),&[MATRIX,PROPS]),
                    signature(concat!("h = ",$name,"(a,b,...)"),&[A,B,PROPS]),
                    signature(concat!("h = ",$name,"(ax,bounds,...)"),&[AX,MATRIX,PROPS]),
                    signature(concat!("h = ",$name,"(ax,a,b,...)"),&[AX,A,B,PROPS]),
                ],
                output_mode:BuiltinOutputMode::Fixed,completion_policy:BuiltinCompletionPolicy::Public,
                errors:&[BuiltinErrorDescriptor{
                    code:concat!("RM.",$code,".INVALID_ARGUMENT"),identifier:Some(concat!("RunMat:",$name,":InvalidArgument")),
                    message:concat!($name,": invalid region"),when:"Coordinates or property pairs are invalid.",
                },BuiltinErrorDescriptor{
                    code:concat!("RM.",$code,".TOO_MANY_OUTPUTS"),identifier:Some(concat!("RunMat:",$name,":TooManyOutputs")),
                    message:concat!($name,": too many outputs"),when:"More than one output is requested.",
                }],
            },
            contract:BuiltinContractDeclaration{inference_rule:BuiltinInferenceRule::Identity(IdentityInferenceRule::new(infer)),..XLINE_CATALOG_ENTRY.contract},
            documentation:BuiltinDocumentation{
                authority:BuiltinDocumentationAuthority::Catalog,title:Some($name),slug:Some($name),
                keywords:&["axes","interval","region"],related:&["xline","yline"],
                summary:$summary,description:"Pass equal-length endpoint vectors or a 2-by-n or n-by-2 matrix. Infinite endpoints extend to the axes limits. FaceColor and FaceAlpha control the fill. Set EdgeColor to show the boundaries.",
                examples:&[BuiltinExample::checked("Highlight an interval",concat!("plot(1:5); h = ",$name,"(2,4,'FaceColor','red');"),"assert(isgraphics(h,'constantregion'));",BuiltinExampleHarness::BrowserGraphics)],
                status:Some(BuiltinDocumentationStatus::Partial),..BuiltinDocumentation::EMPTY
            },
            integer_capabilities:&[],..XLINE_CATALOG_ENTRY
        }
    }
}
pub const XREGION_CATALOG_ENTRY: BuiltinCatalogEntry = region!(
    "xregion",
    "XREGION",
    "Shade vertical bands between x-coordinates."
);
pub const YREGION_CATALOG_ENTRY: BuiltinCatalogEntry = region!(
    "yregion",
    "YREGION",
    "Shade horizontal bands between y-coordinates."
);
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] =
    &[&XREGION_CATALOG_ENTRY, &YREGION_CATALOG_ENTRY];
