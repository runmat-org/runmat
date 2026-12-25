//! Catalog entries for `fixed.interp1`, `fixed.interp2`, `fixed.interp3` and
//! `fixed.interpn` (runtime owner: math/interpolation/fixed_interp.rs).

mod interp1;
mod interp2;
mod interp3;
mod interpn;

pub use interp1::FIXED_INTERP1_CATALOG_ENTRY;
pub use interp2::FIXED_INTERP2_CATALOG_ENTRY;
pub use interp3::FIXED_INTERP3_CATALOG_ENTRY;
pub use interpn::FIXED_INTERPN_CATALOG_ENTRY;

use crate::catalog::inference::finish_positional;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &FIXED_INTERP1_CATALOG_ENTRY,
    &FIXED_INTERP2_CATALOG_ENTRY,
    &FIXED_INTERP3_CATALOG_ENTRY,
    &FIXED_INTERPN_CATALOG_ENTRY,
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_positional(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
    )
}

const SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "fixed.interp* runtime owner",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/math/interpolation/fixed_interp.rs",
    ),
};

const OUTPUT: [BuiltinParamDescriptor; 1] = [BuiltinParamDescriptor {
    name: "Vq",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "Interpolated values, in the data type of the sample values.",
}];

const METHOD: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "method",
    ty: BuiltinParamType::StringScalar,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Use linear (default) or nearest. fixed.interp1 also accepts next and previous.",
};
const EXTRAPVAL: BuiltinParamDescriptor = BuiltinParamDescriptor {
    name: "extrapval",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Optional,
    default: None,
    description: "Scalar for queries outside the grid. Defaults to NaN. Nonzero values are clamped to the sample range.",
};
