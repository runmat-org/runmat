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

use crate::catalog::inference::finish_fixed;
use crate::*;
use runmat_types::{CallInference, CallRequest, DynamicReason, ValueFact};

pub(super) const ENTRIES: &[&crate::BuiltinCatalogEntry] = &[
    &FIXED_INTERP1_CATALOG_ENTRY,
    &FIXED_INTERP2_CATALOG_ENTRY,
    &FIXED_INTERP3_CATALOG_ENTRY,
    &FIXED_INTERPN_CATALOG_ENTRY,
];

fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
    finish_fixed(
        entry,
        request,
        ValueFact::unknown(DynamicReason::Unspecified),
        Vec::new(),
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
