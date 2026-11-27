use super::shared::{array_method_documentation, array_method_entry};
use super::{inference, shared};
use crate::*;

fn infer(
    request: &runmat_types::CallRequest,
    entry: &crate::BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    inference::sum(request, entry)
}

array_method_entry!(HOST_TEMPLATE, "dlarray.sum", DLARRAY_SUM_DESCRIPTOR,
    array_method_documentation!("dlarray.sum", "Sum the elements of a real floating dlarray.",
        "sum(X) adds along the first non-singleton dimension, sum(X, dim) along dimension dim, and sum(X, 'all') adds every element. The result keeps the dlarray Format: sum(Y,1) of a 10-by-2 'CB' dlarray is a 1-by-2 'CB' dlarray.",
        "A = dlarray(single([1 2 3])); B = sum(A, 'all'); assert(isequal(B.Data, single(6)));",
        "assert(strcmp(class(B.Data), 'single')); assert(isequal(size(B.Data), [1 1])); assert(isequal(B.Data, single(6)));"), infer);

const RESIDENT_SOURCE: BuiltinDocumentationLink = BuiltinDocumentationLink {
    label: "Native resident reduction and tape recording",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/deep_learning/model/gpu/sum.rs",
    ),
};

pub const DLARRAY_SUM_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    documentation: BuiltinDocumentation {
        sections: &[
            BuiltinDocumentationSection {
                heading: "Values and precision",
                paragraphs: &[
                    "The result preserves real single or double precision. The host path also reads logical Data as 0 or 1 and returns a double result. Native integer and complex Data are not supported.",
                    "For resident arrays, omit 'all' only for vectors and scalars, where the default reduction also has a scalar result. Resident dimension-specific reductions and the NaN and output-type options are not supported.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Tracing and placement",
                paragraphs: &[
                    "Inside dlfeval, sum records a reverse operation for dlgradient. The adjoint of sum(X,'all') broadcasts the scalar gradient to the input shape; the adjoint of sum(X,dim) copies each output gradient along the reduced dimension.",
                    "For real single or double Data on a provider with a native reduction and adjoint, the result and gradients stay on the owning provider. A missing provider capability reports an error without gathering explicit GPU data.",
                ],
            },
        ],
        faqs: &[],
        links: &[shared::SOURCE, RESIDENT_SOURCE, BuiltinDocumentationLink {
            label: "dlgradient", target: BuiltinDocumentationLinkTarget::Builtin("dlgradient"),
        }],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[shared::SOURCE, RESIDENT_SOURCE],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::UnitTest,
                label: "Native scalar loss and standalone softmax gradients",
                location: "crates/runmat-runtime/src/builtins/deep_learning/autodiff/gradient/resident/tests.rs",
            }],
            ..shared::EVIDENCE
        },
        ..HOST_TEMPLATE.documentation
    },
    contract: BuiltinContractDeclaration {
        async_behavior: BuiltinAsyncBehavior::MaySuspend,
        effects: &[
            runmat_types::EffectKind::EnvironmentRead,
            runmat_types::EffectKind::EnvironmentWrite,
            runmat_types::EffectKind::MaySuspend,
            runmat_types::EffectKind::MayThrow,
        ],
        ..HOST_TEMPLATE.contract
    },
    placement: BuiltinPlacementContract {
        accelerator: BuiltinAcceleratorPolicy::Optional,
        residency: BuiltinResidencyPolicy::Dynamic,
        ..HOST_TEMPLATE.placement
    },
    ..HOST_TEMPLATE
};
