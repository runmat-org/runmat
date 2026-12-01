//! `dims` and `extractdata`: read the format and the data of a dlarray.
//! R2026a references: .../deeplearning/ref/dlarray.dims.html and
//! .../deeplearning/ref/dlarray.extractdata.html.
use super::shared::array_method_entry;
use super::{inference, shared};
use crate::*;

fn infer_dims(
    request: &runmat_types::CallRequest,
    entry: &crate::BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    inference::dims(request, entry)
}

fn infer_extractdata(
    request: &runmat_types::CallRequest,
    entry: &crate::BuiltinCatalogEntry,
) -> runmat_types::CallInference {
    inference::extractdata(request, entry)
}

macro_rules! inspect_documentation {
    ($title:literal, $summary:literal, $description:literal, $section:literal, $program:literal, $verification:literal, $page:literal) => {
        BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some($title),
            slug: Some($title),
            summary: $summary,
            description: $description,
            keywords: &["dlarray", "deep learning", $title],
            related: &["dlarray", "dlgradient", "dlfeval"],
            sections: &[BuiltinDocumentationSection {
                heading: "Behavior",
                paragraphs: &[$section],
            }],
            examples: &[BuiltinExample {
                id: "read-dlarray",
                title: "Read a formatted dlarray",
                program: $program,
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: $verification,
                },
            }],
            example_exemption: None,
            faqs: &[],
            links: &[
                shared::SOURCE,
                BuiltinDocumentationLink {
                    label: "MATLAB reference",
                    target: BuiltinDocumentationLinkTarget::External($page),
                },
            ],
            media: &[],
            evidence: shared::EVIDENCE,
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Stable),
        }
    };
}

array_method_entry!(DLARRAY_DIMS_CATALOG_ENTRY, "dims", DLARRAY_DIMS_DESCRIPTOR,
    inspect_documentation!("dims", "Dimension labels of a dlarray.",
        "dims(X) returns the data format of the dlarray X as a character vector with one label per dimension: S (spatial), C (channel), B (batch), T (time) or U (unspecified).",
        "The labels follow the stored dimension order of X, so a dlarray created with format 'SSCB' returns 'SSCB'. An unformatted dlarray returns an empty character vector.",
        "X = dlarray(rand(4,3,2),'SSC'); d = dims(X);",
        "assert(strcmp(d, 'SSC')); assert(ischar(d)); u = dims(dlarray([1 2 3])); assert(isempty(u) && ischar(u));",
        "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.dims.html"),
    infer_dims);

array_method_entry!(DLARRAY_EXTRACTDATA_CATALOG_ENTRY, "extractdata", DLARRAY_EXTRACTDATA_DESCRIPTOR,
    inspect_documentation!("extractdata", "Extract the data from a dlarray.",
        "Y = extractdata(X) returns the data of the dlarray X as an ordinary numeric array of the same class and size.",
        "The result is untraced: values extracted inside dlfeval do not record gradient operations. Data held on the GPU is returned as a gpuArray.",
        "X = dlarray(single([1 2; 3 4]),'CB'); Y = extractdata(X);",
        "assert(isa(Y, 'single')); assert(isequal(Y, single([1 2; 3 4]))); assert(~isa(Y, 'dlarray'));",
        "https://www.mathworks.com/help/releases/R2026a/deeplearning/ref/dlarray.extractdata.html"),
    infer_extractdata);
