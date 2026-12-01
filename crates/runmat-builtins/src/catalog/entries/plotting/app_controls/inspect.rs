//! Catalog entry for `inspect`, the Property Inspector request.

use super::UISTYLE_CATALOG_ENTRY;
use crate::*;

const fn param(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}

pub const INSPECT_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "inspect",
            inputs: &[],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "inspect(obj)",
            inputs: &[param(
                "obj",
                "A graphics object or a vector of graphics objects, such as [ax1 ax2].",
            )],
            outputs: &[],
        },
        BuiltinSignatureDescriptor {
            label: "inspect -close",
            inputs: &[param("'-close'", "Close the Property Inspector.")],
            outputs: &[],
        },
    ],
    errors: &[],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
};

const LINKS: &[BuiltinDocumentationLink] = &[BuiltinDocumentationLink {
    label: "MATLAB R2026a reference",
    target: BuiltinDocumentationLinkTarget::Source(
        "https://www.mathworks.com/help/releases/R2026a/matlab/ref/inspect.html",
    ),
}];

pub const INSPECT_CATALOG_ENTRY: BuiltinCatalogEntry = BuiltinCatalogEntry {
    identity: BuiltinCatalogIdentity { name: "inspect" },
    provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
    documentation: BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("inspect"),
        slug: Some("inspect"),
        summary: "Open the Property Inspector to view and edit graphics object properties.",
        description: "Use `inspect` to show the properties of the current figure, `inspect(h)` for one graphics object, `inspect([h1 h2])` for the properties several objects share, and `inspect -close` to close the inspector.",
        related: &["get", "set", "gcf", "gca", "uifigure"],
        keywords: &["property inspector", "properties", "graphics", "edit", "ui"],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Choose what to inspect",
                paragraphs: &[
                    "`inspect` with no argument shows the current figure. When no figure exists, it opens an empty inspector and does not create a figure.",
                    "`inspect(obj)` shows every property of `obj` with its current value. With a vector of objects, the inspector lists only the properties all of them have. A property whose values differ between the objects shows as mixed.",
                    "A deleted object, or any element that is not a graphics object, is an error and leaves the inspector unchanged.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Edit properties",
                paragraphs: &[
                    "Changing a value in the inspector sets that property on every inspected object, as `set(obj, Name, Value)` does, and redraws the figure. `Type`, `Parent`, `Children`, `Number` and `BeingDeleted` are shown but cannot be edited.",
                    "Each `inspect` call replaces the objects in the inspector. `inspect -close` closes it.",
                ],
            },
            BuiltinDocumentationSection {
                heading: "Where the inspector appears",
                paragraphs: &[
                    "The application that runs the session draws the inspector next to the figure, in RunMat Desktop or in the browser. A session without one, such as a headless batch run, reports `RunMat:host:PropertyInspectorUnavailable`.",
                ],
            },
        ],
        example_exemption: Some("The Property Inspector is a panel drawn by the application, which the documentation example harness does not provide. Runtime tests with a recording host and the headless Chromium tests in runmat-wasm run every form."),
        links: LINKS,
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
        ..BuiltinDocumentation::EMPTY
    },
    descriptor: &INSPECT_DESCRIPTOR,
    suppress_auto_output: true,
    ..UISTYLE_CATALOG_ENTRY
};
