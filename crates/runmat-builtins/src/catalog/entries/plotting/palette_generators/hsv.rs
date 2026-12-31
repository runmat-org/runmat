const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("hsv"),
    keywords: &["colormap", "hue", "saturation"],
    examples: &[crate::BuiltinExample::checked(
        "Create a six-color map",
        "c = hsv(6);",
        "assert(isequal(size(c),[6 3]));",
        crate::BuiltinExampleHarness::Native,
    )],
    summary: "Generate a cyclic RGB palette with evenly spaced hues.",
    description: "hsv(m) returns m rows starting at red with saturation and value equal to one. With no argument it uses the current colormap length.",
    ..BuiltinDocumentation::EMPTY
};

super::shared::declare_palette!(
    HSV_CATALOG_ENTRY,
    "hsv",
    Matlab,
    LENGTH_INTEGER_INPUTS,
    DOCUMENTATION
);
