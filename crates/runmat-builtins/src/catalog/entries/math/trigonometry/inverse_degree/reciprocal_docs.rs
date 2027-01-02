//! Each entry supplies its own example, reference and implementation link.
macro_rules! documentation {
    ($name:literal,$summary:literal,$related:literal,$example:literal,$check:literal,$reference:literal,$source:literal $(,)?) => {
        crate::BuiltinDocumentation {
            authority: crate::BuiltinDocumentationAuthority::Catalog,
            title: Some($name),
            slug: Some($name),
            summary: $summary,
            description: $summary,
            keywords: &[$name, "trigonometry", "elementwise"],
            related: &[$related],
            sections: &[crate::BuiltinDocumentationSection {
                heading: "Inputs and results",
                paragraphs: &[
                    "The result keeps the input dimensions and floating-point precision. A real array gets complex storage when any element requires a complex result.",
                    "RunMat mode also accepts logical values, characters and exactly representable integers. GPU inputs use a host calculation. This route does not support sparse arrays, tables or timetables.",
                ],
            }],
            examples: &[crate::BuiltinExample {
                id:"scalar",title:$summary,program:$example,display_output:None,
                compatibility:crate::BuiltinExampleCompatibility::Matlab,
                harness:crate::BuiltinExampleHarness::Portable,
                fixture:crate::BuiltinExampleFixture::None,
                requirements:crate::BuiltinExampleRequirements::NONE,
                verification:crate::BuiltinExampleVerification::Assertions{source:$check},
            }],
            example_exemption:None,faqs:&[],media:&[],
            links:&[crate::BuiltinDocumentationLink{label:"MATLAB reference",target:crate::BuiltinDocumentationLinkTarget::External($reference)}],
            evidence:crate::BuiltinDocumentationEvidence{
                implementation:&[crate::BuiltinDocumentationLink{label:"Runtime implementation",target:crate::BuiltinDocumentationLinkTarget::Source($source)}],
                verification:&[],notes:&[],
            },
            introduced:None,status:Some(crate::BuiltinDocumentationStatus::Partial),
        }
    };
}
pub(super) use documentation;
