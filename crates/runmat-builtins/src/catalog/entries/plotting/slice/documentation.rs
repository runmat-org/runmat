use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("slice"), slug: Some("slice"),
    summary: "Interpolate volume data onto one plane or general surface.",
    description: "`slice` creates a native Surface object with independent geometry and interpolated color data. Use one scalar slice location and empty arrays for the other two axes, or three equal-sized coordinate matrices for one general surface. Omitting X,Y,Z uses column, row and page indices as coordinates.",
    keywords: &["slice", "volume", "interpolation", "surface"],
    related: &["surf", "meshgrid", "griddedInterpolant"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a grid and interpolation method", paragraphs: &[
            "V must be a host real single or double array with at least two samples along each of three dimensions. X,Y,Z can be matching coordinate vectors or full orthogonally spaced meshgrid arrays. This implementation requires finite, strictly increasing grid coordinates.",
            "The default method is 'linear'; 'nearest' selects the nearest grid point. Query coordinates must be finite and within the grid. General surfaces require matching coordinate matrices with at least two rows and two columns. Interpolation preserves the volume's single or double color-data class.",
            "A leading axes object selects the destination. Input checks and interpolation finish before resolving an implicit target. The shared graphics transaction installs the complete Surface and exact receiver entry before a single presentation handoff. Display requires a selected browser or desktop graphics host; a missing host is not emulated.",
        ] },
        BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
            "Multiple orthogonal planes, all-empty slice locations, cubic interpolation, decreasing grids, singleton volume dimensions and out-of-range or nonfinite query coordinates are not implemented. These forms fail before changing graphics. MATLAB R2026a documents multiple planes and cubic interpolation; they remain compatibility gaps.",
            "GPU and distributed inputs are not implemented here. MATLAB accepts those inputs and executes slice on the client. Complete finite managed scratch and retained graphics ownership are also unavailable; managed calls refuse through the shared chart admission boundary before extraction or scene mutation.",
            "Presentation can fail after a valid scene is committed. Such a failure retains the scene and must not be retried as an interpolation or provider fallback.",
        ] },
    ],
    examples: &[BuiltinExample {
        id: "single-plane", title: "Slice halfway between two columns",
        program: "V = ones(2,2,2); s = slice(V,1.5,[],[]);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::BrowserGraphics, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Figure { minimum_figures: 1, assertions: "assert(isequal(get(s,'CData'),ones(2)));" },
    }],
    example_exemption: None, faqs: &[], links: &[
        BuiltinDocumentationLink { label: "MATLAB R2026a slice reference", target: BuiltinDocumentationLinkTarget::External("https://www.mathworks.com/help/releases/R2026a/matlab/ref/slice.html") },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Volume slice interpolation and publication", location: "builtins::plotting::slice::tests" }],
        notes: &[],
    },
    introduced: None,
    status: Some(BuiltinDocumentationStatus::Partial),
};
