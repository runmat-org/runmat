use crate::*;

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("slice"), slug: Some("slice"),
    summary: "Interpolate volume data onto slice planes or a general surface.",
    description: "`slice` displays volume data using Surface objects with independent geometry and interpolated color data. Use scalar or vector locations for orthogonal planes, with empty arrays to omit an axis, or three equal-sized coordinate matrices for one general surface. Omitting X,Y,Z uses column, row and page indices as coordinates.",
    keywords: &["slice", "volume", "interpolation", "surface"],
    related: &["surf", "meshgrid", "griddedInterpolant"],
    sections: &[
        BuiltinDocumentationSection { heading: "Choose a grid and interpolation method", paragraphs: &[
            "V must be a host real single or double array with at least two samples along each of three dimensions. X,Y,Z can be matching coordinate vectors or full orthogonal meshgrid arrays. Each coordinate axis can increase or decrease; follow the same order in the corresponding dimension of V.",
            "The default method is 'linear'; 'nearest' selects the nearest grid point. Use 'cubic' for Keys cubic convolution, for example slice(V,2.25,[],[],'cubic'). Cubic requires at least four samples along each uniformly spaced grid axis. Axes may have different step sizes.",
            "Use finite coordinates inside the volume. For a general surface, give three matching coordinate matrices with at least two rows and two columns each. The returned surface's color data keeps the volume's single or double class.",
            "A leading axes object selects the destination. Input checks and interpolation finish before resolving an implicit target. The shared graphics transaction installs all surfaces and their exact receiver entries before a single presentation handoff. Display requires a selected browser or desktop graphics host capable of rendering Surface scenes.",
            "A vector can select several planes on each axis in a display-only call, such as slice(V,[1.25 2.75],[],[1.25;1.75]). Every plane is prepared before one scene update. A single-plane or general-surface call can return its native Surface object. Assigning a multi-plane result currently refuses because MATLAB handle-array shape and ordering have not been independently qualified.",
        ] },
        BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
            "RunMat rejects assigned multi-plane outputs, all-empty slice locations, singleton volume dimensions and out-of-range or nonfinite query coordinates before changing graphics.",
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
    }, BuiltinExample {
        id: "several-planes", title: "Display several planes in one update",
        program: "V = reshape(1:12,[2 3 2]); slice(V,[1.25 2.75],[],[1.25;1.75]);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::BrowserGraphics, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Figure { minimum_figures: 1, assertions: "assert(numel(get(gca,'Children')) == 4);" },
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
