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
            "Slice locations and surface coordinates must be finite. A location outside the volume is allowed: as with interp3, its color data is NaN, and that part of the slice is not drawn. For a general surface, give three matching coordinate matrices with at least two rows and two columns each. The returned surface's color data keeps the volume's single or double class.",
            "A leading axes object selects the destination. Input checks and interpolation finish before resolving an implicit target. The shared graphics transaction installs all surfaces and their exact receiver entries before a single presentation handoff. Display requires a selected browser or desktop graphics host capable of rendering Surface scenes.",
            "A vector can select several planes on each axis, such as s = slice(V,[1.25 2.75],[],[1.25;1.75]). Every plane is prepared before one scene update. The output is a column of Surface objects: the x planes first, then the y planes, then the z planes, each in the order given. A general-surface call returns one Surface.",
        ] },
        BuiltinDocumentationSection { heading: "Current limits", paragraphs: &[
            "When xslice, yslice and zslice are all empty, slice draws no plane and returns []. RunMat rejects singleton volume dimensions and nonfinite query coordinates before changing graphics.",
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
    }, BuiltinExample {
        id: "assigned-planes", title: "Return one Surface per plane",
        program: "[X,Y,Z] = meshgrid(-2:.2:2); V = X.*exp(-X.^2-Y.^2-Z.^2); s = slice(X,Y,Z,V,[-1.2 .8 2],2,[-2 -.2]);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::BrowserGraphics, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Figure { minimum_figures: 1, assertions: "assert(isequal(size(s),[6 1])); assert(all(get(s(4),'YData') == 2, 'all'));" },
    }, BuiltinExample {
        id: "outside-plane", title: "A plane outside the volume has NaN color data",
        program: "V = reshape(1:8,[2 2 2]); s = slice(V,5,[],[]);",
        display_output: None, compatibility: BuiltinExampleCompatibility::Matlab,
        harness: BuiltinExampleHarness::BrowserGraphics, fixture: BuiltinExampleFixture::None,
        requirements: BuiltinExampleRequirements::NONE,
        verification: BuiltinExampleVerification::Figure { minimum_figures: 1, assertions: "assert(all(isnan(get(s,'CData')), 'all'));" },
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
