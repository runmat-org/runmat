use crate::*;

const SOURCE: &str =
    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/image/imresize.rs";

pub(super) const DOCUMENTATION: BuiltinDocumentation = BuiltinDocumentation {
    authority: BuiltinDocumentationAuthority::Catalog,
    title: Some("imresize"), slug: Some("imresize"),
    summary: "Resize an image by a scale factor or to a number of rows and columns.",
    description: "`B = imresize(A, scale)` resizes the first two dimensions of `A` by `scale`; `imresize(A, [numrows numcols])` resizes to that size, and a NaN in either place keeps the aspect ratio. `B` has the class of `A`.",
    keywords: &["imresize", "image", "resize", "scale", "bicubic", "bilinear", "nearest", "antialiasing"],
    related: &["imread", "imshow", "augmentedImageDatastore"],
    sections: &[
        BuiltinDocumentationSection { heading: "Interpolation", paragraphs: &[
            "The method is `\"bicubic\"` by default; `\"bilinear\"` and `\"nearest\"` are also accepted, positionally after the size or as `Method=...`. Each output pixel maps to the input coordinate `u = x/scale + (1 - 1/scale)/2` and takes a weighted sum of the input pixels under the kernel: Keys' cubic convolution (a = -0.5, width 4), a triangle (width 2) or a box (width 1). Pixels beyond the image edge are mirrored, and each output's weights sum to one.",
            "When shrinking, `Antialiasing=true` (the default except for nearest) stretches the kernel by `1/scale`, so the resize also low-pass filters the image. The dimension with the smaller scale factor is resized first.",
            "A scalar `scale` gives `ceil(scale*[rows cols])`. Each page of a multi-page array (for example the three planes of an RGB image) is resized the same way. Integer results round and saturate to the input class; logical results are true where the resized value exceeds 0.5.",
        ]},
    ],
    examples: &[
        BuiltinExample { id: "size", title: "Resize an RGB image to the input size of a network",
            program: "I = uint8(255*rand(384,512,3));\nJ = imresize(I,[227 227]);\nsize(J)", display_output: Some("ans =\n\n   227   227     3"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(size(J),[227 227 3]) && isa(J,'uint8'));" },
        },
        BuiltinExample { id: "scale", title: "Halve an image with each method",
            program: "A = magic(8);\nB = imresize(A,0.5);\nC = imresize(A,0.5,\"nearest\");\nD = imresize(A,[NaN 2],Method=\"bilinear\");\nsize(D)", display_output: Some("ans =\n\n     2     2"),
            compatibility: BuiltinExampleCompatibility::Matlab,
            harness: BuiltinExampleHarness::Portable, fixture: BuiltinExampleFixture::None,
            requirements: BuiltinExampleRequirements::NONE,
            verification: BuiltinExampleVerification::Assertions { source: "assert(isequal(size(B),[4 4]) && isequal(C, A(2:2:end,2:2:end)) && isequal(size(D),[2 2]));" },
        },
    ],
    example_exemption: None,
    faqs: &[
        BuiltinDocumentationFaq { question: "Which interpolation methods are available?", answer: "Nearest, bilinear and bicubic, with antialiasing when shrinking. Other kernels (box, triangle, cubic, lanczos2, lanczos3, or a custom kernel cell array) and the colormap form `[Y,newmap] = imresize(X,map,...)` are not supported and raise RunMat:imresize:InvalidInput." },
        BuiltinDocumentationFaq { question: "Does imresize run on the GPU?", answer: "No. A gpuArray input is gathered and resized on the host." },
    ],
    links: &[
        BuiltinDocumentationLink { label: "imread", target: BuiltinDocumentationLinkTarget::Builtin("imread") },
        BuiltinDocumentationLink { label: "Source", target: BuiltinDocumentationLinkTarget::Source(SOURCE) },
    ],
    media: &[],
    evidence: BuiltinDocumentationEvidence {
        implementation: &[
            BuiltinDocumentationLink { label: "imresize arguments and class", target: BuiltinDocumentationLinkTarget::Source(SOURCE) },
            BuiltinDocumentationLink { label: "Resampling kernels", target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/image/resize.rs") },
        ],
        verification: &[BuiltinEvidenceReference { kind: BuiltinEvidenceKind::UnitTest, label: "Kernels, sizes, NaN dimensions and class", location: "crates/runmat-runtime/src/builtins/image/resize.rs" }],
        notes: &[],
    },
    introduced: None, status: Some(BuiltinDocumentationStatus::Stable),
};
