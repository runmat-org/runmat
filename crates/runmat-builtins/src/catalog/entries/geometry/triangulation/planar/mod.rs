use crate::*;
use runmat_types::{EffectKind, ExecutionStackRequirement};
const fn entry(
    name: &'static str,
    documentation: BuiltinDocumentation,
    descriptor: &'static BuiltinDescriptor,
) -> BuiltinCatalogEntry {
    BuiltinCatalogEntry {
        audience: crate::BuiltinCatalogAudience::Public,
        provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
        identity: BuiltinCatalogIdentity { name },
        category: "geometry/triangulation",
        documentation,
        descriptor,
        contract: BuiltinContractDeclaration {
            maturity: BuiltinContractMaturity::Incomplete,
            inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                inference::infer,
            )),
            compatibility: BuiltinCompatibility::Matlab,
            async_behavior: BuiltinAsyncBehavior::MaySuspend,
            purity: BuiltinPurity::Pure,
            semantic_kind: BuiltinSemanticKind::General,
            workspace_effect: None,
            environment_effect: None,
            effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
            capabilities: &[],
        },
        placement: BuiltinPlacementContract {
            preparation: BuiltinOperandPreparation::RuntimeOwned,
            portability: BuiltinPortability::NativeAndWasm,
            accelerator: BuiltinAcceleratorPolicy::Optional,
            residency: BuiltinResidencyPolicy::GatherToHost,
            fusion: BuiltinFusionPolicy::Boundary,
            distributed: BuiltinDistributedPolicy::MaterializeArguments,
        },
        link: BuiltinLinkContract {
            reachability: BuiltinReachability::Always,
            policy: BuiltinLinkPolicy::PortableRuntime,
            execution_stack: ExecutionStackRequirement::Any,
            artifact_dependencies: &[],
        },
        bindings: &REQUIRED_DEFAULT_BINDING,
        extensions: &[],
        integer_capabilities: &[],
        integer_audit: None,
        suppress_auto_output: false,
    }
}
use runmat_types::{
    CallInference, CallRequest, NumericClass, NumericDomain, NumericFact, ResidencyFact, ShapeFact,
    StorageFact, ValueFact, ValueKindFact,
};
const fn numeric(name: &'static str, description: &'static str) -> BuiltinParamDescriptor {
    BuiltinParamDescriptor {
        name,
        ty: BuiltinParamType::NumericArray,
        arity: BuiltinParamArity::Required,
        default: None,
        description,
    }
}
const P: &[BuiltinParamDescriptor] = &[numeric("P", "N-by-2 matrix of finite planar points.")];
const XY: &[BuiltinParamDescriptor] = &[
    numeric("x", "Horizontal coordinates."),
    numeric("y", "Vertical coordinates."),
];
mod polygon;
mod inference {
    use super::*;
    use crate::catalog::inference::{argument_error, finish_fixed_outputs};
    pub(super) fn infer(request: &CallRequest, entry: &BuiltinCatalogEntry) -> CallInference {
        let mut diagnostics = vec![];
        let diagram = entry.identity.name == "voronoi";
        let max = if diagram { 3 } else { 2 };
        if !(1..=max).contains(&request.arguments.len()) {
            diagnostics.push(argument_error(
                "RM-PLANAR-ARITY",
                if diagram {
                    "Expected a triangulation or two coordinate vectors and optional connectivity"
                } else {
                    "Expected a point matrix or two coordinate vectors"
                },
                request.arguments.len().saturating_sub(1),
            ));
        }
        let numeric = |shape: Vec<Option<usize>>| {
            let mut fact = ValueFact::proven(
                ValueKindFact::Numeric(NumericFact {
                    class: NumericClass::Double,
                    domain: NumericDomain::Real,
                }),
                ShapeFact::from(shape),
                StorageFact::Dense,
            );
            fact.residency = ResidencyFact::Host;
            fact
        };
        let outputs = if diagram {
            if request.outputs.requested.known_count() == Some(2) {
                vec![numeric(vec![Some(2), None]); 2]
            } else {
                vec![ValueFact::unknown(
                    runmat_types::DynamicReason::RuntimeValue,
                )]
            }
        } else if entry.identity.name == "convhull" {
            vec![
                numeric(vec![None, Some(1)]),
                numeric(vec![Some(1), Some(1)]),
            ]
        } else {
            vec![numeric(vec![None, Some(3)])]
        };
        finish_fixed_outputs(entry, request, outputs, diagnostics)
    }
}
pub const CONVHULL_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "k = convhull(P)",
            inputs: P,
            outputs: &[numeric("k", "Boundary indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "[k,a] = convhull(P)",
            inputs: P,
            outputs: &[
                numeric("k", "Boundary indices."),
                numeric("a", "Area of the hull."),
            ],
        },
        BuiltinSignatureDescriptor {
            label: "k = convhull(x,y)",
            inputs: XY,
            outputs: &[numeric("k", "Boundary indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "[k,a] = convhull(x,y)",
            inputs: XY,
            outputs: &[
                numeric("k", "Boundary indices."),
                numeric("a", "Area of the hull."),
            ],
        },
    ],
    output_mode: BuiltinOutputMode::ByRequestedOutputCount,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        super::DELAUNAY_TRI_ERROR_INVALID_ARGUMENT,
        super::DELAUNAY_TRI_ERROR_UNSUPPORTED,
    ],
};
pub const CONVHULL_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "convhull",
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("convhull"),
        slug: Some("convhull"),
        summary: "Find the convex hull of planar points.",
        description: "The column of one-based row indices follows the boundary counterclockwise and repeats the first index. The second output gives the enclosed area. Supply at least three noncollinear points.",
        keywords: &[
            "convhull",
            "geometry"
        ],
        related: &[
            "DelaunayTri"
        ],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Coordinates",
                paragraphs: &[
                    "Supply a two-column point matrix or two equal-length coordinate vectors. Use finite floating-point values."
                ]
            }
        ],
        examples: &[
            BuiltinExample {
                id: "convhull-planar",
                title: "Find the convex hull of planar points.",
                program: "[k,a] = convhull([0 0; 4 0; 0 4; 1 1]);",
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(k(1)==k(end) && numel(k)==4 && a==8);"
                }
            }
        ],
        example_exemption: None,
        faqs: &[],
        links: &[
            BuiltinDocumentationLink {
                label: "DelaunayTri",
                target: BuiltinDocumentationLinkTarget::Builtin("DelaunayTri")
            }
        ],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[
                BuiltinDocumentationLink {
                    label: "Planar geometry",
                    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/geometry/triangulation/planar.rs")
                }
            ],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Planar coordinates",
                    location: "builtins::geometry::triangulation::tests::delaunaytri_accepts_coordinate_vectors"
                }
            ],
            notes: &[]
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial)
    },
    &CONVHULL_DESCRIPTOR,
);
pub const DELAUNAY_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "T = delaunay(P)",
            inputs: P,
            outputs: &[numeric("T", "Triangle vertex indices.")],
        },
        BuiltinSignatureDescriptor {
            label: "T = delaunay(x,y)",
            inputs: XY,
            outputs: &[numeric("T", "Triangle vertex indices.")],
        },
    ],
    output_mode: BuiltinOutputMode::Fixed,
    completion_policy: BuiltinCompletionPolicy::Public,
    errors: &[
        super::DELAUNAY_TRI_ERROR_INVALID_ARGUMENT,
        super::DELAUNAY_TRI_ERROR_UNSUPPORTED,
    ],
};
pub const DELAUNAY_CATALOG_ENTRY: BuiltinCatalogEntry = entry(
    "delaunay",
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some("delaunay"),
        slug: Some("delaunay"),
        summary: "Triangulate planar points.",
        description: "Each row contains three one-based vertex indices in counterclockwise order. Duplicate points use the first input row. Collinear inputs produce an empty triangle list.",
        keywords: &[
            "delaunay",
            "geometry"
        ],
        related: &[
            "DelaunayTri"
        ],
        sections: &[
            BuiltinDocumentationSection {
                heading: "Coordinates",
                paragraphs: &[
                    "Supply a two-column point matrix or two equal-length coordinate vectors. Use finite floating-point values."
                ]
            }
        ],
        examples: &[
            BuiltinExample {
                id: "delaunay-planar",
                title: "Triangulate planar points.",
                program: "t = delaunay([0 0; 4 0; 0 4; 1 1]);",
                display_output: None,
                compatibility: BuiltinExampleCompatibility::Matlab,
                harness: BuiltinExampleHarness::Portable,
                fixture: BuiltinExampleFixture::None,
                requirements: BuiltinExampleRequirements::NONE,
                verification: BuiltinExampleVerification::Assertions {
                    source: "assert(isequal(size(t),[3 3]));"
                }
            }
        ],
        example_exemption: None,
        faqs: &[],
        links: &[
            BuiltinDocumentationLink {
                label: "DelaunayTri",
                target: BuiltinDocumentationLinkTarget::Builtin("DelaunayTri")
            }
        ],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[
                BuiltinDocumentationLink {
                    label: "Planar geometry",
                    target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/geometry/triangulation/planar.rs")
                }
            ],
            verification: &[
                BuiltinEvidenceReference {
                    kind: BuiltinEvidenceKind::UnitTest,
                    label: "Planar coordinates",
                    location: "builtins::geometry::triangulation::tests::delaunaytri_accepts_coordinate_vectors"
                }
            ],
            notes: &[]
        },
        introduced: None,
        status: Some(BuiltinDocumentationStatus::Partial)
    },
    &DELAUNAY_DESCRIPTOR,
);
const TRIANGULATION: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..numeric("DT", "Planar triangulation object.")
}];
const XYT: &[BuiltinParamDescriptor] = &[
    numeric("x", "Horizontal coordinates."),
    numeric("y", "Vertical coordinates."),
    numeric("T", "One-based triangle indices."),
];
const HANDLES: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    ty: BuiltinParamType::Any,
    ..numeric("h", "Graphics handles for sites and edges.")
}];
const SEGMENTS: &[BuiltinParamDescriptor] = &[
    numeric("vx", "Horizontal edge coordinates."),
    numeric("vy", "Vertical edge coordinates."),
];
pub const VORONOI_DESCRIPTOR: BuiltinDescriptor = BuiltinDescriptor {
    signatures: &[
        BuiltinSignatureDescriptor {
            label: "h = voronoi(DT)",
            inputs: TRIANGULATION,
            outputs: HANDLES,
        },
        BuiltinSignatureDescriptor {
            label: "[vx,vy] = voronoi(DT)",
            inputs: TRIANGULATION,
            outputs: SEGMENTS,
        },
        BuiltinSignatureDescriptor {
            label: "h = voronoi(x,y)",
            inputs: XY,
            outputs: HANDLES,
        },
        BuiltinSignatureDescriptor {
            label: "[vx,vy] = voronoi(x,y)",
            inputs: XY,
            outputs: SEGMENTS,
        },
        BuiltinSignatureDescriptor {
            label: "h = voronoi(x,y,T)",
            inputs: XYT,
            outputs: HANDLES,
        },
        BuiltinSignatureDescriptor {
            label: "[vx,vy] = voronoi(x,y,T)",
            inputs: XYT,
            outputs: SEGMENTS,
        },
    ],
    ..CONVHULL_DESCRIPTOR
};
pub const VORONOI_CATALOG_ENTRY: BuiltinCatalogEntry = {
    let mut result = entry(
    "voronoi",
    BuiltinDocumentation {
            authority: BuiltinDocumentationAuthority::Catalog,
            title: Some("voronoi"),
            slug: Some("voronoi"),
            summary: "Construct a planar Voronoi diagram.",
            description: "Two outputs return 2-by-N matrices of edge endpoint coordinates. Boundary rays extend beyond the sites. With one output the plot returns handles for the sites and edges.",
            keywords: &[
                "voronoi",
                "geometry"
            ],
            related: &[
                "DelaunayTri"
            ],
            sections: &[
                BuiltinDocumentationSection {
                    heading: "Coordinates",
                    paragraphs: &[
                        "Supply a DelaunayTri object or two finite coordinate vectors with optional one-based connectivity."
                    ]
                }
            ],
            examples: &[
                BuiltinExample {
                    id: "voronoi-planar",
                    title: "Construct a planar Voronoi diagram.",
                    program: "[u,v] = voronoi([0;4;0;1],[0;0;4;1]);",
                    display_output: None,
                    compatibility: BuiltinExampleCompatibility::Matlab,
                    harness: BuiltinExampleHarness::Portable,
                    fixture: BuiltinExampleFixture::None,
                    requirements: BuiltinExampleRequirements::NONE,
                    verification: BuiltinExampleVerification::Assertions {
                        source: "assert(isequal(size(u),[2 6]) && isequal(size(v),size(u)));"
                    }
                }
            ],
            example_exemption: None,
            faqs: &[],
            links: &[
                BuiltinDocumentationLink {
                    label: "DelaunayTri",
                    target: BuiltinDocumentationLinkTarget::Builtin("DelaunayTri")
                }
            ],
            media: &[],
            evidence: BuiltinDocumentationEvidence {
                implementation: &[
                    BuiltinDocumentationLink {
                        label: "Planar geometry",
                        target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/builtins/geometry/triangulation/voronoi.rs")
                    }
                ],
                verification: &[
                    BuiltinEvidenceReference {
                        kind: BuiltinEvidenceKind::UnitTest,
                        label: "Planar coordinates",
                        location: "builtins::geometry::triangulation::tests::delaunaytri_accepts_coordinate_vectors"
                    }
                ],
                notes: &[]
            },
            introduced: None,
            status: Some(BuiltinDocumentationStatus::Partial)
        },
        &VORONOI_DESCRIPTOR,
);
    result.contract.purity = BuiltinPurity::Impure;
    result.contract.effects = &[
        EffectKind::UserInterface,
        EffectKind::MaySuspend,
        EffectKind::MayThrow,
    ];
    result.suppress_auto_output = true;
    result
};
pub(super) const ENTRIES: &[&BuiltinCatalogEntry] = &[
    &CONVHULL_CATALOG_ENTRY,
    &DELAUNAY_CATALOG_ENTRY,
    &VORONOI_CATALOG_ENTRY,
    &polygon::SHAPE,
    &polygon::AREA,
];
