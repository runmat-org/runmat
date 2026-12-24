use super::*;

const SECTIONS: &[BuiltinDocumentationSection] = &[
    BuiltinDocumentationSection {
        heading: "Select the default profile",
        paragraphs: &[
            "`parallel.defaultProfile` returns the name of the default cluster profile as a character vector. The factory default is `'Processes'`. `oldProfile = parallel.defaultProfile(newProfile)` makes `newProfile` the default and returns the previous default. `newProfile` must be `'Processes'` (or its older name `'local'`) or a profile saved with `saveAsProfile`; any other name raises `RunMat:parallel:defaultProfile:UnknownProfile`.",
            "`parcluster` with no argument returns a cluster for the default profile, and `batch` uses the same default when no cluster or `Profile` is given.",
        ],
    },
    BuiltinDocumentationSection {
        heading: "Save cluster settings as a profile",
        paragraphs: &[
            "`c = parcluster; c.NumWorkers = 2;` changes the cluster object and sets `c.Modified` to true. `saveProfile(c)` saves the changed settings to the profile named by `c.Profile` and sets `c.Modified` to false. `saveAsProfile(c, 'Small')` saves them as a new profile named `Small`, replacing a saved profile of that name, and sets `c.Profile` to `'Small'`.",
            "`parcluster('Small')` and `batch(..., 'Profile', 'Small')` then select the local Processes supervisor with the saved settings. A profile saves `NumWorkers`, which must be a positive integer no larger than the workers the local supervisor can run; `batch` uses it for the `Pool` worker check.",
            "Profiles persist in the application preference store, the same store that `setpref` writes, so they survive the session. Hosts without a preference store report its capability error.",
        ],
    },
];
const EXAMPLES: &[BuiltinExample] = &[BuiltinExample {
    id: "save-a-cluster-profile",
    title: "Save a cluster profile and make it the default",
    program: "c = parcluster;\nc.NumWorkers = 1;\nchanged = c.Modified;\nsaveAsProfile(c, 'OneWorker');\nold = parallel.defaultProfile('OneWorker');\nd = parcluster;\nparallel.defaultProfile(old);",
    display_output: None,
    compatibility: BuiltinExampleCompatibility::Matlab,
    harness: BuiltinExampleHarness::Native,
    fixture: BuiltinExampleFixture::None,
    requirements: BuiltinExampleRequirements::NONE,
    verification: BuiltinExampleVerification::Assertions {
        source: "assert(changed); assert(~c.Modified); assert(strcmp(c.Profile, 'OneWorker')); assert(strcmp(d.Profile, 'OneWorker') && d.NumWorkers == 1);",
    },
}];

pub(super) const fn documentation(
    name: &'static str,
    summary: &'static str,
) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary,
        description: summary,
        keywords: &["parallel", "cluster", "profile", "parcluster"],
        related: &["parcluster", "parallel.defaultProfile", "saveProfile", "saveAsProfile", "batch"],
        sections: SECTIONS,
        examples: EXAMPLES,
        example_exemption: None,
        faqs: &[],
        links: &[
            BuiltinDocumentationLink {
                label: "MATLAB R2026a parallel.defaultProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/parallel.defaultprofile.html",
                ),
            },
            BuiltinDocumentationLink {
                label: "MATLAB R2026a saveProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/saveprofile.html",
                ),
            },
            BuiltinDocumentationLink {
                label: "MATLAB R2026a saveAsProfile",
                target: BuiltinDocumentationLinkTarget::External(
                    "https://www.mathworks.com/help/releases/R2026a/parallel-computing/saveasprofile.html",
                ),
            },
        ],
        media: &[],
        evidence: BuiltinDocumentationEvidence {
            implementation: &[BuiltinDocumentationLink {
                label: "Cluster profile store",
                target: BuiltinDocumentationLinkTarget::Source(
                    "https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/parallel/cluster/profiles.rs",
                ),
            }],
            verification: &[BuiltinEvidenceReference {
                kind: BuiltinEvidenceKind::IntegrationTest,
                label: "Cluster profile regressions",
                location: "crates/runmat-cli/tests/parallel_execution.rs",
            }],
            notes: &[],
        },
        introduced: Some("0.7.3"),
        status: Some(BuiltinDocumentationStatus::Partial),
    }
}

pub(super) const fn setter_documentation(name: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary: "Executable set method of a parallel.cluster.Local property.",
        description: "MethodOnly target of the parallel.cluster.Local class: validates and sets the named property on the cluster handle and marks the cluster Modified.",
        keywords: &[
            "parcluster",
            "NumThreads",
            "PreferredPoolNumWorkers",
            "JobStorageLocation",
        ],
        related: &["parcluster", "saveProfile"],
        example_exemption: Some("MethodOnly cluster member; exercised through the public parcluster example."),
        ..BuiltinDocumentation::EMPTY
    }
}

pub(super) const fn member_documentation(name: &'static str) -> BuiltinDocumentation {
    BuiltinDocumentation {
        authority: BuiltinDocumentationAuthority::Catalog,
        title: Some(name),
        slug: Some(name),
        summary: "Executable NumWorkers member of parallel.cluster.Local.",
        description: "MethodOnly target of the parallel.cluster.Local class: reads or sets NumWorkers on the cluster handle and marks the cluster Modified after a set.",
        keywords: &["parcluster", "NumWorkers"],
        related: &["parcluster", "saveProfile"],
        example_exemption: Some("MethodOnly cluster member; exercised through the public saveAsProfile example."),
        ..BuiltinDocumentation::EMPTY
    }
}
