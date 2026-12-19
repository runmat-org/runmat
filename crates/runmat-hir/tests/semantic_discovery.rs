use runmat_execution::{Digest, DomainContribution, ProgramEnvironment, ProgramRevision};
use runmat_hir::testing::{
    discover_tests, discover_tests_with_materialization, SemanticDiscoveryInput, SemanticTestSource,
};
use runmat_hir::{lower, LoweringContext};
use runmat_test::discovery::{MaterializationResponse, MaterializedValue};

fn revision() -> ProgramRevision {
    ProgramRevision::new(
        Digest::sha256(b"graph"),
        Digest::sha256(b"sources"),
        ProgramEnvironment::new(
            1,
            1,
            Digest::sha256(b"runtime"),
            Digest::sha256(b"catalog"),
            "matlab",
        )
        .unwrap(),
    )
    .unwrap()
    .with_domain_contribution(
        DomainContribution::new("runmat.test.config", Digest::sha256(b"test-config")).unwrap(),
    )
    .unwrap()
}

fn lower_source(source: &str) -> runmat_hir::HirAssembly {
    let program = runmat_parser::parse(source).expect("parse");
    lower(&program, &LoweringContext::empty())
        .expect("lower")
        .assembly
}

#[test]
fn discovers_script_sections_and_function_tests_without_scanning_lines() {
    let script_text = "shared = 1;\n%% adds values\nassert(shared + 1 == 2)\n%% rejects bad input\nassert(1 == 1)\n";
    let function_text = "function tests = solverTest()\n tests = 1;\nend\nfunction testFast(testCase)\nend\nfunction helper()\nend\nfunction slowTest(testCase)\nend\n";
    let script_assembly = lower_source(script_text);
    let function_assembly = lower_source(function_text);
    let sources = [
        SemanticTestSource {
            owner_identity: "standalone:project",
            relative_source_identity: "tests/test_script.m",
            source_text: script_text,
            assembly: &script_assembly,
        },
        SemanticTestSource {
            owner_identity: "standalone:project",
            relative_source_identity: "tests/solverTest.m",
            source_text: function_text,
            assembly: &function_assembly,
        },
    ];
    let discovery = discover_tests(&SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &sources,
    });

    assert_eq!(discovery.suites.len(), 2);
    let script = discovery
        .suites
        .iter()
        .find(|suite| suite.display_name == "test_script")
        .unwrap();
    assert_eq!(
        script
            .tests
            .iter()
            .map(|test| test.display_name.as_str())
            .collect::<Vec<_>>(),
        ["test_script/adds values", "test_script/rejects bad input"]
    );
    assert_eq!(script.tests[0].procedure.source.span.start_line, 3);

    let functions = discovery
        .suites
        .iter()
        .find(|suite| suite.display_name == "solverTest")
        .unwrap();
    assert_eq!(functions.tests.len(), 2);
    assert!(functions
        .tests
        .iter()
        .all(|test| !test.display_name.ends_with("/helper")));
    assert!(discovery.pending_materialization.is_empty());
    discovery.into_plan("native").expect("fully static plan");
}

#[test]
fn discovers_inherited_class_tests_fixtures_tags_and_static_parameters() {
    let base_text = "classdef BaseTest < matlab.unittest.TestCase\n  properties(TestParameter)\n    Mode = {'base-a','base-b'}\n  end\n  methods(TestMethodSetup)\n    function prepare(obj)\n    end\n  end\n  methods(Test)\n    function testInherited(obj)\n    end\n  end\nend";
    let derived_text = "classdef (TestTags={'fast'}) DerivedTest < BaseTest\n%% Documentation only\n  properties(ClassSetupParameter)\n    Seed = {7,3}\n  end\n  methods(TestClassSetup)\n    function setup(obj,Seed)\n    end\n  end\n  properties(TestParameter)\n    Mode = {'a','b'}\n  end\n  methods(Test)\n    function testLocal(~,Mode)\n    end\n  end\n  methods(TestMethodSetup)\n    function prepare(obj)\n    end\n  end\n  methods(TestMethodTeardown)\n    function cleanup(obj)\n    end\n  end\nend";
    let base_assembly = lower_source(base_text);
    let derived_assembly = lower_source(derived_text);
    let sources = [
        SemanticTestSource {
            owner_identity: "registry:acme/solver@1.0.0#sha256:tree",
            relative_source_identity: "tests/BaseTest.m",
            source_text: base_text,
            assembly: &base_assembly,
        },
        SemanticTestSource {
            owner_identity: "registry:acme/solver@1.0.0#sha256:tree",
            relative_source_identity: "tests/DerivedTest.m",
            source_text: derived_text,
            assembly: &derived_assembly,
        },
    ];
    let discovery = discover_tests(&SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &sources,
    });
    let groups = discovery
        .suites
        .iter()
        .filter(|suite| suite.display_name == "DerivedTest")
        .collect::<Vec<_>>();
    assert_eq!(groups.len(), 2);
    assert_ne!(groups[0].fixture_group_id, groups[1].fixture_group_id);
    let plan = discovery.clone().into_plan("setup").unwrap();
    let seeds = plan
        .tests()
        .filter_map(|test| {
            test.parameters
                .iter()
                .find(|p| p.name == "Seed")
                .map(|p| p.value.as_f64().unwrap())
        })
        .collect::<Vec<_>>();
    assert_eq!(seeds, [7., 7., 7., 3., 3., 3.]);
    for derived in groups {
        let seed = |test: &runmat_test::descriptor::TestDescriptor| {
            test.parameters
                .iter()
                .find(|p| p.name == "Seed")
                .unwrap()
                .id
                .clone()
        };
        assert!(derived
            .tests
            .iter()
            .all(|test| seed(test) == seed(&derived.tests[0])));
        assert!(discovery
            .suites
            .iter()
            .flat_map(|suite| &suite.tests)
            .all(|test| !test.display_name.contains("Documentation only")));
        assert_eq!(derived.tests.len(), 3);
        assert_eq!(derived.fixtures.len(), 3);
        assert!(derived.tests.iter().all(|test| test.tags == ["fast"]
            && test.parameters.len() == 1 + usize::from(test.display_name.contains("testLocal"))));
        assert_eq!(
            derived
                .tests
                .iter()
                .filter(|test| test.display_name.contains("testInherited"))
                .count(),
            1
        );
        assert!(derived
            .tests
            .iter()
            .filter(|test| test.display_name.contains("testInherited"))
            .all(|test| test.procedure.source.relative_path == "tests/BaseTest.m"));
    }
    assert!(discovery.pending_materialization.is_empty());
    let selected = discovery
        .clone()
        .select(&runmat_test::descriptor::TestSelector {
            names: vec!["testLocal".into()],
            tags: vec!["fast".into()],
            source_prefixes: vec!["tests/".into()],
            excluded_tags: Vec::new(),
        });
    assert_eq!(selected.suites.len(), 2);
    assert!(selected
        .suites
        .iter()
        .all(|s| s.tests.len() == 2 && s.display_name == "DerivedTest"));

    let encoded = serde_json::to_vec(&discovery).unwrap();
    let reversed_sources = [
        SemanticTestSource {
            owner_identity: sources[1].owner_identity,
            relative_source_identity: sources[1].relative_source_identity,
            source_text: sources[1].source_text,
            assembly: sources[1].assembly,
        },
        SemanticTestSource {
            owner_identity: sources[0].owner_identity,
            relative_source_identity: sources[0].relative_source_identity,
            source_text: sources[0].source_text,
            assembly: sources[0].assembly,
        },
    ];
    let reversed = discover_tests(&SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &reversed_sources,
    });
    assert_eq!(encoded, serde_json::to_vec(&reversed).unwrap());
}

#[test]
fn unresolved_test_superclasses_are_reported_at_the_class_source() {
    let source_text = "classdef BrokenTest < MissingBase\n methods(Test)\n  function testValue(obj)\n  end\n end\nend";
    let assembly = lower_source(source_text);
    let sources = [SemanticTestSource {
        owner_identity: "standalone:broken",
        relative_source_identity: "tests/BrokenTest.m",
        source_text,
        assembly: &assembly,
    }];
    let discovery = discover_tests(&SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &sources,
    });

    assert!(discovery.suites.is_empty());
    assert_eq!(discovery.diagnostics.len(), 1);
    assert_eq!(
        discovery.diagnostics[0].code,
        "RunMat:TestDiscovery:UnresolvedSuperclass"
    );
    assert_eq!(
        discovery.diagnostics[0]
            .source
            .as_ref()
            .unwrap()
            .relative_path,
        "tests/BrokenTest.m"
    );
}

#[test]
fn dynamic_fixture_metadata_is_pending_and_blocks_plan_creation() {
    let source_text = "classdef (SharedTestFixtures={buildFixture}) DynamicTest < matlab.unittest.TestCase\n  methods(Test)\n    function testValue(obj)\n    end\n  end\nend";
    let assembly = lower_source(source_text);
    let sources = [SemanticTestSource {
        owner_identity: "standalone:dynamic",
        relative_source_identity: "tests/DynamicTest.m",
        source_text,
        assembly: &assembly,
    }];
    let discovery = discover_tests(&SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &sources,
    });
    assert_eq!(discovery.pending_materialization.len(), 1);
    assert_eq!(
        discovery.pending_materialization[0].expression,
        "{buildFixture}"
    );
    assert!(discovery.into_plan("browser").is_err());
}

#[test]
fn bounded_materialization_keeps_shared_fixture_declarations_distinct_and_nonexecutable() {
    use runmat_test::discovery::MaterializationKind;
    use std::collections::BTreeSet;

    let base_text =
        "classdef (SharedTestFixtures={buildFixture}) BaseTest < matlab.unittest.TestCase\nend";
    let source_text = "classdef (SharedTestFixtures={buildFixture}) DynamicTest < BaseTest\n  properties(TestParameter)\n    Mode = 1 + 2\n  end\n  methods(Test)\n    function testValue(obj,Mode)\n    end\n  end\nend";
    let base = lower_source(base_text);
    let assembly = lower_source(source_text);
    let sources = [
        SemanticTestSource {
            owner_identity: "standalone:dynamic",
            relative_source_identity: "tests/BaseTest.m",
            source_text: base_text,
            assembly: &base,
        },
        SemanticTestSource {
            owner_identity: "standalone:dynamic",
            relative_source_identity: "tests/DynamicTest.m",
            source_text,
            assembly: &assembly,
        },
    ];
    let input = SemanticDiscoveryInput {
        program_revision: revision(),
        sources: &sources,
    };
    let pending = discover_tests(&input);
    assert_eq!(pending.pending_materialization.len(), 4);
    let shared = pending
        .pending_materialization
        .iter()
        .filter(|request| request.kind == MaterializationKind::FixtureExpression)
        .collect::<Vec<_>>();
    assert_eq!(shared.len(), 3);
    assert!(shared
        .iter()
        .all(|request| request.expression == "{buildFixture}"));
    assert_eq!(
        shared
            .iter()
            .map(|request| &request.id)
            .collect::<BTreeSet<_>>()
            .len(),
        3,
        "base, inherited base, and derived occurrences are distinct requests"
    );
    let responses = pending
        .pending_materialization
        .iter()
        .map(|request| MaterializationResponse {
            request_id: request.id.clone(),
            program_revision: request.program_revision.clone(),
            values: if request.kind == MaterializationKind::FixtureExpression {
                vec![MaterializedValue {
                    name: "WorkingFolderFixture".into(),
                    normalized_identity: "working-folder".into(),
                    value: serde_json::json!({"kind": "working-folder"}),
                }]
            } else {
                vec![
                    MaterializedValue {
                        name: "small".into(),
                        normalized_identity: "1".into(),
                        value: serde_json::json!(1),
                    },
                    MaterializedValue {
                        name: "large".into(),
                        normalized_identity: "2".into(),
                        value: serde_json::json!(2),
                    },
                ]
            },
            diagnostics: Vec::new(),
        })
        .collect::<Vec<_>>();

    let mut empty_response = responses.clone();
    empty_response
        .iter_mut()
        .find(|response| response.request_id == shared[0].id)
        .unwrap()
        .values
        .clear();
    let empty = discover_tests_with_materialization(&input, &empty_response).unwrap();
    assert!(empty
        .pending_materialization
        .iter()
        .any(|request| request.id == shared[0].id));
    assert!(empty.into_plan("browser").is_err());

    let resolved = discover_tests_with_materialization(&input, &responses).unwrap();
    assert!(resolved.pending_materialization.is_empty());
    let suite = resolved
        .suites
        .iter()
        .find(|suite| suite.display_name == "DynamicTest")
        .unwrap();
    assert_eq!(suite.tests.len(), 2);
    assert_eq!(suite.fixtures.len(), 2);
    assert_ne!(suite.fixtures[0].id, suite.fixtures[1].id);
    let owners = suite
        .fixtures
        .iter()
        .map(|fixture| {
            assert!(fixture.setup.is_none() && fixture.teardown.is_none());
            let declaration = fixture.shared_declaration.as_ref().unwrap();
            assert_eq!(declaration.member_ordinal, 0);
            assert_eq!(declaration.normalized_identity, "working-folder");
            assert!(shared.iter().any(|request| {
                declaration.request.as_str() == request.id.as_str()
                    && declaration.source == request.source
            }));
            declaration.source.relative_path.as_str()
        })
        .collect::<BTreeSet<_>>();
    assert_eq!(
        owners,
        BTreeSet::from(["tests/BaseTest.m", "tests/DynamicTest.m"])
    );
    assert!(matches!(
        resolved.into_plan("browser"),
        Err(runmat_test::TestDomainError::InvalidField {
            field: "fixtures.shared_declaration",
            ..
        })
    ));
}
