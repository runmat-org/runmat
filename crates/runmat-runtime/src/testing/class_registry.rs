use runmat_types::MemberAccess;
use std::collections::HashMap;

use crate::class_registry::{RuntimeClass, RuntimeMethod, RuntimeProperty};
use runmat_value::Value;

use super::objects::{
    FUNCTION_TEST_CASE_CLASS, TEST_CASE_CLASS, TEST_RESULT_CLASS, TEST_SUITE_CLASS,
};

static REGISTERED: crate::class_registry::ClassRegistration =
    crate::class_registry::ClassRegistration::new(TEST_CASE_CLASS);

pub fn ensure_testing_classes() {
    REGISTERED.ensure(|| {
        register_test_case();
        register_standard_test_class(TEST_SUITE_CLASS);
        // TestResult and its diagnostic records are built-in classes, so a
        // TestResult saved to a MAT-file loads in a new session.
        register_builtin_class_with_methods(
            TEST_RESULT_CLASS,
            None,
            &[
                "Name",
                "TestFile",
                "Passed",
                "Failed",
                "Incomplete",
                "Duration",
                "Details",
                "Flaky",
            ],
            &["table"],
        );
        register_standard_test_class(runmat_types::standard::UNIT_TEST_RUNNER);
        register_plain_class(
            "matlab.unittest.fixtures.Fixture",
            Some("handle"),
            &["Name"],
        );
        register_plain_class(
            "matlab.unittest.fixtures.SuppressedWarningsFixture",
            Some("matlab.unittest.fixtures.Fixture"),
            &["Warnings"],
        );
        for name in [
            "matlab.unittest.fixtures.TemporaryFolderFixture",
            "matlab.unittest.fixtures.WorkingFolderFixture",
            "matlab.unittest.fixtures.CurrentFolderFixture",
        ] {
            register_plain_class(name, Some("matlab.unittest.fixtures.Fixture"), &["Folder"]);
        }
        register_plain_class(
            "matlab.unittest.fixtures.PathFixture",
            Some("matlab.unittest.fixtures.Fixture"),
            &["Path", "Folders", "IncludeSubfolders", "Position"],
        );
        register_plain_class(
            "matlab.unittest.diagnostics.Diagnostic",
            None,
            &["Identifier", "Message"],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_STRING_DIAGNOSTIC.display_name(),
            Some(runmat_types::standard::UNIT_TEST_DIAGNOSTIC.display_name()),
            &["DiagnosticText"],
        );
        register_plain_class(
            runmat_types::standard::AUTOMATION_DIAGNOSTIC.display_name(),
            Some("handle"),
            &["DiagnosticText", "Artifacts"],
        );
        register_class_with_methods(
            runmat_types::standard::UNIT_TEST_FIGURE_DIAGNOSTIC.display_name(),
            Some(runmat_types::standard::AUTOMATION_DIAGNOSTIC.display_name()),
            &["Figure", "Formats", "Prefix"],
            &["diagnose"],
        );
        register_plain_class("matlab.unittest.constraints.Constraint", None, &[]);
        register_plain_class(
            runmat_types::standard::UNIT_TEST_IS_EQUAL_TO.display_name(),
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &["Expected"],
        );
        for class_name in [
            runmat_types::standard::UNIT_TEST_IS_TRUE,
            runmat_types::standard::UNIT_TEST_IS_FALSE,
        ] {
            register_plain_class(
                class_name.display_name(),
                Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
                &[],
            );
        }
        register_plain_class(
            runmat_types::standard::UNIT_TEST_IS_FINITE.display_name(),
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &[],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_IS_OF_CLASS.display_name(),
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &["Class"],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_HAS_FIELD.display_name(),
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &["Field"],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_EVENTUALLY.display_name(),
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &["Timeout", "FinalReturnValue"],
        );
        register_selectors();
        register_plain_class(
            "matlab.unittest.plugins.TestRunnerPlugin",
            Some("handle"),
            &[],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_STOP_PLUGIN.display_name(),
            Some(runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.display_name()),
            &[],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_TAP_PLUGIN.display_name(),
            Some(runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.display_name()),
            &[],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_XML_PLUGIN.display_name(),
            Some(runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.display_name()),
            &[],
        );
        register_plain_class(
            runmat_types::standard::UNIT_TEST_RECORDING_PLUGIN.display_name(),
            Some(runmat_types::standard::UNIT_TEST_RUNNER_PLUGIN.display_name()),
            &["IncludePassingDiagnostics", "LoggingLevel", "OutputDetail"],
        );
        register_plain_class(
            "matlab.unittest.plugins.CodeCoveragePlugin",
            Some("matlab.unittest.plugins.TestRunnerPlugin"),
            &["Folders", "Files", "IncludingSubfolders"],
        );
        for class in [
            super::suite_plugin_data::WORKER_DATA,
            super::suite_plugin_data::FINALIZED_DATA,
        ] {
            register_plain_class(
                class.display_name(),
                Some("handle"),
                &[
                    "TestSuite",
                    "TestResult",
                    "Group",
                    "NumGroups",
                    "CommunicationBuffer",
                ],
            );
        }
        register_plain_class(
            super::suite_plugin_data::COMMUNICATION_BUFFER.display_name(),
            Some("handle"),
            &[],
        );
        register_test_records();
    });
}

/// Register the built-in classes of the testing family that own `class`
/// (`matlab.unittest.*` and `matlab.automation.*`), so a value of one of them
/// read from a MAT-file is issued in a session that has not run a test yet.
/// Returns whether the testing family owns the class name.
pub(crate) fn ensure_testing_class_family(class: &runmat_types::ClassIdentity) -> bool {
    let name = class.display_name();
    if !(name.starts_with("matlab.unittest.") || name.starts_with("matlab.automation.")) {
        return false;
    }
    ensure_testing_classes();
    super::runner_text::ensure_verbosity_class();
    super::runner_text::ensure_scope_class();
    true
}

fn register_standard_test_class(identity: runmat_types::StaticClassIdentity) {
    let definition = runmat_builtins::standard_class_declaration(&identity.owned())
        .expect("test class has a canonical declaration");
    let parent = definition.parent.map(|name| {
        runmat_types::ClassIdentity::from_qualified_name(&name)
            .expect("test class has a canonical parent")
    });
    let properties = definition
        .properties
        .into_iter()
        .map(|property| {
            let attributes = property.attributes;
            (
                property.name.clone(),
                RuntimeProperty {
                    display: None,
                    name: property.name,
                    is_static: attributes.is_static,
                    is_constant: attributes.is_constant,
                    is_dependent: attributes.is_dependent,
                    get_access: attributes.get_access.clone(),
                    set_access: attributes.set_access.clone(),
                    default_value: Some(Value::string(String::new())),
                },
            )
        })
        .collect();
    crate::class_registry::register_class_with_sealed(
        RuntimeClass {
            display: None,
            events: Default::default(),
            name: identity.into(),
            parent,
            properties,
            methods: crate::class_registry::standard_runtime_methods(identity),
        },
        definition.is_sealed,
    );
}

fn register_selectors() {
    use super::selectors::*;
    register_class_with_methods(SELECTOR, None, &[], &["and", "or", "not"]);
    for class in [HAS_NAME, HAS_PROCEDURE_NAME, HAS_BASE_FOLDER, HAS_TAG] {
        register_plain_class(class, Some(SELECTOR), &["Constraint"]);
    }
    for class in [AND_SELECTOR, OR_SELECTOR] {
        register_plain_class(class, Some(SELECTOR), &["FirstSelector", "SecondSelector"]);
    }
    register_plain_class(NOT_SELECTOR, Some(SELECTOR), &["Selector"]);
    for (class, text) in [
        (CONTAINS_SUBSTRING, "Substring"),
        (STARTS_WITH_SUBSTRING, "Prefix"),
        (ENDS_WITH_SUBSTRING, "Suffix"),
    ] {
        register_plain_class(
            class,
            Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name()),
            &[text, "IgnoreCase", "IgnoreWhitespace"],
        );
    }
    let constraint = Some(runmat_types::standard::UNIT_TEST_CONSTRAINT.display_name());
    register_plain_class(MATCHES, constraint, &["Expression", "IgnoreCase"]);
    register_plain_class(IS_SUBSET_OF, constraint, &["Superset"]);
}

fn register_test_records() {
    use runmat_types::standard::{
        UNIT_TEST_DIAGNOSTIC_RECORD, UNIT_TEST_DIAGNOSTIC_RESULT, UNIT_TEST_EXCEPTION_RECORD,
        UNIT_TEST_LOGGED_RECORD, UNIT_TEST_QUALIFICATION_RECORD,
    };
    let root = UNIT_TEST_DIAGNOSTIC_RECORD.display_name();
    register_builtin_class_with_methods(
        UNIT_TEST_DIAGNOSTIC_RECORD,
        None,
        &["Event", "EventScope", "EventLocation", "Report", "Stack"],
        &[
            "selectFailed",
            "selectIncomplete",
            "selectLogged",
            "selectPassed",
        ],
    );
    register_builtin_plain_class(
        UNIT_TEST_QUALIFICATION_RECORD,
        Some(root),
        &[
            "TestDiagnosticResults",
            "FrameworkDiagnosticResults",
            "AdditionalDiagnosticResults",
        ],
    );
    register_builtin_plain_class(
        UNIT_TEST_LOGGED_RECORD,
        Some(root),
        &["LoggedDiagnosticResult", "Verbosity", "Timestamp"],
    );
    register_builtin_plain_class(
        UNIT_TEST_EXCEPTION_RECORD,
        Some(root),
        &["Exception", "AdditionalDiagnosticResults"],
    );
    register_builtin_plain_class(
        UNIT_TEST_DIAGNOSTIC_RESULT,
        None,
        &["DiagnosticText", "Artifacts"],
    );
    register_plain_class(
        runmat_types::standard::UNIT_TEST_FILE_ARTIFACT.display_name(),
        Some("handle"),
        &["Name", "Location", "FullPath"],
    );
}

pub(crate) fn selected_test_case_class(base: runmat_types::StaticClassIdentity) -> RuntimeClass {
    if base != TEST_CASE_CLASS {
        return RuntimeClass {
            display: None,
            events: Default::default(),
            name: base.into(),
            parent: Some(TEST_CASE_CLASS.into()),
            properties: HashMap::new(),
            methods: HashMap::new(),
        };
    }
    let methods = qualification_methods()
        .chain([
            "addTeardown",
            "applyFixture",
            "getSharedTestFixtures",
            "log",
            "onFailure",
        ])
        .map(|name| {
            (
                name.into(),
                RuntimeMethod {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: name == "getSharedTestFixtures",
                    access: MemberAccess::Public,
                    function_name: format!("{TEST_CASE_CLASS}.{name}"),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect();
    RuntimeClass {
        display: None,
        events: Default::default(),
        name: TEST_CASE_CLASS.into(),
        parent: Some("handle".into()),
        properties: properties(&["Name"]),
        methods,
    }
}

fn register_test_case() {
    for base in runmat_types::standard::TEST_CASE_BASES {
        crate::class_registry::register_builtin_class(base, selected_test_case_class(base));
    }
    crate::class_registry::register_class(RuntimeClass {
        display: None,
        events: Default::default(),
        name: FUNCTION_TEST_CASE_CLASS.into(),
        parent: Some(TEST_CASE_CLASS.into()),
        properties: HashMap::new(),
        methods: HashMap::new(),
    });
}

fn qualification_methods() -> impl Iterator<Item = &'static str> {
    [
        "verifyEqual",
        "verifyNotEqual",
        "verifyTrue",
        "verifyFalse",
        "assumeFail",
        "verifyFail",
        "verifySize",
        "verifyClass",
        "verifyError",
        "verifyWarning",
        "verifyNumElements",
        "verifyLength",
        "verifyInstanceOf",
        "verifySubstring",
        "verifyMatches",
        "verifyGreaterThanOrEqual",
        "verifyLessThanOrEqual",
        "verifyWarningFree",
        "verifyReturnsTrue",
        "verifyGreaterThan",
        "verifyLessThan",
        "verifyEmpty",
        "verifyNotEmpty",
        "assertEqual",
        "assertTrue",
        "assumeEqual",
        "assumeTrue",
        "fatalAssertTrue",
        "verifyThat",
        "assertThat",
    ]
    .into_iter()
}

fn register_builtin_plain_class(
    identity: runmat_types::StaticClassIdentity,
    parent: Option<&str>,
    property_names: &[&str],
) {
    register_builtin_class_with_methods(identity, parent, property_names, &[]);
}

fn register_builtin_class_with_methods(
    identity: runmat_types::StaticClassIdentity,
    parent: Option<&str>,
    property_names: &[&str],
    method_names: &[&str],
) {
    let name = identity.display_name();
    crate::class_registry::register_builtin_class(
        identity,
        RuntimeClass {
            display: None,
            events: Default::default(),
            name: identity.into(),
            parent: parent.map(runmat_types::ClassIdentity::from),
            properties: properties(property_names),
            methods: methods(name, method_names),
        },
    );
}

fn methods(name: &str, method_names: &[&str]) -> HashMap<runmat_types::MethodName, RuntimeMethod> {
    method_names
        .iter()
        .map(|method_name| {
            (
                (*method_name).into(),
                RuntimeMethod {
                    display: None,
                    name: (*method_name).into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: format!("{name}.{method_name}"),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect()
}

/// Every class the testing family registers is a built-in class, so a value
/// of it (a TestResult, a diagnostic record, a selector) saved to a MAT-file
/// is issued again in any later session.
fn register_plain_class(name: &'static str, parent: Option<&str>, property_names: &[&str]) {
    register_class_with_methods(name, parent, property_names, &[]);
}

fn register_class_with_methods(
    name: &'static str,
    parent: Option<&str>,
    property_names: &[&str],
    method_names: &[&str],
) {
    register_builtin_class_with_methods(
        runmat_types::StaticClassIdentity::new(name),
        parent,
        property_names,
        method_names,
    );
}

fn properties(names: &[&str]) -> HashMap<runmat_types::MemberName, RuntimeProperty> {
    names
        .iter()
        .map(|name| {
            (
                (*name).into(),
                RuntimeProperty {
                    display: None,
                    name: (*name).into(),
                    is_static: false,
                    is_constant: false,
                    is_dependent: false,
                    get_access: MemberAccess::Public,
                    set_access: MemberAccess::Private,
                    default_value: Some(Value::string(String::new())),
                },
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_testing_inheritance_and_qualification_methods() {
        ensure_testing_classes();
        let runner = runmat_types::standard::UNIT_TEST_RUNNER.owned();
        assert!(crate::class_registry::is_class_sealed(&runner));
        let definition = crate::class_registry::get_class(&runner).unwrap();
        assert!(definition.methods[&runmat_types::MethodName::from("withNoPlugins")].is_static);
        assert!(!definition.methods[&runmat_types::MethodName::from("run")].is_static);
        assert_eq!(
            definition.properties[&runmat_types::MemberName::from("ArtifactsRootFolder")]
                .set_access,
            MemberAccess::Public
        );
        assert!(crate::class_registry::is_class_or_subclass(
            &FUNCTION_TEST_CASE_CLASS.owned(),
            &TEST_CASE_CLASS.owned()
        ));
        assert!(crate::class_registry::is_class_or_subclass(
            &TEST_CASE_CLASS.owned(),
            &runmat_types::standard::HANDLE.owned()
        ));
        assert!(crate::class_registry::lookup_method(
            &TEST_CASE_CLASS.owned(),
            &runmat_types::MethodName::from("verifyEqual"),
        )
        .is_some());
    }
}
