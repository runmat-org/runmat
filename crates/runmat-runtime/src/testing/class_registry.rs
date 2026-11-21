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
        register_plain_class(
            TEST_SUITE_CLASS.display_name(),
            None,
            &["Name", "ProcedureName", "TestFile", "Tags"],
        );
        register_plain_class(
            TEST_RESULT_CLASS.display_name(),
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
        );
        register_class_with_writable_properties(
            runmat_types::standard::UNIT_TEST_RUNNER.display_name(),
            Some("handle"),
            &["Plugins"],
            &["ArtifactsRootFolder"],
            &["addPlugin", "run"],
        );
        register_plain_class(
            "matlab.unittest.fixtures.Fixture",
            Some("handle"),
            &["Name"],
        );
        register_plain_class(
            "matlab.unittest.fixtures.TemporaryFolderFixture",
            Some("matlab.unittest.fixtures.Fixture"),
            &["Folder"],
        );
        register_plain_class(
            "matlab.unittest.fixtures.PathFixture",
            Some("matlab.unittest.fixtures.Fixture"),
            &["Path"],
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
            "matlab.unittest.plugins.TestRunnerPlugin",
            Some("handle"),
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
            &["Folders", "IncludingSubfolders"],
        );
        register_test_records();
    });
}

fn register_test_records() {
    use runmat_types::standard::{
        UNIT_TEST_DIAGNOSTIC_RECORD, UNIT_TEST_DIAGNOSTIC_RESULT, UNIT_TEST_EXCEPTION_RECORD,
        UNIT_TEST_LOGGED_RECORD, UNIT_TEST_QUALIFICATION_RECORD,
    };
    let root = UNIT_TEST_DIAGNOSTIC_RECORD.display_name();
    register_class_with_methods(
        root,
        None,
        &["Event", "EventScope", "EventLocation", "Report", "Stack"],
        &[
            "selectFailed",
            "selectIncomplete",
            "selectLogged",
            "selectPassed",
        ],
    );
    register_plain_class(
        UNIT_TEST_QUALIFICATION_RECORD.display_name(),
        Some(root),
        &[
            "TestDiagnosticResults",
            "FrameworkDiagnosticResults",
            "AdditionalDiagnosticResults",
        ],
    );
    register_plain_class(
        UNIT_TEST_LOGGED_RECORD.display_name(),
        Some(root),
        &["LoggedDiagnosticResult", "Verbosity", "Timestamp"],
    );
    register_plain_class(
        UNIT_TEST_EXCEPTION_RECORD.display_name(),
        Some(root),
        &["Exception", "AdditionalDiagnosticResults"],
    );
    register_plain_class(
        UNIT_TEST_DIAGNOSTIC_RESULT.display_name(),
        None,
        &["DiagnosticText", "Artifacts"],
    );
    register_plain_class(
        runmat_types::standard::UNIT_TEST_FILE_ARTIFACT.display_name(),
        Some("handle"),
        &["Name", "Location", "FullPath"],
    );
}

fn register_test_case() {
    let methods = qualification_methods()
        .chain(["addTeardown", "applyFixture", "log", "onFailure"])
        .map(|name| {
            (
                name.into(),
                RuntimeMethod {
                    display: None,
                    name: name.into(),
                    is_static: false,
                    is_abstract: false,
                    is_sealed: false,
                    access: MemberAccess::Public,
                    function_name: format!("{TEST_CASE_CLASS}.{name}"),
                    implicit_class_argument: None,
                    role: runmat_types::ClassMethodRole::Ordinary,
                },
            )
        })
        .collect();
    crate::class_registry::register_class(RuntimeClass {
        display: None,
        events: Default::default(),
        name: TEST_CASE_CLASS.into(),
        parent: Some("handle".into()),
        properties: properties(&["Name"]),
        methods,
    });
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

fn register_plain_class(name: &str, parent: Option<&str>, property_names: &[&str]) {
    register_class_with_methods(name, parent, property_names, &[]);
}

fn register_class_with_methods(
    name: &str,
    parent: Option<&str>,
    property_names: &[&str],
    method_names: &[&str],
) {
    register_class_with_writable_properties(name, parent, property_names, &[], method_names);
}

fn register_class_with_writable_properties(
    name: &str,
    parent: Option<&str>,
    property_names: &[&str],
    writable_names: &[&str],
    method_names: &[&str],
) {
    let mut declared_properties = properties(property_names);
    declared_properties.extend(properties(writable_names).into_iter().map(
        |(name, mut property)| {
            property.set_access = MemberAccess::Public;
            (name, property)
        },
    ));
    crate::class_registry::register_class(RuntimeClass {
        display: None,
        events: Default::default(),
        name: name.into(),
        parent: parent.map(runmat_types::ClassIdentity::from),
        properties: declared_properties,
        methods: method_names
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
            .collect(),
    });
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
