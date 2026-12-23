//! `matlab.unittest.selectors` (HasName, HasProcedureName, HasBaseFolder,
//! HasTag and their `&`, `|`, `~` combinations), the substring constraints a
//! selector can take, and the TestSuite methods that apply a selector
//! (`selectIf`, `TestSuite.fromFolder`, `fromFile`, `fromClass`).

use crate::catalog::inference::finish_positional;
use crate::*;
use runmat_types::{
    CallInference, CallRequest, EffectKind, ExecutionStackRequirement, ObjectFact, ShapeFact,
    StaticClassIdentity, StorageFact, ValueFact, ValueKindFact,
};

const ANY_INPUTS: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "arguments",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Variadic,
    default: None,
    description: "Positional inputs and name-value arguments as documented.",
}];
const OBJECT_OUTPUT: &[BuiltinParamDescriptor] = &[BuiltinParamDescriptor {
    name: "result",
    ty: BuiltinParamType::Any,
    arity: BuiltinParamArity::Required,
    default: None,
    description: "A selector, constraint or TestSuite value.",
}];
const ERRORS: &[BuiltinErrorDescriptor] = &[BuiltinErrorDescriptor {
    code: "RM.TESTING.SELECTOR_INPUT",
    identifier: Some("RunMat:Testing:InvalidSelector"),
    when: "An argument is not text, a supported constraint, a selector or a TestSuite.",
    message: "invalid selector input",
}];

const PLACEMENT: BuiltinPlacementContract = BuiltinPlacementContract {
    preparation: BuiltinOperandPreparation::RuntimeOwned,
    portability: BuiltinPortability::NativeAndWasm,
    accelerator: BuiltinAcceleratorPolicy::Forbidden,
    residency: BuiltinResidencyPolicy::Host,
    fusion: BuiltinFusionPolicy::Boundary,
    distributed: BuiltinDistributedPolicy::Unsupported,
};
const LINK: BuiltinLinkContract = BuiltinLinkContract {
    reachability: BuiltinReachability::Always,
    policy: BuiltinLinkPolicy::PortableRuntime,
    execution_stack: ExecutionStackRequirement::Any,
    artifact_dependencies: &[],
};

const EVIDENCE: BuiltinDocumentationEvidence = BuiltinDocumentationEvidence {
    implementation: &[BuiltinDocumentationLink {
        label: "Test selectors",
        target: BuiltinDocumentationLinkTarget::Source("https://github.com/runmat-org/runmat/blob/main/crates/runmat-runtime/src/testing/selectors.rs"),
    }],
    verification: &[BuiltinEvidenceReference {
        kind: BuiltinEvidenceKind::IntegrationTest,
        label: "Documented selector examples",
        location: "crates/runmat-cli/tests/test_selectors.rs",
    }],
    notes: &[],
};

const FAILURE_INPUTS: &[BuiltinParamDescriptor] = &[
    BuiltinParamDescriptor {
        name: "testCase",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Required,
        default: None,
        description: "Test case receiving the qualification.",
    },
    BuiltinParamDescriptor {
        name: "diagnostic",
        ty: BuiltinParamType::Any,
        arity: BuiltinParamArity::Optional,
        default: None,
        description: "Diagnostic for this failure.",
    },
];
macro_rules! selector_entry {
(@args $default:expr) => { $default };
(@args $default:expr, $override:expr) => { $override };
    ($entry:ident, $descriptor:ident, $name:literal, $label:literal, $summary:literal, $description:literal, $link:literal, $class:expr, $purity:expr $(, $inputs:expr, $outputs:expr)?) => {
        pub const $descriptor: BuiltinDescriptor = BuiltinDescriptor {
            signatures: &[BuiltinSignatureDescriptor {
                label: $label,
                inputs: selector_entry!(@args ANY_INPUTS $(, $inputs)?),
                outputs: selector_entry!(@args OBJECT_OUTPUT $(, $outputs)?),
            }],
            output_mode: BuiltinOutputMode::Fixed,
            completion_policy: BuiltinCompletionPolicy::Public,
            errors: ERRORS,
        };
        pub const $entry: BuiltinCatalogEntry = BuiltinCatalogEntry {
            audience: BuiltinCatalogAudience::Public,
            provenance: BuiltinCatalogProvenance::new(file!(), module_path!()),
            identity: BuiltinCatalogIdentity { name: $name },
            category: "testing",
            documentation: BuiltinDocumentation {
                authority: BuiltinDocumentationAuthority::Catalog,
                title: Some($name),
                slug: Some($name),
                summary: $summary,
                description: $description,
                keywords: &["test", "selector", "TestSuite", "selectIf"],
                related: &["testsuite", "runtests", "matlab.buildtool.tasks.TestTask"],
                sections: &[],
                examples: &[],
                example_exemption: Some("The documented MATLAB examples need test files on disk; the CLI test test_selectors runs each one."),
                faqs: &[],
                links: &[BuiltinDocumentationLink {
                    label: "MATLAB documentation",
                    target: BuiltinDocumentationLinkTarget::External($link),
                }],
                media: &[],
                evidence: EVIDENCE,
                introduced: None,
                status: Some(BuiltinDocumentationStatus::Partial),
            },
            descriptor: &$descriptor,
            contract: BuiltinContractDeclaration {
                maturity: BuiltinContractMaturity::Incomplete,
                inference_rule: BuiltinInferenceRule::Identity(IdentityInferenceRule::new(
                    |request: &CallRequest, entry: &BuiltinCatalogEntry| {
                        infer_object(request, entry, $class)
                    },
                )),
                compatibility: BuiltinCompatibility::Matlab,
                async_behavior: BuiltinAsyncBehavior::MaySuspend,
                purity: $purity,
                semantic_kind: BuiltinSemanticKind::General,
                workspace_effect: None,
                environment_effect: None,
                effects: &[EffectKind::MaySuspend, EffectKind::MayThrow],
                capabilities: &[],
            },
            placement: PLACEMENT,
            link: LINK,
            bindings: &REQUIRED_DEFAULT_BINDING,
            extensions: &[],
            integer_capabilities: &[],
            integer_audit: None,
            suppress_auto_output: false,
        };
    };
}

fn infer_object(
    request: &CallRequest,
    entry: &BuiltinCatalogEntry,
    class: Option<StaticClassIdentity>,
) -> CallInference {
    let output = match class {
        Some(class) => ValueFact::proven(
            ValueKindFact::Object(ObjectFact {
                class: None,
                runtime_class: Some(class.owned()),
                properties: Default::default(),
                properties_complete: false,
                handle_semantics: None,
            }),
            ShapeFact::Scalar,
            StorageFact::Opaque,
        ),
        None => ValueFact::unknown(runmat_types::DynamicReason::RuntimeValue),
    };
    finish_positional(entry, request, output)
}

const PURE: BuiltinPurity = BuiltinPurity::Pure;
const IMPURE: BuiltinPurity = BuiltinPurity::Impure;
const fn class(name: &'static str) -> Option<StaticClassIdentity> {
    Some(StaticClassIdentity::new(name))
}

selector_entry!(HAS_NAME_CATALOG_ENTRY, HAS_NAME_DESCRIPTOR, "matlab.unittest.selectors.HasName",
    "selector = matlab.unittest.selectors.HasName(name)",
    "Select tests by name.",
    "`HasName(name)` selects the TestSuite elements whose `Name` satisfies the constraint. Text becomes an `IsEqualTo` constraint; `ContainsSubstring`, `StartsWithSubstring` and `EndsWithSubstring` match parts of the name, `Matches` a regular expression, and `IsSubsetOf` a set of names.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.hasname-class.html",
    class("matlab.unittest.selectors.HasName"), PURE);
selector_entry!(HAS_PROCEDURE_NAME_CATALOG_ENTRY, HAS_PROCEDURE_NAME_DESCRIPTOR, "matlab.unittest.selectors.HasProcedureName",
    "selector = matlab.unittest.selectors.HasProcedureName(name)",
    "Select tests by procedure name.",
    "`HasProcedureName(name)` selects the TestSuite elements whose `ProcedureName` (the test method or local function name without parameters) satisfies the constraint. Text becomes an `IsEqualTo` constraint.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.hasprocedurename-class.html",
    class("matlab.unittest.selectors.HasProcedureName"), PURE);
selector_entry!(HAS_BASE_FOLDER_CATALOG_ENTRY, HAS_BASE_FOLDER_DESCRIPTOR, "matlab.unittest.selectors.HasBaseFolder",
    "selector = matlab.unittest.selectors.HasBaseFolder(folder)",
    "Select tests by the folder that holds their test file.",
    "`HasBaseFolder(folder)` selects the TestSuite elements whose `BaseFolder` satisfies the constraint. Text becomes an `IsEqualTo` constraint and must be a full path.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.hasbasefolder-class.html",
    class("matlab.unittest.selectors.HasBaseFolder"), PURE);
selector_entry!(HAS_TAG_CATALOG_ENTRY, HAS_TAG_DESCRIPTOR, "matlab.unittest.selectors.HasTag",
    "selector = matlab.unittest.selectors.HasTag(tag)",
    "Select tests by tag.",
    "`HasTag` selects every tagged test; `HasTag(tag)` selects the tests with a tag that satisfies the constraint. Text becomes an `IsEqualTo` constraint.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.hastag-class.html",
    class("matlab.unittest.selectors.HasTag"), PURE);
selector_entry!(
    SELECTOR_AND_CATALOG_ENTRY,
    SELECTOR_AND_DESCRIPTOR,
    "matlab.unittest.selectors.Selector.and",
    "selector = selector1 & selector2",
    "Select tests that satisfy both selectors.",
    "`selector1 & selector2` returns an `AndSelector` with `FirstSelector` and `SecondSelector`.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.andselector-class.html",
    class("matlab.unittest.selectors.AndSelector"),
    PURE
);
selector_entry!(
    SELECTOR_OR_CATALOG_ENTRY,
    SELECTOR_OR_DESCRIPTOR,
    "matlab.unittest.selectors.Selector.or",
    "selector = selector1 | selector2",
    "Select tests that satisfy either selector.",
    "`selector1 | selector2` returns an `OrSelector` with `FirstSelector` and `SecondSelector`.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.orselector-class.html",
    class("matlab.unittest.selectors.OrSelector"),
    PURE
);
selector_entry!(
    SELECTOR_NOT_CATALOG_ENTRY,
    SELECTOR_NOT_DESCRIPTOR,
    "matlab.unittest.selectors.Selector.not",
    "selector = ~selector",
    "Select tests that do not satisfy a selector.",
    "`~selector` returns a `NotSelector` whose `Selector` property holds the negated selector.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.selectors.notselector-class.html",
    class("matlab.unittest.selectors.NotSelector"),
    PURE
);
selector_entry!(SELECT_IF_CATALOG_ENTRY, SELECT_IF_DESCRIPTOR, "matlab.unittest.TestSuite.selectIf",
    "suite = selectIf(suite, selector)",
    "Keep the TestSuite elements that satisfy a selector.",
    "`selectIf(suite, selector)` and `suite.selectIf(selector)` return the elements of `suite` that satisfy the selector, in order. `selectIf(suite, Name=..., ProcedureName=..., BaseFolder=..., Tag=...)` matches with `*` and `?` wildcards.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.testsuite.selectif.html",
    class("matlab.unittest.TestSuite"), PURE);
selector_entry!(FROM_FOLDER_CATALOG_ENTRY, FROM_FOLDER_DESCRIPTOR, "matlab.unittest.TestSuite.fromFolder",
    "suite = matlab.unittest.TestSuite.fromFolder(folder, selector, IncludingSubfolders=tf)",
    "Create a suite from the tests in a folder.",
    "`TestSuite.fromFolder(folder)` creates a suite from the test files in `folder`; `IncludingSubfolders=true` also searches its subfolders. An optional selector keeps only the tests that satisfy it.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.testsuite.fromfolder.html",
    class("matlab.unittest.TestSuite"), IMPURE);
selector_entry!(FROM_FILE_CATALOG_ENTRY, FROM_FILE_DESCRIPTOR, "matlab.unittest.TestSuite.fromFile",
    "suite = matlab.unittest.TestSuite.fromFile(file, selector)",
    "Create a suite from the tests in one file.",
    "`TestSuite.fromFile(file)` creates a suite from one test file. An optional selector keeps only the tests that satisfy it.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.testsuite.fromfile.html",
    class("matlab.unittest.TestSuite"), IMPURE);
selector_entry!(FROM_CLASS_CATALOG_ENTRY, FROM_CLASS_DESCRIPTOR, "matlab.unittest.TestSuite.fromClass",
    "suite = matlab.unittest.TestSuite.fromClass(?TestClass, selector)",
    "Create a suite from the tests of a test class.",
    "`TestSuite.fromClass(?TestClass)` creates a suite from the Test methods of a class-based test on the path. An optional selector keeps only the tests that satisfy it.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.testsuite.fromclass.html",
    class("matlab.unittest.TestSuite"), IMPURE);
selector_entry!(CONTAINS_SUBSTRING_CATALOG_ENTRY, CONTAINS_SUBSTRING_DESCRIPTOR, "matlab.unittest.constraints.ContainsSubstring",
    "constraint = matlab.unittest.constraints.ContainsSubstring(substring, IgnoringCase=tf, IgnoringWhitespace=tf)",
    "Construct a constraint satisfied by text that contains a substring.",
    "`ContainsSubstring(substring)` is satisfied by text that contains `substring`. Selectors use it to match part of a name, tag or folder.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.containssubstring-class.html",
    class("matlab.unittest.constraints.ContainsSubstring"), PURE);
selector_entry!(STARTS_WITH_SUBSTRING_CATALOG_ENTRY, STARTS_WITH_SUBSTRING_DESCRIPTOR, "matlab.unittest.constraints.StartsWithSubstring",
    "constraint = matlab.unittest.constraints.StartsWithSubstring(prefix, IgnoringCase=tf, IgnoringWhitespace=tf)",
    "Construct a constraint satisfied by text that starts with a prefix.",
    "`StartsWithSubstring(prefix)` is satisfied by text that starts with `prefix`.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.startswithsubstring-class.html",
    class("matlab.unittest.constraints.StartsWithSubstring"), PURE);
selector_entry!(ENDS_WITH_SUBSTRING_CATALOG_ENTRY, ENDS_WITH_SUBSTRING_DESCRIPTOR, "matlab.unittest.constraints.EndsWithSubstring",
    "constraint = matlab.unittest.constraints.EndsWithSubstring(suffix, IgnoringCase=tf, IgnoringWhitespace=tf)",
    "Construct a constraint satisfied by text that ends with a suffix.",
    "`EndsWithSubstring(suffix)` is satisfied by text that ends with `suffix`.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.endswithsubstring-class.html",
    class("matlab.unittest.constraints.EndsWithSubstring"), PURE);
selector_entry!(MATCHES_CONSTRAINT_CATALOG_ENTRY, MATCHES_CONSTRAINT_DESCRIPTOR, "matlab.unittest.constraints.Matches",
    "constraint = matlab.unittest.constraints.Matches(expression, IgnoringCase=tf)",
    "Construct a constraint satisfied by text that matches a regular expression.",
    "`Matches(expression)` is satisfied by text in which the regular expression `expression` finds a match; use `^` and `$` to anchor it. `IgnoringCase=true` ignores case. Selectors use it to match names, tags or folders by pattern.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.matches-class.html",
    class("matlab.unittest.constraints.Matches"), PURE);
selector_entry!(IS_SUBSET_OF_CATALOG_ENTRY, IS_SUBSET_OF_DESCRIPTOR, "matlab.unittest.constraints.IsSubsetOf",
    "constraint = matlab.unittest.constraints.IsSubsetOf(superset)",
    "Construct a constraint satisfied by a value whose elements are all in a superset.",
    "`IsSubsetOf(superset)` is satisfied by a value whose elements all occur in `superset`. A selector applies it to one name, folder or tag, so `HasTag(IsSubsetOf([\"Unit\" \"System\"]))` selects tests with a tag that is `Unit` or `System`.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.constraints.issubsetof-class.html",
    class("matlab.unittest.constraints.IsSubsetOf"), PURE);
selector_entry!(TEST_RESULT_TABLE_CATALOG_ENTRY, TEST_RESULT_TABLE_DESCRIPTOR, "matlab.unittest.TestResult.table",
    "rt = table(results)",
    "Convert test results to a table.",
    "`table(results)` returns one row per TestResult with the variables Name, Passed, Failed, Incomplete, Duration and Details.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.testresult.table.html",
    class("table"), PURE);
selector_entry!(VERIFY_FAIL_CATALOG_ENTRY, VERIFY_FAIL_DESCRIPTOR, "matlab.unittest.TestCase.verifyFail",
    "verifyFail(testCase, diagnostic)",
    "Produce an unconditional verification failure.",
    "`verifyFail(testCase)` and `verifyFail(testCase, diagnostic)` record a verification failure with the diagnostic text; the test continues to run.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.qualifications.verifiable.verifyfail.html",
    None, IMPURE, FAILURE_INPUTS, &[]);
selector_entry!(ASSUME_FAIL_CATALOG_ENTRY, ASSUME_FAIL_DESCRIPTOR, "matlab.unittest.TestCase.assumeFail",
    "assumeFail(testCase, diagnostic)",
    "Filter the current test.",
    "Use `assumeFail(testCase)` to stop the current test when a prerequisite is missing. An optional diagnostic explains why the test was filtered.",
    "https://www.mathworks.com/help/matlab/ref/matlab.unittest.qualifications.assumable.assumefail.html",
    None, IMPURE, FAILURE_INPUTS, &[]);
