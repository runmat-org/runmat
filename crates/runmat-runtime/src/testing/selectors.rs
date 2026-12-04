//! `matlab.unittest.selectors`: the selection condition a selector object
//! describes, decoded from its value, and its evaluation against one test.
//!
//! A selector is a value object. `HasName`, `HasProcedureName`,
//! `HasBaseFolder` and `HasTag` hold a `Constraint`; `AndSelector` and
//! `OrSelector` hold `FirstSelector` and `SecondSelector`; `NotSelector`
//! holds `Selector`. Text given to a selector becomes an `IsEqualTo`
//! constraint. `selectIf` name-value arguments match with `*`/`?` wildcards.

use runmat_value::Value;
use serde::{Deserialize, Serialize};

use crate::BuiltinResult;

pub const SELECTOR: &str = "matlab.unittest.selectors.Selector";
pub const HAS_NAME: &str = "matlab.unittest.selectors.HasName";
pub const HAS_PROCEDURE_NAME: &str = "matlab.unittest.selectors.HasProcedureName";
pub const HAS_BASE_FOLDER: &str = "matlab.unittest.selectors.HasBaseFolder";
pub const HAS_TAG: &str = "matlab.unittest.selectors.HasTag";
pub const AND_SELECTOR: &str = "matlab.unittest.selectors.AndSelector";
pub const OR_SELECTOR: &str = "matlab.unittest.selectors.OrSelector";
pub const NOT_SELECTOR: &str = "matlab.unittest.selectors.NotSelector";
pub const CONTAINS_SUBSTRING: &str = "matlab.unittest.constraints.ContainsSubstring";
pub const STARTS_WITH_SUBSTRING: &str = "matlab.unittest.constraints.StartsWithSubstring";
pub const ENDS_WITH_SUBSTRING: &str = "matlab.unittest.constraints.EndsWithSubstring";
pub const MATCHES: &str = "matlab.unittest.constraints.Matches";
pub const IS_SUBSET_OF: &str = "matlab.unittest.constraints.IsSubsetOf";

/// A condition on one text value (a name, folder or tag).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TextCondition {
    Equal(String),
    /// `*`/`?` wildcards, as `runtests` and `selectIf` name-value arguments.
    Wildcard(String),
    Contains(SubstringCondition),
    StartsWith(SubstringCondition),
    EndsWith(SubstringCondition),
    /// `Matches(expression)`: the regular expression matches somewhere in
    /// the text (anchors such as `^` restrict where).
    Matches {
        expression: String,
        ignore_case: bool,
    },
    /// `IsSubsetOf(superset)`: the text is one of the superset elements.
    SubsetOf(Vec<String>),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubstringCondition {
    pub text: String,
    pub ignore_case: bool,
    pub ignore_whitespace: bool,
}

impl SubstringCondition {
    fn normalize(&self, text: &str) -> (String, String) {
        let fold = |value: &str| {
            let value: String = if self.ignore_whitespace {
                value.chars().filter(|ch| !ch.is_whitespace()).collect()
            } else {
                value.to_owned()
            };
            if self.ignore_case {
                value.to_lowercase()
            } else {
                value
            }
        };
        (fold(text), fold(&self.text))
    }
}

impl TextCondition {
    pub fn matches(&self, actual: &str) -> bool {
        match self {
            Self::Equal(expected) => actual == expected,
            Self::Wildcard(pattern) => {
                crate::builtins::diagnostics::runtests::name_matches(pattern, actual)
            }
            Self::Contains(condition) => {
                let (actual, text) = condition.normalize(actual);
                actual.contains(&text)
            }
            Self::StartsWith(condition) => {
                let (actual, text) = condition.normalize(actual);
                actual.starts_with(&text)
            }
            Self::EndsWith(condition) => {
                let (actual, text) = condition.normalize(actual);
                actual.ends_with(&text)
            }
            Self::Matches {
                expression,
                ignore_case,
            } => matches_expression(expression, *ignore_case)
                .is_ok_and(|regex| regex.is_match(actual)),
            Self::SubsetOf(superset) => superset.iter().any(|element| element == actual),
        }
    }
}

/// The regular expression of a `Matches` constraint.
fn matches_expression(expression: &str, ignore_case: bool) -> BuiltinResult<regex::Regex> {
    regex::RegexBuilder::new(expression)
        .case_insensitive(ignore_case)
        .build()
        .map_err(|error| {
            invalid(format!(
                "Matches expression '{expression}' is not a valid regular expression: {error}"
            ))
        })
}

/// The selection condition of a selector object.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TestSelector {
    Name(TextCondition),
    ProcedureName(TextCondition),
    BaseFolder(TextCondition),
    /// `HasTag` with no constraint selects every tagged test.
    Tag(Option<TextCondition>),
    And(Box<TestSelector>, Box<TestSelector>),
    Or(Box<TestSelector>, Box<TestSelector>),
    Not(Box<TestSelector>),
}

/// What a selector reads from one test.
pub struct SelectorSubject<'a> {
    pub name: &'a str,
    pub procedure_name: &'a str,
    pub base_folder: &'a str,
    pub tags: &'a [String],
}

impl TestSelector {
    pub fn matches(&self, test: &SelectorSubject<'_>) -> bool {
        match self {
            Self::Name(condition) => condition.matches(test.name),
            Self::ProcedureName(condition) => condition.matches(test.procedure_name),
            Self::BaseFolder(condition) => condition.matches(test.base_folder),
            Self::Tag(None) => !test.tags.is_empty(),
            Self::Tag(Some(condition)) => test.tags.iter().any(|tag| condition.matches(tag)),
            Self::And(first, second) => first.matches(test) && second.matches(test),
            Self::Or(first, second) => first.matches(test) || second.matches(test),
            Self::Not(selector) => !selector.matches(test),
        }
    }

    /// Decode a selector object.
    pub fn from_value(value: &Value) -> BuiltinResult<Self> {
        let Value::Object(object) = value else {
            return Err(invalid("expected a matlab.unittest.selectors.Selector"));
        };
        let class = object.class_name().display_name().to_owned();
        let property = |name: &str| {
            object
                .property(name)
                .ok_or_else(|| invalid(format!("{class} has no {name}")))
        };
        let selector = |name: &str| -> BuiltinResult<Box<Self>> {
            Ok(Box::new(Self::from_value(property(name)?)?))
        };
        Ok(match class.as_str() {
            HAS_NAME => Self::Name(TextCondition::from_constraint(property("Constraint")?)?),
            HAS_PROCEDURE_NAME => {
                Self::ProcedureName(TextCondition::from_constraint(property("Constraint")?)?)
            }
            HAS_BASE_FOLDER => {
                Self::BaseFolder(TextCondition::from_constraint(property("Constraint")?)?)
            }
            HAS_TAG => match object.property("Constraint") {
                None | Some(Value::Tensor(_)) => Self::Tag(None),
                Some(constraint) => Self::Tag(Some(TextCondition::from_constraint(constraint)?)),
            },
            AND_SELECTOR => Self::And(selector("FirstSelector")?, selector("SecondSelector")?),
            OR_SELECTOR => Self::Or(selector("FirstSelector")?, selector("SecondSelector")?),
            NOT_SELECTOR => Self::Not(selector("Selector")?),
            _ => return Err(invalid(format!("{class} is not a supported test selector"))),
        })
    }

    /// The selector for `selectIf`/`runtests`-style name-value arguments
    /// (wildcard matching); several values of one name are alternatives.
    pub fn from_wildcards(attribute: &str, patterns: &[String]) -> BuiltinResult<Option<Self>> {
        let one = |pattern: &String| {
            let condition = TextCondition::Wildcard(pattern.clone());
            Ok(match attribute.to_ascii_lowercase().as_str() {
                "name" => Self::Name(condition),
                "procedurename" => Self::ProcedureName(condition),
                "basefolder" => Self::BaseFolder(condition),
                "tag" => Self::Tag(Some(condition)),
                _ => return Err(invalid(format!("unknown selectIf attribute '{attribute}'"))),
            })
        };
        let mut selectors = patterns
            .iter()
            .map(one)
            .collect::<BuiltinResult<Vec<_>>>()?;
        let Some(mut selector) = selectors.pop() else {
            return Ok(None);
        };
        while let Some(previous) = selectors.pop() {
            selector = Self::Or(Box::new(previous), Box::new(selector));
        }
        Ok(Some(selector))
    }
}

impl TextCondition {
    /// Text or a supported constraint object.
    pub fn from_constraint(value: &Value) -> BuiltinResult<Self> {
        if let Some(text) = crate::builtins::common::validation::value_text_scalar_string(value) {
            return Ok(Self::Equal(text));
        }
        let Value::Object(object) = value else {
            return Err(invalid(
                "a selector takes text or a matlab.unittest.constraints.Constraint",
            ));
        };
        let class = object.class_name().display_name().to_owned();
        let text = |name: &str| {
            object
                .property(name)
                .and_then(crate::builtins::common::validation::value_text_scalar_string)
                .ok_or_else(|| invalid(format!("{class} has no text {name}")))
        };
        let flag = |name: &str| matches!(object.property(name), Some(Value::Bool(true)));
        let substring = |name: &str| -> BuiltinResult<SubstringCondition> {
            Ok(SubstringCondition {
                text: text(name)?,
                ignore_case: flag("IgnoreCase"),
                ignore_whitespace: flag("IgnoreWhitespace"),
            })
        };
        Ok(match class.as_str() {
            "matlab.unittest.constraints.IsEqualTo" => Self::Equal(text("Expected")?),
            CONTAINS_SUBSTRING => Self::Contains(substring("Substring")?),
            STARTS_WITH_SUBSTRING => Self::StartsWith(substring("Prefix")?),
            ENDS_WITH_SUBSTRING => Self::EndsWith(substring("Suffix")?),
            MATCHES => {
                let expression = text("Expression")?;
                let ignore_case = flag("IgnoreCase");
                matches_expression(&expression, ignore_case)?;
                Self::Matches {
                    expression,
                    ignore_case,
                }
            }
            IS_SUBSET_OF => Self::SubsetOf(
                object
                    .property("Superset")
                    .and_then(crate::builtins::testing::testsuite::texts)
                    .ok_or_else(|| invalid(format!("{class} needs a text Superset")))?,
            ),
            _ => {
                return Err(invalid(format!(
                    "{class} is not a constraint a selector supports (IsEqualTo, ContainsSubstring, StartsWithSubstring, EndsWithSubstring, Matches, IsSubsetOf)"
                )))
            }
        })
    }
}

/// The folder that holds a test file, above any `+package` and `@class`
/// folders: the TestSuite `BaseFolder`.
pub fn base_folder_of_file(path: &str) -> String {
    let parent = std::path::Path::new(path)
        .parent()
        .map(|parent| parent.to_string_lossy().into_owned())
        .unwrap_or_default();
    base_folder_of_folder(&parent)
}

fn base_folder_of_folder(folder: &str) -> String {
    // Test sources are canonical paths; on Windows those carry the verbatim prefix, which
    // `pwd` and `fullfile` never write.
    let mut path = runmat_filesystem::ordinary_host_path(std::path::Path::new(folder));
    while path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.starts_with('+') || name.starts_with('@'))
    {
        path.pop();
    }
    path.to_string_lossy().into_owned()
}

/// The BaseFolder of a discovered test: its source owner is the folder that
/// holds the file (`path:<folder>`).
pub fn test_base_folder(source: &runmat_test::descriptor::SourceDescriptor) -> String {
    match source.owner_identity.strip_prefix("path:") {
        Some(folder) => {
            let relative = std::path::Path::new(&source.relative_path);
            let joined = std::path::Path::new(folder).join(relative);
            base_folder_of_file(&joined.to_string_lossy())
        }
        None => String::new(),
    }
}

/// Whether a suite element (or a discovered test) satisfies a selector.
pub fn suite_element_matches(selector: &TestSelector, element: &Value) -> BuiltinResult<bool> {
    let Value::Object(object) = element else {
        return Err(invalid("expected a matlab.unittest.TestSuite element"));
    };
    let text = |name: &str| {
        object
            .property(name)
            .and_then(crate::builtins::common::validation::value_text_scalar_string)
            .unwrap_or_default()
    };
    let tags = match object.property("Tags") {
        Some(Value::StringArray(array)) => array
            .data()
            .iter()
            .filter_map(|tag| tag.text_ref().map(|text| text.as_str().to_owned()))
            .collect(),
        Some(value) => crate::builtins::common::validation::value_text_scalar_string(value)
            .into_iter()
            .collect(),
        None => Vec::new(),
    };
    Ok(selector.matches(&SelectorSubject {
        name: &text("Name"),
        procedure_name: &text("ProcedureName"),
        base_folder: &text("BaseFolder"),
        tags: &tags,
    }))
}

pub(crate) fn invalid(message: impl Into<String>) -> crate::RuntimeError {
    crate::build_runtime_error(message)
        .with_identifier("RunMat:Testing:InvalidSelector")
        .build()
}

/// Rebuild the selector object a TestTask `Selector` property shows.
pub fn selector_value(
    runtime: &crate::context::RuntimeContext,
    selector: &TestSelector,
) -> BuiltinResult<crate::execution::RootedValue> {
    super::ensure_testing_classes();
    let object = |class: &str, fields: Vec<(&str, crate::execution::RootedValue)>| {
        let values = fields
            .iter()
            .map(|(name, value)| (*name, value.value().clone()))
            .collect::<Vec<_>>();
        crate::execution::object::construct_object_from_borrowed_fields(
            Some(runtime),
            class,
            values.iter().map(|(name, value)| (*name, value)),
        )
    };
    let text = |text: &str| crate::execution::RootedValue::in_context(Value::string(text), runtime);
    let flag = |flag: bool| crate::execution::RootedValue::in_context(Value::Bool(flag), runtime);
    let constraint = |condition: &TextCondition| -> BuiltinResult<crate::execution::RootedValue> {
        match condition {
            TextCondition::Equal(expected) | TextCondition::Wildcard(expected) => object(
                runmat_types::standard::UNIT_TEST_IS_EQUAL_TO.display_name(),
                vec![("Expected", text(expected)?)],
            ),
            TextCondition::Contains(substring)
            | TextCondition::StartsWith(substring)
            | TextCondition::EndsWith(substring) => {
                let (class, property) = match condition {
                    TextCondition::Contains(_) => (CONTAINS_SUBSTRING, "Substring"),
                    TextCondition::StartsWith(_) => (STARTS_WITH_SUBSTRING, "Prefix"),
                    _ => (ENDS_WITH_SUBSTRING, "Suffix"),
                };
                object(
                    class,
                    vec![
                        (property, text(&substring.text)?),
                        ("IgnoreCase", flag(substring.ignore_case)?),
                        ("IgnoreWhitespace", flag(substring.ignore_whitespace)?),
                    ],
                )
            }
            TextCondition::Matches {
                expression,
                ignore_case,
            } => object(
                MATCHES,
                vec![
                    ("Expression", text(expression)?),
                    ("IgnoreCase", flag(*ignore_case)?),
                ],
            ),
            TextCondition::SubsetOf(superset) => object(
                IS_SUBSET_OF,
                vec![(
                    "Superset",
                    crate::execution::RootedValue::in_context(
                        Value::StringArray(
                            runmat_value::StringArray::new(
                                superset.clone(),
                                vec![1, superset.len()],
                            )
                            .map_err(|error| invalid(error.to_string()))?,
                        ),
                        runtime,
                    )?,
                )],
            ),
        }
    };
    match selector {
        TestSelector::Name(condition) => {
            object(HAS_NAME, vec![("Constraint", constraint(condition)?)])
        }
        TestSelector::ProcedureName(condition) => object(
            HAS_PROCEDURE_NAME,
            vec![("Constraint", constraint(condition)?)],
        ),
        TestSelector::BaseFolder(condition) => object(
            HAS_BASE_FOLDER,
            vec![("Constraint", constraint(condition)?)],
        ),
        TestSelector::Tag(Some(condition)) => {
            object(HAS_TAG, vec![("Constraint", constraint(condition)?)])
        }
        TestSelector::Tag(None) => object(
            HAS_TAG,
            vec![(
                "Constraint",
                crate::execution::RootedValue::in_context(
                    Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
                    runtime,
                )?,
            )],
        ),
        TestSelector::And(first, second) | TestSelector::Or(first, second) => object(
            if matches!(selector, TestSelector::And(..)) {
                AND_SELECTOR
            } else {
                OR_SELECTOR
            },
            vec![
                ("FirstSelector", selector_value(runtime, first)?),
                ("SecondSelector", selector_value(runtime, second)?),
            ],
        ),
        TestSelector::Not(inner) => object(
            NOT_SELECTOR,
            vec![("Selector", selector_value(runtime, inner)?)],
        ),
    }
}
