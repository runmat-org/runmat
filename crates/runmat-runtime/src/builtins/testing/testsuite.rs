use runmat_value::Value;

use crate::BuiltinResult;

#[runmat_macros::runtime_builtin(
    name = "testsuite",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn testsuite(
    runtime: Option<crate::context::RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<Value> {
    crate::output_count::validate_fixed_outputs(
        &runmat_builtins::TESTSUITE_DESCRIPTOR,
        &runmat_builtins::TESTSUITE_ERROR_TOO_MANY_OUTPUTS,
        "testsuite",
    )?;
    crate::testing::discover_tests_in_context(runtime, args).await
}

// ---------------------------------------------------------------------------
// matlab.unittest.selectors and the TestSuite methods that apply them.

use crate::context::RuntimeContext;
use crate::execution::RootedValue;
use crate::testing::selectors::{self as sel, TestSelector, TextCondition};

fn logical(value: &Value) -> Option<bool> {
    match value {
        Value::Bool(flag) => Some(*flag),
        Value::Num(number) => Some(*number != 0.0),
        _ => None,
    }
}

/// A text scalar, string array or cell array of character vectors.
pub(crate) fn texts(value: &Value) -> Option<Vec<String>> {
    use crate::builtins::common::validation::value_text_scalar_string;
    match value {
        Value::StringArray(array) => array
            .data()
            .iter()
            .map(|text| text.text_ref().map(|text| text.as_str().to_owned()))
            .collect(),
        Value::Cell(cell) => cell
            .data()
            .iter()
            .map(|value| value_text_scalar_string(value))
            .collect(),
        other => value_text_scalar_string(other).map(|text| vec![text]),
    }
}

fn selector_runtime(runtime: Option<RuntimeContext>) -> BuiltinResult<RuntimeContext> {
    runtime.ok_or_else(|| sel::invalid("selectors require an active runtime"))
}

fn object(
    runtime: &RuntimeContext,
    class: &str,
    fields: &[(&str, Value)],
) -> BuiltinResult<RootedValue> {
    crate::testing::ensure_testing_classes();
    crate::execution::object::construct_object_from_borrowed_fields(
        Some(runtime),
        class,
        fields.iter().map(|(name, value)| (*name, value)),
    )
}

/// Text becomes an IsEqualTo constraint; a supported constraint is kept.
fn constraint_value(runtime: &RuntimeContext, value: &Value) -> BuiltinResult<Value> {
    TextCondition::from_constraint(value)?;
    if crate::builtins::common::validation::value_text_scalar_string(value).is_some() {
        return object(
            runtime,
            runmat_types::standard::UNIT_TEST_IS_EQUAL_TO.display_name(),
            &[("Expected", value.clone())],
        )
        .map(|rooted| rooted.value().clone());
    }
    Ok(value.clone())
}

async fn has_selector(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
    class: &'static str,
    optional: bool,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let constraint = match (args.first(), args.len()) {
        (Some(value), 1) => constraint_value(&runtime, value)?,
        (None, 0) if optional => Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])),
        _ => {
            return Err(sel::invalid(format!(
                "{class} requires one name, folder or tag (text or a constraint)"
            )))
        }
    };
    object(&runtime, class, &[("Constraint", constraint)])
}

macro_rules! has_builtin {
    ($fn:ident, $name:literal, $class:expr, $optional:expr) => {
        #[runmat_macros::runtime_builtin(
                                            name = $name,
                                            binding_variant = "default",
                                            context = true,
                                            builtin_path = "crate::builtins::testing::testsuite"
                                        )]
        async fn $fn(
            runtime: Option<RuntimeContext>,
            args: crate::call::BuiltinArguments,
        ) -> BuiltinResult<RootedValue> {
            has_selector(runtime, args, $class, $optional).await
        }
    };
}

has_builtin!(
    has_name,
    "matlab.unittest.selectors.HasName",
    sel::HAS_NAME,
    false
);
has_builtin!(
    has_procedure_name,
    "matlab.unittest.selectors.HasProcedureName",
    sel::HAS_PROCEDURE_NAME,
    false
);
has_builtin!(
    has_base_folder,
    "matlab.unittest.selectors.HasBaseFolder",
    sel::HAS_BASE_FOLDER,
    false
);
has_builtin!(
    has_tag,
    "matlab.unittest.selectors.HasTag",
    sel::HAS_TAG,
    true
);

fn combine(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
    class: &str,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let (Some(first), Some(second), 2) = (args.first(), args.get(1), args.len()) else {
        return Err(sel::invalid("combining selectors requires two selectors"));
    };
    TestSelector::from_value(first)?;
    TestSelector::from_value(second)?;
    object(
        &runtime,
        class,
        &[
            ("FirstSelector", first.clone()),
            ("SecondSelector", second.clone()),
        ],
    )
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.selectors.Selector.and",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn selector_and(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    combine(runtime, args, sel::AND_SELECTOR)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.selectors.Selector.or",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn selector_or(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    combine(runtime, args, sel::OR_SELECTOR)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.selectors.Selector.not",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn selector_not(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let (Some(selector), 1) = (args.first(), args.len()) else {
        return Err(sel::invalid("~ requires one selector"));
    };
    TestSelector::from_value(selector)?;
    object(
        &runtime,
        sel::NOT_SELECTOR,
        &[("Selector", selector.clone())],
    )
}

async fn substring_constraint(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
    class: &str,
    property: &str,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = selector_runtime(runtime)?;
    let invalid = || {
        crate::build_runtime_error(format!(
            "{class} requires text, then IgnoringCase and IgnoringWhitespace name-value arguments"
        ))
        .with_identifier("RunMat:Testing:InvalidConstraint")
        .build()
    };
    let text = args
        .first()
        .filter(|value| value_text_scalar_string(value).is_some());
    let Some(text) = text else {
        return Err(invalid());
    };
    if args.len() % 2 != 1 {
        return Err(invalid());
    }
    let (mut ignore_case, mut ignore_whitespace) = (false, false);
    for pair in 0..(args.len() - 1) / 2 {
        let name = value_text_scalar_string(&args[1 + 2 * pair]).ok_or_else(invalid)?;
        let flag = logical(&args[2 + 2 * pair]).ok_or_else(invalid)?;
        match name.to_ascii_lowercase().as_str() {
            "ignoringcase" => ignore_case = flag,
            "ignoringwhitespace" => ignore_whitespace = flag,
            _ => return Err(invalid()),
        }
    }
    object(
        &runtime,
        class,
        &[
            (property, text.clone()),
            ("IgnoreCase", Value::Bool(ignore_case)),
            ("IgnoreWhitespace", Value::Bool(ignore_whitespace)),
        ],
    )
}

macro_rules! substring_builtin {
    ($fn:ident, $name:literal, $class:expr, $property:literal) => {
        #[runmat_macros::runtime_builtin(
                                            name = $name,
                                            binding_variant = "default",
                                            context = true,
                                            builtin_path = "crate::builtins::testing::testsuite"
                                        )]
        async fn $fn(
            runtime: Option<RuntimeContext>,
            args: crate::call::BuiltinArguments,
        ) -> BuiltinResult<RootedValue> {
            substring_constraint(runtime, args, $class, $property).await
        }
    };
}

substring_builtin!(
    contains_substring,
    "matlab.unittest.constraints.ContainsSubstring",
    sel::CONTAINS_SUBSTRING,
    "Substring"
);
substring_builtin!(
    starts_with_substring,
    "matlab.unittest.constraints.StartsWithSubstring",
    sel::STARTS_WITH_SUBSTRING,
    "Prefix"
);
substring_builtin!(
    ends_with_substring,
    "matlab.unittest.constraints.EndsWithSubstring",
    sel::ENDS_WITH_SUBSTRING,
    "Suffix"
);

/// `Matches(expression)` and `Matches(expression, IgnoringCase=tf)`: a
/// constraint satisfied by text the regular expression matches.
#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.Matches",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn matches_constraint(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    use crate::builtins::common::validation::value_text_scalar_string;
    let runtime = selector_runtime(runtime)?;
    let invalid = || {
        crate::build_runtime_error(
            "Matches requires a nonempty regular expression, then the IgnoringCase name-value argument",
        )
        .with_identifier("RunMat:Testing:InvalidConstraint")
        .build()
    };
    let expression = args
        .first()
        .filter(|value| value_text_scalar_string(value).is_some_and(|text| !text.is_empty()))
        .ok_or_else(invalid)?;
    if args.len() % 2 != 1 {
        return Err(invalid());
    }
    let mut ignore_case = false;
    for pair in 0..(args.len() - 1) / 2 {
        let name = value_text_scalar_string(&args[1 + 2 * pair]).ok_or_else(invalid)?;
        if !name.eq_ignore_ascii_case("IgnoringCase") {
            return Err(invalid());
        }
        ignore_case = logical(&args[2 + 2 * pair]).ok_or_else(invalid)?;
    }
    let value = object(
        &runtime,
        sel::MATCHES,
        &[
            ("Expression", expression.clone()),
            ("IgnoreCase", Value::Bool(ignore_case)),
        ],
    )?;
    // Reject an invalid expression when the constraint is made.
    TextCondition::from_constraint(value.value())?;
    Ok(value)
}

/// `IsSubsetOf(superset)`: a constraint satisfied by a value whose elements
/// all occur in `superset`. A selector applies it to one name, folder or tag.
#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.constraints.IsSubsetOf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn is_subset_of_constraint(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let (Some(superset), 1) = (args.first(), args.len()) else {
        return Err(
            crate::build_runtime_error("IsSubsetOf requires one superset")
                .with_identifier("RunMat:Testing:InvalidConstraint")
                .build(),
        );
    };
    object(
        &runtime,
        sel::IS_SUBSET_OF,
        &[("Superset", superset.clone())],
    )
}

/// The elements of a suite that satisfy a selector, as a TestSuite row
/// (a scalar for one element, `1×0` for none).
fn select_suite(
    runtime: &RuntimeContext,
    suite: &Value,
    selector: Option<&TestSelector>,
) -> BuiltinResult<RootedValue> {
    let elements: &[Value] = match suite {
        Value::ObjectArray(array) if array.class_name().is(crate::testing::TEST_SUITE_CLASS) => {
            array.data()
        }
        Value::Object(object) if object.is_class(crate::testing::TEST_SUITE_CLASS) => {
            std::slice::from_ref(suite)
        }
        _ => {
            return Err(sel::invalid(
                "selectIf requires a matlab.unittest.TestSuite",
            ))
        }
    };
    let mut selected = Vec::new();
    for element in elements {
        if selector.map_or(Ok(true), |selector| {
            sel::suite_element_matches(selector, element)
        })? {
            selected.push(element.clone());
        }
    }
    if let [one] = selected.as_slice() {
        return RootedValue::in_context(one.clone(), runtime);
    }
    use crate::execution::object_array::{Class, ObjectArrayConstruction};
    let mut output = ObjectArrayConstruction::new(
        Some(runtime),
        Class::Name(crate::testing::TEST_SUITE_CLASS.display_name()),
        selected.len(),
        &[1, selected.len()],
        std::iter::empty(),
        true,
    )?;
    for value in selected {
        output.push(value)?;
    }
    output.finish()
}

/// A selector argument, or `selectIf`-style name-value arguments
/// (Name, ProcedureName, BaseFolder, Tag with wildcards), all combined.
fn selector_arguments(args: &[Value]) -> BuiltinResult<Option<TestSelector>> {
    let mut combined: Option<TestSelector> = None;
    let mut push = |selector: TestSelector| {
        combined = Some(match combined.take() {
            Some(previous) => TestSelector::And(Box::new(previous), Box::new(selector)),
            None => selector,
        });
    };
    let mut index = 0;
    while index < args.len() {
        if let Value::Object(_) = &args[index] {
            push(TestSelector::from_value(&args[index])?);
            index += 1;
            continue;
        }
        let name = crate::builtins::common::validation::value_text_scalar_string(&args[index])
            .ok_or_else(|| sel::invalid("expected a selector or a name-value argument"))?;
        let value = args
            .get(index + 1)
            .ok_or_else(|| sel::invalid(format!("{name} requires a value")))?;
        let patterns = texts(value).ok_or_else(|| sel::invalid(format!("{name} requires text")))?;
        if let Some(selector) = TestSelector::from_wildcards(&name, &patterns)? {
            push(selector);
        }
        index += 2;
    }
    Ok(combined)
}

#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestSuite.selectIf",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn test_suite_select_if(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let Some(suite) = args.first() else {
        return Err(sel::invalid("selectIf requires a TestSuite and a selector"));
    };
    let rest = args.iter().skip(1).cloned().collect::<Vec<_>>();
    if rest.is_empty() {
        return Err(sel::invalid("selectIf requires a selector"));
    }
    let selector = selector_arguments(&rest)?;
    select_suite(&runtime, suite, selector.as_ref())
}

/// `TestSuite.fromFolder/fromFile/fromClass`: discover through `testsuite`,
/// then keep the tests the selector and name-value filters select.
async fn suite_from(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
    method: &str,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let Some(target) = args.first() else {
        return Err(sel::invalid(format!(
            "TestSuite.{method} requires a test location"
        )));
    };
    let target = match target {
        // `?TestClass` gives a meta.class value (a class reference) naming the class.
        Value::ClassRef(class) if method == "fromClass" => Value::string(class.to_string()),
        Value::Object(object) if method == "fromClass" => object
            .property("Name")
            .cloned()
            .ok_or_else(|| sel::invalid("fromClass requires a meta.class value or a class name"))?,
        other => other.clone(),
    };
    let mut discovery = vec![target];
    let mut filters = Vec::new();
    let rest = args.iter().skip(1).cloned().collect::<Vec<_>>();
    let mut index = 0;
    while index < rest.len() {
        if let Value::Object(_) = &rest[index] {
            filters.push(rest[index].clone());
            index += 1;
            continue;
        }
        let name = crate::builtins::common::validation::value_text_scalar_string(&rest[index])
            .ok_or_else(|| sel::invalid("expected a selector or a name-value argument"))?;
        let value = rest
            .get(index + 1)
            .ok_or_else(|| sel::invalid(format!("{name} requires a value")))?
            .clone();
        match name.to_ascii_lowercase().as_str() {
            "includingsubfolders" | "includesubfolders" if method == "fromFolder" => {
                discovery.push(Value::string("IncludeSubfolders"));
                discovery.push(value);
            }
            _ => {
                filters.push(Value::string(name));
                filters.push(value);
            }
        }
        index += 2;
    }
    let selector = selector_arguments(&filters)?;
    let arguments = crate::call::BuiltinArguments::from_borrowed(&discovery, Some(&runtime))?;
    let suite = crate::testing::discover_tests_in_context(Some(runtime.clone()), arguments).await?;
    select_suite(&runtime, &suite, selector.as_ref())
}

macro_rules! suite_from_builtin {
    ($fn:ident, $name:literal, $method:literal) => {
        #[runmat_macros::runtime_builtin(
                                            name = $name,
                                            binding_variant = "default",
                                            context = true,
                                            builtin_path = "crate::builtins::testing::testsuite"
                                        )]
        async fn $fn(
            runtime: Option<RuntimeContext>,
            args: crate::call::BuiltinArguments,
        ) -> BuiltinResult<RootedValue> {
            suite_from(runtime, args, $method).await
        }
    };
}

suite_from_builtin!(
    test_suite_from_folder,
    "matlab.unittest.TestSuite.fromFolder",
    "fromFolder"
);
suite_from_builtin!(
    test_suite_from_file,
    "matlab.unittest.TestSuite.fromFile",
    "fromFile"
);
suite_from_builtin!(
    test_suite_from_class,
    "matlab.unittest.TestSuite.fromClass",
    "fromClass"
);

/// `table(results)`: one row per TestResult with the variables Name,
/// Passed, Failed, Incomplete, Duration and Details.
#[runmat_macros::runtime_builtin(
    name = "matlab.unittest.TestResult.table",
    binding_variant = "default",
    context = true,
    builtin_path = "crate::builtins::testing::testsuite"
)]
async fn test_result_table(
    runtime: Option<RuntimeContext>,
    args: crate::call::BuiltinArguments,
) -> BuiltinResult<RootedValue> {
    let runtime = selector_runtime(runtime)?;
    let (Some(results), 1) = (args.first(), args.len()) else {
        return Err(crate::build_runtime_error(
            "table requires a matlab.unittest.TestResult array",
        )
        .with_identifier("RunMat:Testing:InvalidTestResult")
        .build());
    };
    test_result_table_of(&runtime, results).await
}

/// Whether `table(value)` is the TestResult `table` method.
pub(crate) fn is_test_result(value: &Value) -> bool {
    match value {
        Value::ObjectArray(array) => array.class_name().is(crate::testing::TEST_RESULT_CLASS),
        Value::Object(object) => object.is_class(crate::testing::TEST_RESULT_CLASS),
        _ => false,
    }
}

pub(crate) async fn test_result_table_of(
    runtime: &RuntimeContext,
    results: &Value,
) -> BuiltinResult<RootedValue> {
    let invalid = || {
        crate::build_runtime_error("table requires a matlab.unittest.TestResult array")
            .with_identifier("RunMat:Testing:InvalidTestResult")
            .build()
    };
    let elements: &[Value] = match results {
        Value::ObjectArray(array) if array.class_name().is(crate::testing::TEST_RESULT_CLASS) => {
            array.data()
        }
        Value::Object(object) if object.is_class(crate::testing::TEST_RESULT_CLASS) => {
            std::slice::from_ref(results)
        }
        _ => return Err(invalid()),
    };
    let rows = elements.len();
    let property = |element: &Value, name: &str| match element {
        Value::Object(object) => object.property(name).cloned(),
        _ => None,
    };
    let flag = |element: &Value, name: &str| {
        u8::from(matches!(property(element, name), Some(Value::Bool(true))))
    };
    let names = elements
        .iter()
        .map(|element| {
            let name = property(element, "Name")
                .as_ref()
                .and_then(crate::builtins::common::validation::value_text_scalar_string)
                .unwrap_or_default();
            Value::CharArray(runmat_value::CharArray::new_row(&name))
        })
        .collect::<Vec<_>>();
    let logical = |name: &str| -> BuiltinResult<Value> {
        runmat_value::LogicalArray::new(
            elements.iter().map(|element| flag(element, name)).collect(),
            vec![rows, 1],
        )
        .map(Value::LogicalArray)
        .map_err(|message| crate::build_runtime_error(message).build())
    };
    let durations = elements
        .iter()
        .map(|element| match property(element, "Duration") {
            Some(Value::Num(seconds)) => seconds,
            _ => f64::NAN,
        })
        .collect::<Vec<_>>();
    let details = elements
        .iter()
        .map(|element| {
            property(element, "Details")
                .unwrap_or_else(|| Value::Tensor(runmat_value::Tensor::zeros(vec![0, 0])))
        })
        .collect::<Vec<_>>();
    let column = |values: Vec<Value>| -> BuiltinResult<Value> {
        runmat_value::CellArray::new(values, rows, 1)
            .map(Value::Cell)
            .map_err(|message| crate::build_runtime_error(message).build())
    };
    let variable_names = runmat_value::CellArray::new(
        [
            "Name",
            "Passed",
            "Failed",
            "Incomplete",
            "Duration",
            "Details",
        ]
        .iter()
        .map(|name| Value::CharArray(runmat_value::CharArray::new_row(name)))
        .collect(),
        1,
        6,
    )
    .map(Value::Cell)
    .map_err(|message| crate::build_runtime_error(message).build())?;
    let arguments = vec![
        column(names)?,
        logical("Passed")?,
        logical("Failed")?,
        logical("Incomplete")?,
        Value::Tensor(
            runmat_value::Tensor::new(durations, vec![rows, 1])
                .map_err(|message| crate::build_runtime_error(message).build())?,
        ),
        column(details)?,
        Value::string("VariableNames"),
        variable_names,
    ];
    crate::dispatcher::call_builtin_async_with_outputs_in_context(runtime, "table", &arguments, 1)
        .await
}
