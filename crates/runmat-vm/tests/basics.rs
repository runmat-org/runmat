#[path = "support/captured_arguments.rs"]
mod captured_arguments;
#[path = "support/document_host.rs"]
mod document_host;
#[path = "support/mod.rs"]
mod test_helpers;

use captured_arguments::is_expand_all_cell_contents;

use runmat_accelerate::ShapeInfo;
use runmat_value::{IntegerStorage, Value};
use runmat_vm::Instr;
use std::convert::TryInto;
use std::path::Path;
use test_helpers::compile_source;
use test_helpers::interpret;

fn execute_source(source: &str) -> runmat_runtime::execution::RootedValues {
    let bytecode = compile_source(source).expect("compile source");
    interpret(&bytecode).expect("execute bytecode")
}

fn execute_source_result(
    source: &str,
) -> Result<runmat_runtime::execution::RootedValues, Box<runmat_runtime::RuntimeError>> {
    let bytecode = compile_source(source).expect("compile source");
    interpret(&bytecode).map_err(Box::new)
}

#[cfg(feature = "portfolio-qualification")]
#[test]
fn compiled_portfolio_uses_the_selected_constructor_and_receiver_methods() {
    use runmat_execution::cancellation::CancellationSource;
    use runmat_runtime::builtin::{portfolio_qualification_bare_calls, qualify_portfolio};
    use runmat_runtime::context::RuntimeContext;
    use runmat_runtime::execution::RuntimeExecutionService;
    use std::rc::Rc;
    use test_helpers::{compile_source_with_lowering_context, interpret_in_context};

    let unselected = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let runtime = qualify_portfolio(&unselected).expect("admit Portfolio callable scope");
    let compile = |source: &str| {
        let context = runmat_hir::LoweringContext::empty()
            .with_selected_bare_calls(portfolio_qualification_bare_calls(&runtime));
        compile_source_with_lowering_context(source, &context).expect("compile Portfolio source")
    };
    let bytecode = compile(
        r#"
emptyModel = Portfolio;
original = Portfolio(Mean=[0.25, 0.5], Covar=1, budget=1);
copy = Portfolio(original, "LowerBudget", 0.5);
[originalLower, originalUpper] = getBudget(original);
[copyLower, copyUpper] = copy.getBudget();
[meanOut, covarianceOut] = copy.getAssetMoments();
budgetProperty = copy.LowerBudget;
bounded = setBounds(original, 0.25, 0.75, BoundType="Conditional");
defaulted = bounded.setDefaultConstraints();
boundCategories = bounded.BoundType;
defaultCategories = defaulted.BoundType;
[defaultLower, defaultUpper] = getBounds(defaulted);
named = setAssetList(original, 'Alpha', "Beta");
defaultNames = original.setAssetList();
unchangedNames = named.setAssetList();
held = named.setInitPort(0.5, 2);
costed = setCosts(held, 0.125, [0.25, 0.5]);
[buy, sell] = costed.getCosts();
buyPrefix = getCosts(costed);
measured = Portfolio(costed, "AssetCovar", [4, 9], "RiskFreeRate", 0.125);
w = [1, 0; 0, 0.5];
riskOnly = estimatePortRisk(measured, w);
returnOnly = measured.estimatePortReturn(w);
[riskPair, returnPair] = estimatePortMoments(measured, w);
riskPrefix = measured.estimatePortMoments(w);
frontierModel = defaulted.setInitPort(0.5);
[allLimits, purchases, sales] = estimateFrontierLimits(frontierModel);
minOnly = frontierModel.estimateFrontierLimits("Min");
maxOnly = frontierModel.estimateFrontierLimits('Max');
explicitBoth = frontierModel.estimateFrontierLimits([]);
grid = frontierModel.estimateFrontier(3);
defaultGrid = estimateFrontier(frontierModel);
onePoint = frontierModel.estimateFrontier(1);
byReturn = estimateFrontierByReturn(frontierModel, [0.4375, 0.375]);
byRisk = frontierModel.estimateFrontierByRisk(sqrt(0.625));
iterativeRisk = estimateFrontierByRisk(frontierModel, sqrt(0.625), Method="iterative");
shortable = Portfolio(Mean=[1, 0], Covar=[1, 2; 2, 5], budget=1);
[shortWeights, shortPurchases, shortSales] = shortable.estimateFrontierByRisk([1, 5, 0.5]);
boundedReturn = Portfolio(Mean=[1, 0], Covar=[1, 0; 0, 1], AInequality=[3, 0], bInequality=1);
boundedReturnWeights = boundedReturn.estimateFrontierByRisk([0.25, 0]);
boundedReturnRisks = estimatePortRisk(boundedReturn, boundedReturnWeights);
"#,
    );
    let values = interpret_in_context(&bytecode, runtime.clone()).expect("execute selected source");
    let read = |name: &str| {
        let slot = bytecode
            .var_names
            .iter()
            .find_map(|(&slot, binding)| (binding == name).then_some(slot))
            .expect("compiled workspace slot");
        values.get(slot).expect("selected workspace value")
    };
    assert!(matches!(read("emptyModel"), Value::Object(value) if value.is_authored_portfolio()));
    assert_eq!(read("originalLower"), &Value::Num(1.0));
    assert_eq!(read("originalUpper"), &Value::Num(1.0));
    assert_eq!(read("copyLower"), &Value::Num(0.5));
    assert_eq!(read("copyUpper"), &Value::Num(1.0));
    assert_eq!(read("budgetProperty"), read("copyLower"));
    let Value::Object(copy) = read("copy") else {
        panic!("copy must still be an authored Portfolio");
    };
    assert_eq!(read("meanOut"), copy.property("AssetMean").unwrap());
    assert_eq!(read("covarianceOut"), copy.property("AssetCovar").unwrap());
    for (name, code) in [("boundCategories", 1.0), ("defaultCategories", 2.0)] {
        let Value::Object(categories) = read(name) else {
            panic!("expected categorical BoundType");
        };
        assert!(categories.is_class(runmat_types::standard::CATEGORICAL));
        let Some(Value::Tensor(codes)) = categories.property("Codes") else {
            panic!("expected categorical codes");
        };
        assert_eq!(codes.shape(), [2, 1]);
        assert_eq!(codes.as_f64_slice().unwrap(), &[code; 2]);
    }
    assert!(matches!(read("defaultLower"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[0.0, 0.0][..])));
    assert!(matches!(read("defaultUpper"), Value::Tensor(value) if value.shape() == [0, 0]));
    let property = |binding, field| {
        let Value::Object(model) = read(binding) else {
            panic!("expected authored Portfolio at {binding}");
        };
        model.property(field).expect("authored Portfolio property")
    };
    let assert_names = |binding, expected: [&str; 2]| {
        let Value::Cell(list) = property(binding, "AssetList") else {
            panic!("expected asset name cell row");
        };
        assert_eq!(list.shape.as_slice(), &[1, 2]);
        for (actual, label) in list.data().iter().zip(expected) {
            assert_eq!(
                actual,
                &Value::CharArray(runmat_value::CharArray::new_row(label))
            );
        }
    };
    assert_names("named", ["Alpha", "Beta"]);
    assert_names("defaultNames", ["Asset1", "Asset2"]);
    assert_eq!(
        property("unchangedNames", "AssetList"),
        property("named", "AssetList")
    );
    assert!(matches!(property("held", "InitPort"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[0.5, 0.5][..])));
    assert!(matches!(property("held", "BuyCost"), Value::Tensor(value) if value.shape() == [0, 0]));
    assert!(matches!(read("buy"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[0.125, 0.125][..])));
    assert!(matches!(read("sell"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[0.25, 0.5][..])));
    assert_eq!(read("buyPrefix"), read("buy"));
    assert!(matches!(read("riskPair"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[2.0, 1.5][..])));
    assert!(matches!(read("returnPair"), Value::Tensor(value)
        if value.shape() == [2, 1] && value.as_f64_slice() == Some(&[-0.0625, 0.1875][..])));
    assert_eq!(read("riskOnly"), read("riskPair"));
    assert_eq!(read("riskPrefix"), read("riskPair"));
    assert_eq!(read("returnOnly"), read("returnPair"));
    let expect_frontier = |name, shape, expected: &[f64]| {
        let Value::Tensor(value) = read(name) else {
            panic!("expected the real frontier matrix {name}");
        };
        assert_eq!(value.shape(), shape, "{name}");
        let actual = value.as_f64_slice().expect("double frontier weights");
        assert_eq!(actual.len(), expected.len(), "{name}");
        for (&actual, &expected) in actual.iter().zip(expected) {
            assert!(
                (actual - expected).abs() < 1e-6,
                "{name}: {actual} vs {expected}"
            );
        }
    };
    expect_frontier("allLimits", [2, 2], &[0.5, 0.5, 0., 1.]);
    expect_frontier("explicitBoth", [2, 2], &[0.5, 0.5, 0., 1.]);
    expect_frontier("purchases", [2, 2], &[0., 0., 0., 0.5]);
    expect_frontier("sales", [2, 2], &[0., 0., 0.5, 0.]);
    expect_frontier("minOnly", [2, 1], &[0.5, 0.5]);
    expect_frontier("maxOnly", [2, 1], &[0., 1.]);
    expect_frontier("onePoint", [2, 1], &[0.5, 0.5]);
    expect_frontier("grid", [2, 3], &[0.5, 0.5, 0.25, 0.75, 0., 1.]);
    assert!(matches!(read("defaultGrid"), Value::Tensor(value) if value.shape() == [2, 10]));
    expect_frontier("byReturn", [2, 2], &[0.25, 0.75, 0.5, 0.5]);
    expect_frontier("byRisk", [2, 1], &[0.25, 0.75]);
    expect_frontier("iterativeRisk", [2, 1], &[0.25, 0.75]);
    // Under w1+w2=1, variance is (1+w2)^2+w2^2. The two caps
    // expose different exact shortable optima, not an uncapped maximum.
    // Below the true minimum risk the third column is the original minimum.
    expect_frontier("shortWeights", [2, 3], &[2., -1., 5., -4., 1.5, -0.5]);
    expect_frontier("shortPurchases", [2, 3], &[2., 0., 5., 0., 1.5, 0.]);
    expect_frontier("shortSales", [2, 3], &[0., 1., 0., 4., 0., 0.5]);
    // The most profitable uncapped feasible holding has w1 = 1/3 with
    // free w2, so no binary64 portfolio can attain its exact return.
    // Both smaller requested caps have attainable solutions.
    expect_frontier("boundedReturnWeights", [2, 2], &[0.25, 0., 0., 0.]);
    let Value::Tensor(bounded_risks) = read("boundedReturnRisks") else {
        panic!("expected the measured risk of each admitted bounded-return portfolio");
    };
    let risks = bounded_risks.as_f64_slice().unwrap();
    assert_eq!(bounded_risks.shape(), [2, 1]);
    assert!(risks[0] <= 0.25 && risks[0] > 0.25 - 1e-6);
    assert_eq!(risks[1], 0.);

    let unavailable = compile(
        "p = Portfolio(Mean=[1, 0], Covar=[1, 0; 0, 1], AInequality=[3, 0], bInequality=1); result = p.estimateFrontierByRisk(0.5);",
    );
    let error = interpret_in_context(&unavailable, runtime.clone())
        .expect_err("above-range risk needs a publishable uncapped endpoint");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:Unverified"));

    assert!(interpret_in_context(&bytecode, unselected).is_err());
    let cancellation = CancellationSource::new();
    let replaced = runtime
        .clone()
        .with_cancellation_token(cancellation.token());
    assert!(portfolio_qualification_bare_calls(&replaced).is_empty());
    let error = interpret_in_context(&compile("result = Portfolio();"), replaced)
        .expect_err("a new cancellation generation cannot reuse the grant");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Portfolio:QualificationScope")
    );
    let foreign = RuntimeContext::new(Rc::new(RuntimeExecutionService::new()));
    let foreign = foreign.clone().with_service_ports(
        foreign
            .service_ports()
            .clone()
            .with_builtin(runtime.service_ports().builtin().unwrap().clone()),
    );
    assert!(portfolio_qualification_bare_calls(&foreign).is_empty());
    let error = interpret_in_context(&compile("result = Portfolio();"), foreign)
        .expect_err("a foreign session cannot reuse the grant");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Portfolio:QualificationScope")
    );
    let error = interpret_in_context(
        &compile("p = Portfolio(); [first, second, third] = p.getBudget();"),
        runtime.clone(),
    )
    .expect_err("the selected getter has at most two outputs");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:TooManyOutputs"));
    let error = interpret_in_context(
        &compile("p = Portfolio(); result = p.getBudget(1);"),
        runtime.clone(),
    )
    .expect_err("the selected getter takes no input after its receiver");
    assert_eq!(error.identifier(), Some("RunMat:Portfolio:InvalidInput"));

    let shadowed = compile("Portfolio = 7; result = Portfolio;");
    let values = interpret_in_context(&shadowed, runtime).expect("ordinary variable shadows call");
    let slot = shadowed
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "result").then_some(slot))
        .unwrap();
    assert_eq!(values.get(slot), Some(&Value::Num(7.0)));
}

#[test]
fn character_array_slices_preserve_rows_columns_and_linear_order() {
    let input = "chars = ['abcd'; 'wxyz']; row = chars(2,:); column = chars(:,3); linear = chars([1 4]); last = chars(end,:)";
    let bytecode = compile_source(input).expect("compile character indexing");
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::IndexSlice(2, ..))));
    let vars = interpret(&bytecode).expect("execute character indexing");
    let has_char = |shape: &[usize], data: &[char]| {
        vars.iter().any(|value| {
            matches!(value, Value::CharArray(chars) if chars.shape() == shape
                && runmat_value::decode_utf16_code_units(chars.data()).expect("valid UTF-16 text fixture")
                    == data.iter().collect::<String>())
        })
    };
    assert!(has_char(&[1, 4], &['w', 'x', 'y', 'z']));
    assert!(has_char(&[2, 1], &['c', 'y']));
    assert!(has_char(&[1, 2], &['a', 'x']));
}

#[test]
fn linear_numeric_vector_indexing_preserves_vector_source_orientation() {
    let source = "x = zeros(4,1); a = x(2:3); k = [2 3]; b = x(k); y = zeros(1,4); c = y([2;3]); x(2:3) = x(2:3) + [1;2]; ok = size(a,1)==2 && size(a,2)==1 && size(b,1)==2 && size(b,2)==1 && size(c,1)==1 && size(c,2)==2 && x(2)==1 && x(3)==2;";
    let bytecode = compile_source(source).expect("compile vector orientation fixture");
    let ok_slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "ok").then_some(slot))
        .expect("ok binding");
    let vars = interpret(&bytecode).expect("execute vector orientation fixture");
    assert!(
        matches!(vars.get(ok_slot), Some(Value::Bool(true))),
        "unexpected ok binding: {:?}",
        vars.get(ok_slot)
    );
}

#[test]
fn real_numeric_tensor_rhs_assigns_into_complex_slice() {
    let source = "w = complex(zeros(4,2)); w(2:3,1) = [5;6]; s = complex(single(zeros(2,1))); s(1:2) = single([3;4]); ok = real(w(2,1))==5 && real(w(3,1))==6 && imag(w(2,1))==0 && imag(w(3,1))==0 && real(s(1))==3 && real(s(2))==4 && imag(s(1))==0;";
    let bytecode = compile_source(source).expect("compile complex RHS fixture");
    let ok_slot = bytecode
        .var_names
        .iter()
        .find_map(|(&slot, name)| (name == "ok").then_some(slot))
        .expect("ok binding");
    let vars = interpret(&bytecode).expect("execute complex RHS fixture");
    assert!(
        matches!(vars.get(ok_slot), Some(Value::Bool(true))),
        "unexpected ok binding: {:?}",
        vars.get(ok_slot)
    );
}

fn matlab_single_quoted_path(path: &Path) -> String {
    path.to_string_lossy().replace('\'', "''")
}

#[test]
fn arithmetic_and_assignment() {
    let input = "x = 1 + 2; y = x * x";
    let vars = execute_source(input);
    let x: f64 = (&vars[0]).try_into().unwrap();
    let y: f64 = (&vars[1]).try_into().unwrap();
    assert_eq!(x, 3.0);
    assert_eq!(y, 9.0);
}

#[test]
fn compiled_bsxfun_preserves_exact_integer_and_native_single_results() {
    let vars = execute_source(
        "base = uint64(9007199254740992); a = [base+uint64(1);base+uint64(3)]; c = bsxfun(@plus,a,uint64(1)); p = bsxfun(@gt,a,base+uint64(2)); s = bsxfun(@plus,single([1 2]),single(1));",
    );
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&IntegerStorage::U64(vec![9_007_199_254_740_994, 9_007_199_254_740_996]))
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::LogicalArray(array) if array.data == vec![0, 1]
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.as_f32_slice() == Some(&[2.0, 3.0])
    )));
}

#[test]
fn compiled_builtin_inherits_exact_integer_single_and_output_count_semantics() {
    let vars = execute_source(
        "base = uint64(9007199254740992); a = [base+uint64(1);base+uint64(3)]; c = builtin('plus',a,uint64(1)); s = builtin('plus',single([1 2]),single(1)); [i,j] = builtin('find',int16([0 3;4 0]));",
    );
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&IntegerStorage::U64(vec![9_007_199_254_740_994, 9_007_199_254_740_996]))
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor) if tensor.as_f32_slice() == Some(&[2.0, 3.0])
    )));
    let double_indices = vars
        .iter()
        .filter(|value| {
            matches!(
                value,
                Value::Tensor(tensor)
                    if tensor.shape() == vec![2, 1]
                        && tensor.as_f64_slice().is_some()
                        && tensor.materialize_f64().iter().all(|entry| matches!(*entry, 1.0 | 2.0))
            )
        })
        .count();
    assert!(
        double_indices >= 2,
        "expected delegated find row and column outputs"
    );
}

#[test]
fn compiled_integer_arithmetic_rejects_ordered_logical_operands() {
    let expressions = [
        "integer_value + logical_value",
        "logical_value + integer_value",
        "integer_value - logical_value",
        "logical_value - integer_value",
        "integer_value .* logical_value",
        "logical_value .* integer_value",
        "integer_value ./ logical_value",
        "logical_value ./ integer_value",
        r"integer_value .\ logical_value",
        r"logical_value .\ integer_value",
        "integer_value .^ logical_value",
        "logical_value .^ integer_value",
        "rem(integer_value, logical_value)",
        "rem(logical_value, integer_value)",
        "mod(integer_value, logical_value)",
        "mod(logical_value, integer_value)",
    ];
    for expression in expressions {
        let source = format!(
            "integer_value = int64([1 2]); logical_value = logical([1 0]); output = {expression};"
        );
        let bytecode = compile_source(&source).expect("compile integer/logical expression");
        let error =
            interpret(&bytecode).expect_err("compiled integer/logical arithmetic must fail");
        assert!(
            error
                .to_string()
                .contains("integer arrays can only be combined with scalar double values"),
            "{expression}: unexpected error: {error}"
        );
    }
}

#[test]
fn bare_random_builtin_identifiers_execute_as_zero_arg_calls() {
    let input = "\
        rng(123);
        a = rand;
        b = rand(2, 3);
        c = randn;
        rand = 7;
        d = rand;
        out = [a, numel(b), numel(c), d];
    ";
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.shape(), vec![1, 4]);
    assert!(out.materialize_f64()[0] > 0.0 && out.materialize_f64()[0] < 1.0);
    assert_eq!(out.materialize_f64()[1], 6.0);
    assert_eq!(out.materialize_f64()[2], 1.0);
    assert_eq!(out.materialize_f64()[3], 7.0);
}

#[test]
fn rand_legacy_seed_forms_execute_from_source() {
    let input = "\
        rand(\"seed\", 2026);
        prefix = rand(1, 4);
        s = rand('seed');
        a = rand(1, 4);
        rand('seed', s);
        b = rand(1, 4);
        result = [sum(abs(a - b)), abs(s - 2026)];
    ";
    let vars = execute_source(input);
    let result = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 2] => Some(tensor),
            _ => None,
        })
        .expect("expected result tensor");
    assert!(result.materialize_f64()[0].abs() < 1.0e-12);
    assert!(result.materialize_f64()[1] > 1.0);
}

#[test]
fn opentoline_dispatches_editor_navigation_request() {
    let mut path = std::env::temp_dir();
    path.push(format!(
        "runmat_opentoline_vm_{}_{}.m",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::write(&path, "a = 1;\nb = 2;\n").expect("write temp script");
    let quoted = matlab_single_quoted_path(&path);
    let source = format!("opentoline('{quoted}', 2, 1); ok = 1;");

    let (context, host) = document_host::context();
    let _context = context.enter();
    let vars = execute_source(&source);
    assert_eq!(
        *host.requests.borrow(),
        vec![runmat_runtime::context::HostDocumentRequest::Navigate {
            path: std::fs::canonicalize(&path).expect("canonical file"),
            location: runmat_runtime::context::HostTextLocation {
                line: std::num::NonZeroUsize::new(2).unwrap(),
                column: std::num::NonZeroUsize::new(1).unwrap(),
                selection: runmat_runtime::context::HostTextSelection::Caret,
            },
        }]
    );
    let _ = std::fs::remove_file(&path);

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(v) if *v == 1.0)));
}

#[test]
fn opentoline_reports_missing_editor_host_instead_of_noop_success() {
    let path = std::env::temp_dir().join(format!(
        "runmat_opentoline_no_host_{}_{}.m",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::write(&path, "a = 1;\n").expect("write source");
    let quoted = matlab_single_quoted_path(&path);
    let error = execute_source_result(&format!("opentoline('{quoted}', 1);")).unwrap_err();
    std::fs::remove_file(&path).expect("remove fixture source");
    assert_eq!(
        error.identifier(),
        Some("RunMat:host:DocumentInteractionUnavailable")
    );
}

#[test]
fn opentoline_command_form_dispatches_text_line_and_column() {
    let mut dir = std::env::temp_dir();
    dir.push(format!(
        "runmat_opentoline_vm_dir_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    std::fs::create_dir(&dir).expect("create temp dir");
    let path = dir.join("opentoline_command_form.m");
    std::fs::write(&path, "alpha = 1;\nbeta = 2;\n").expect("write temp script");
    let quoted_dir = matlab_single_quoted_path(&dir);
    let source =
        format!("addpath('{quoted_dir}'); opentoline opentoline_command_form 2 1; ok = 1;");

    let (context, host) = document_host::context();
    let _context = context.enter();
    let vars = execute_source(&source);
    assert!(matches!(host.requests.borrow().as_slice(), [
        runmat_runtime::context::HostDocumentRequest::Navigate { location, .. }
    ] if location.line.get() == 2 && location.column.get() == 1));
    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_dir(&dir);

    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(v) if *v == 1.0)));
}

#[test]
fn nan_constant_and_constructor_coexist() {
    let input = "\
        a = nan;
        b = nan(2, 3);
        c = NaN;
        out = [isnan(a), numel(b), all(isnan(b(:))), isnan(c)];
    ";
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64(), vec![1.0, 6.0, 1.0, 1.0]);
}

#[test]
fn inf_constant_and_constructor_coexist() {
    let input = "\
        a = inf;
        b = inf(2, 3);
        c = Inf;
        out = [isinf(a), numel(b), all(isinf(b(:))), isinf(c)];
    ";
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64(), vec![1.0, 6.0, 1.0, 1.0]);
}

#[test]
fn hilbert_builtin_executes_for_fm_demod_shape() {
    let input = r#"
        t = 0:0.001:0.01;
        signal = cos(2*pi*100*t);
        analytic = hilbert(signal);
        phase = unwrap(angle(analytic));
        demod = [diff(phase) 0];
        [b, a] = butter(4, 0.05);
        filtered = filter(b, a, demod);
        out = [numel(analytic), numel(phase), numel(demod), numel(filtered)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64(), vec![11.0, 11.0, 11.0, 11.0]);
}

#[test]
fn buttord_builtin_executes_for_butterworth_workflow() {
    let input = r#"
        [n, Wn] = buttord(0.2, 0.3, 1, 40);
        [b, a] = butter(n, Wn);
        out = [n, Wn, numel(b), numel(a)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64()[0], 12.0);
    assert!((out.materialize_f64()[1] - 0.2108).abs() < 5e-4);
    assert_eq!(out.materialize_f64()[2], 13.0);
    assert_eq!(out.materialize_f64()[3], 13.0);
}

#[test]
fn compiled_buttord_integer_extensions_return_double_design_values() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("[n,Wn] = buttord(uint8(1),uint16(2),uint32(1),uint64(40),'s');");
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(order) if *order == 8.0)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(cutoff) if *cutoff > 1.0 && *cutoff < 2.0)));
}

#[test]
fn compiled_buttord_integer_frequency_respects_compatibility_policy() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let err = execute_source_result("n = buttord(uint8(1),2,1,40,'s');")
        .expect_err("typed integer frequency must be gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:ButtordIntegerFrequencyExtension")
    );
}

#[test]
fn compiled_butter_integer_extensions_preserve_double_filter_outputs() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("[b,a] = butter(uint16(1),uint8(1),'s');");
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.numeric_dtype() == runmat_value::NumericDType::F64
                && tensor.materialize_f64() == vec![0.0, 1.0]
    )));
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.numeric_dtype() == runmat_value::NumericDType::F64
                && tensor.materialize_f64() == vec![1.0, 1.0]
    )));
}

#[test]
fn compiled_butter_integer_order_respects_compatibility_policy() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let err = execute_source_result("b = butter(uint16(1),0.5);")
        .expect_err("typed integer order must be gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:ButterIntegerOrderExtension")
    );
}

#[test]
fn compiled_cat_preserves_exact_integer_dimension_and_data_contracts() {
    let vars = execute_source("c = cat(uint8(2),uint8([1 2]),int16(300),int8(-1));");
    assert!(vars.iter().any(|value| matches!(
        value,
        Value::Tensor(tensor)
            if tensor.integer_storage()
                == Some(&IntegerStorage::U8(vec![1, 2, u8::MAX, 0]))
    )));
}

#[test]
fn compiled_cat_like_form_respects_compatibility_policy() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let err = execute_source_result("c = cat(2,uint8(1),uint8(2),'like',uint8(0));")
        .expect_err("cat like form must be gated");
    assert_eq!(
        err.identifier(),
        Some("RunMat:compatibility:CatLikePrototypeExtension")
    );
}

#[test]
fn pwelch_builtin_executes_for_psd_workflow() {
    let input = r#"
        fs = 32;
        t = 0:31;
        x = sin(2*pi*4*t/fs);
        [pxx, f] = pwelch(x, 32, 0, 32, fs);
        [~, idx] = max(pxx);
        out = [numel(pxx), numel(f), idx, f(idx)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64()[0], 17.0);
    assert_eq!(out.materialize_f64()[1], 17.0);
    assert_eq!(out.materialize_f64()[2], 5.0);
    assert_eq!(out.materialize_f64()[3], 4.0);
}

#[test]
fn periodogram_builtin_executes_for_psd_workflow() {
    let input = r#"
        fs = 32;
        t = 0:31;
        x = sin(2*pi*4*t/fs);
        [pxx, f] = periodogram(x, [], 32, fs);
        [~, idx] = max(pxx);
        out = [numel(pxx), numel(f), idx, f(idx)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 4] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64()[0], 17.0);
    assert_eq!(out.materialize_f64()[1], 17.0);
    assert_eq!(out.materialize_f64()[2], 5.0);
    assert_eq!(out.materialize_f64()[3], 4.0);
}

#[test]
fn spectrogram_builtin_executes_for_stft_workflow() {
    let input = r#"
        fs = 32;
        t = 0:63;
        x = sin(2*pi*4*t/fs);
        [s, f, tt, ps] = spectrogram(x, 32, 16, 32, fs);
        [~, idx] = max(ps(:,1));
        out = [size(s,1), size(s,2), numel(f), numel(tt), idx, f(idx), tt(1)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 7] => Some(tensor),
            _ => None,
        })
        .expect("expected output tensor");
    assert_eq!(out.materialize_f64()[0], 17.0);
    assert_eq!(out.materialize_f64()[1], 3.0);
    assert_eq!(out.materialize_f64()[2], 17.0);
    assert_eq!(out.materialize_f64()[3], 3.0);
    assert_eq!(out.materialize_f64()[4], 5.0);
    assert_eq!(out.materialize_f64()[5], 4.0);
    assert_eq!(out.materialize_f64()[6], 0.5);
}

#[test]
fn pulstran_rectpuls_builtin_executes_for_impulse_train_shape() {
    let input = r#"
        t = -1:0.5:1;
        d = [-0.5 0.5];
        x = pulstran(t, d, 'rectpuls', 0.25);
        out = [numel(x), x(1), x(2), x(3), x(4), x(5)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 6] => Some(tensor),
            _ => None,
        })
        .expect("expected pulse train summary tensor");
    assert_eq!(out.materialize_f64(), vec![5.0, 0.0, 1.0, 0.0, 1.0, 0.0]);
}

#[test]
fn upsample_downsample_builtin_executes_for_discrete_signal_workflow() {
    let input = r#"
        x = [1 2 3 4 5];
        up = upsample(x, 2);
        down = downsample(x, 2);
        shifted = downsample(x, 2, 1);
        resampled = resample(x, 2, 1, [0 1 0]);
        out = [numel(up), up(1), up(2), up(9), up(10), ...
               numel(down), down(1), down(3), ...
               numel(shifted), shifted(1), shifted(2), ...
               numel(resampled), resampled(1), resampled(2), resampled(9), resampled(10)];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 16] => Some(tensor),
            _ => None,
        })
        .expect("expected sample-rate summary tensor");
    assert_eq!(
        out.materialize_f64(),
        vec![10.0, 1.0, 0.0, 5.0, 0.0, 3.0, 1.0, 5.0, 2.0, 2.0, 4.0, 10.0, 1.0, 0.0, 5.0, 0.0,]
    );
}

#[test]
fn nanmax_builtin_executes_for_reduction_and_pairwise_workflows() {
    let input = r#"
        A = [NaN 4 2; 3 NaN NaN];
        M = nanmax(A);
        D = nanmax(A, [], 2);
        P = nanmax([NaN 2 NaN], [3 NaN NaN]);
        out = [M(1), M(2), M(3), D(1), D(2), P(1), P(2), isnan(P(3))];
    "#;
    let vars = execute_source(input);
    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 8] => Some(tensor),
            _ => None,
        })
        .expect("expected nanmax summary tensor");
    assert_eq!(
        out.materialize_f64(),
        vec![3.0, 4.0, 2.0, 4.0, 3.0, 3.0, 2.0, 1.0]
    );
}

#[test]
fn struct_aggregate_literal_uses_typed_instruction_and_overwrites_duplicates() {
    let bytecode = compile_source("s = struct{version = 1, version = 2};").expect("compile source");
    assert!(bytecode.instructions.iter().any(|instr| matches!(
        instr,
        Instr::CreateStructLiteral(fields)
            if fields == &vec!["version".to_string(), "version".to_string()]
    )));

    let vars = interpret(&bytecode).expect("execute bytecode");
    let Value::Struct(st) = &vars[0] else {
        panic!("expected struct value");
    };
    assert_eq!(st.fields.len(), 1);
    assert!(matches!(st.fields.get("version"), Some(Value::Num(v)) if *v == 2.0));
}

#[test]
fn object_aggregate_literal_uses_typed_instruction_and_sets_properties() {
    let bytecode = compile_source("p = ?Point{x = 1, y = 2};").expect("compile source");
    assert!(bytecode.instructions.iter().any(|instr| matches!(
        instr,
        Instr::CreateObjectLiteral { class_name, fields }
            if class_name.is(runmat_types::StaticClassIdentity::new("Point"))
                && fields == &vec!["x".to_string(), "y".to_string()]
    )));

    let vars = interpret(&bytecode).expect("execute bytecode");
    let Value::Object(obj) = &vars[0] else {
        panic!("expected object value");
    };
    assert_eq!(obj.class_name().display_name(), "Point");
    assert!(matches!(obj.properties().get("x"), Some(Value::Num(v)) if *v == 1.0));
    assert!(matches!(obj.properties().get("y"), Some(Value::Num(v)) if *v == 2.0));
}

#[test]
fn logical_ops_use_typed_bytecode() {
    let bytecode = compile_source("a = ~0; b = 1 & 0; c = 1 | 0;").unwrap();

    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::LogicalNot)));
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::LogicalAnd)));
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::LogicalOr)));
    assert!(!bytecode.instructions.iter().any(|instr| matches!(
        instr,
        Instr::CallBuiltinMulti(name, _, _) if matches!(name.as_str(), "not" | "ne")
    )));
}

#[test]
fn nextpow2_supports_common_fft_zero_padding_pattern() {
    let input = "x = [1 2 3 4 5 6 7 8 9]; N = 2^nextpow2(length(x));";
    let vars = execute_source(input);
    let n: f64 = (&vars[1]).try_into().unwrap();
    assert_eq!(n, 16.0);
}

#[test]
fn call_builtin_multi_output_advances_pc_for_zero_outputs() {
    let input = "disp('hi'); x = 42;";
    let vars = execute_source(input);
    let x: f64 = (&vars[0]).try_into().expect("convert x to f64");
    assert_eq!(x, 42.0);
}

#[test]
fn array_construct_like_and_size_vector_inference() {
    // zeros('like', A)
    let src_like = "A = rand(3,4); B = zeros('like', A);";
    let bytecode_like = compile_source(src_like).expect("compile semantic like");
    if let Some(graph_like) = bytecode_like.accel_graph.as_ref() {
        let last_like = graph_like.nodes.last().expect("node");
        let out_id = *last_like.outputs.first().unwrap();
        let out_info = graph_like.value(out_id).expect("out value");
        match &out_info.shape {
            ShapeInfo::Tensor(dims) => {
                assert_eq!(dims, &vec![Some(3), Some(4)]);
            }
            other => panic!("unexpected shape: {:?}", other),
        }
    } else {
        assert!(
            bytecode_like
                .fusion_metadata
                .mir_fusion_candidate_group_count
                == 0
                || bytecode_like.fusion_metadata.instruction_window_count == 0,
            "accel graph omission requires no candidate groups or no instruction windows"
        );
        let result_slot = bytecode_like
            .var_names
            .iter()
            .find_map(|(&slot, name)| (name == "B").then_some(slot))
            .expect("authored zeros-like output");
        let vars_like = interpret(&bytecode_like).expect("execute zeros-like fallback");
        let Value::Tensor(tensor_like) = &vars_like[result_slot] else {
            panic!("expected tensor result for zeros('like', A)");
        };
        assert_eq!(tensor_like.shape(), vec![3, 4]);
        assert_eq!(tensor_like.materialize_f64(), vec![0.0; 12]);
    }

    // zeros([5,6]) via size vector
    let src_sz = "sz = [5,6]; B = zeros(sz);";
    let bytecode_sz = compile_source(src_sz).expect("compile semantic sz");
    if let Some(graph_sz) = bytecode_sz.accel_graph.as_ref() {
        let last_sz = graph_sz.nodes.last().expect("node");
        let out_id_sz = *last_sz.outputs.first().unwrap();
        let out_info_sz = graph_sz.value(out_id_sz).expect("out value");
        match &out_info_sz.shape {
            ShapeInfo::Tensor(dims) => {
                assert_eq!(dims, &vec![Some(5), Some(6)]);
            }
            other => panic!("unexpected shape: {:?}", other),
        }
    } else {
        assert!(
            bytecode_sz.fusion_metadata.mir_fusion_candidate_group_count == 0
                || bytecode_sz.fusion_metadata.instruction_window_count == 0,
            "accel graph omission requires no candidate groups or no instruction windows"
        );
        let result_slot = bytecode_sz
            .var_names
            .iter()
            .find_map(|(&slot, name)| (name == "B").then_some(slot))
            .expect("authored zeros-size output");
        let vars_sz = interpret(&bytecode_sz).expect("execute zeros-size fallback");
        let Value::Tensor(tensor_sz) = &vars_sz[result_slot] else {
            panic!("expected tensor result for zeros(sz)");
        };
        assert_eq!(tensor_sz.shape(), vec![5, 6]);
        assert_eq!(tensor_sz.materialize_f64(), vec![0.0; 30]);
    }
}

#[test]
fn complex_literal_matrix_uses_fixed_size_construction() {
    let input = "A = [1+2i 3-4j];";
    let bytecode = compile_source(input).unwrap();
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::LoadComplex(_, _))),
        "expected complex constant to compile into LoadComplex"
    );
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::CreateMatrix(1, 2))),
        "expected complex literal matrix to use semantic fixed-size construction"
    );
}

#[test]
fn logical_slice_read_and_write_execute() {
    let bytecode =
        compile_source("A = [1 2 3 4]; mask = A > 2; B = A(mask); A(mask) = 9; C = A;").unwrap();
    let vars = test_helpers::interpret(&bytecode).unwrap();

    let Value::Tensor(selected) = &vars[2] else {
        panic!("expected selected tensor, got {:?}", vars[2]);
    };
    assert_eq!(selected.materialize_f64(), vec![3.0, 4.0]);

    let Value::Tensor(updated) = &vars[3] else {
        panic!("expected updated tensor, got {:?}", vars[3]);
    };
    assert_eq!(updated.materialize_f64(), vec![1.0, 2.0, 9.0, 9.0]);
}

#[test]
fn call_result_slice_index_executes() {
    let bytecode =
        compile_source("A = [1 2 3 4]; idx = find(A > 2); B = A(idx); A(idx) = 9; C = A;").unwrap();
    let vars = test_helpers::interpret(&bytecode).unwrap();

    let Value::Tensor(selected) = &vars[2] else {
        panic!("expected selected tensor, got {:?}", vars[2]);
    };
    assert_eq!(selected.materialize_f64(), vec![3.0, 4.0]);

    let Value::Tensor(updated) = &vars[3] else {
        panic!("expected updated tensor, got {:?}", vars[3]);
    };
    assert_eq!(updated.materialize_f64(), vec![1.0, 2.0, 9.0, 9.0]);
}

#[test]
fn scalar_call_result_index_assignment_executes() {
    let bytecode = compile_source("A = [1 2 3]; idx = length(A); A(idx) = 9; B = A;").unwrap();
    let vars = test_helpers::interpret(&bytecode).unwrap();

    let Value::Tensor(updated) = &vars[2] else {
        panic!("expected updated tensor, got {:?}", vars[2]);
    };
    assert_eq!(updated.materialize_f64(), vec![1.0, 2.0, 9.0]);
}

#[test]
fn scalar_value_index_assignment_executes() {
    let bytecode = compile_source("x = 1; x(1) = 2; y = x;").unwrap();
    let vars = test_helpers::interpret(&bytecode).unwrap();
    let updated = vars.last().expect("expected final variable");
    match updated {
        Value::Num(n) => assert!((*n - 2.0).abs() < 1e-9),
        Value::Tensor(t) => {
            assert_eq!(t.shape(), vec![1, 1]);
            assert_eq!(t.materialize_f64(), vec![2.0]);
        }
        other => panic!("expected scalar numeric assignment result, got {other:?}"),
    }
}

#[test]
fn undefined_root_index_assignment_uses_index_assignment_load_semantics() {
    let bytecode = compile_source("x(1) = 7; y = x;").unwrap();
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, runmat_vm::Instr::LoadVarForIndexAssignment(_))),
        "indexed assignment to undefined root should lower through LoadVarForIndexAssignment"
    );
    let vars = test_helpers::interpret(&bytecode).unwrap();
    let updated = vars.last().expect("expected final variable");
    let Value::Tensor(tensor) = updated else {
        panic!("expected tensor assignment result, got {updated:?}");
    };
    assert_eq!(tensor.shape(), vec![1, 1]);
    assert_eq!(tensor.materialize_f64(), vec![7.0]);
}

#[test]
fn undefined_brace_root_uses_cell_creation_without_reclassifying_assigned_numeric() {
    let bytecode = compile_source("c{2} = 9; out = c;").unwrap();
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, runmat_vm::Instr::LoadVarForCellAssignment(_))));
    let vars = test_helpers::interpret(&bytecode).unwrap();
    let Value::Cell(cell) = vars.last().expect("assigned cell output") else {
        panic!("undefined brace root did not become a cell");
    };
    assert_eq!(cell.get(0, 1).unwrap(), Value::Num(9.0));

    let assigned = compile_source("c = 0; c{2} = 9;").unwrap();
    let error =
        test_helpers::interpret(&assigned).expect_err("assigned numeric is not an absent root");
    assert_eq!(error.identifier(), Some("RunMat:CellAssignmentOnNonCell"));
}

#[test]
fn string_array_scalar_index_assignment_executes() {
    let bytecode = compile_source(r#"S = ["a" "b"]; S(2) = "z"; T = S;"#).unwrap();
    let vars = test_helpers::interpret(&bytecode).unwrap();
    let updated = vars.last().expect("expected final variable");
    let Value::StringArray(sa) = updated else {
        panic!("expected string array assignment result, got {updated:?}");
    };
    assert_eq!(sa.shape, vec![1, 2]);
    assert_eq!(sa.data(), vec!["a".to_string(), "z".to_string()]);
}

#[test]
fn complex_literal_matrix_executes() {
    let input = "A = [1+2i 3-4j];";
    let vars = execute_source(input);
    match &vars[0] {
        Value::ComplexTensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 2]);
            assert_eq!(tensor.materialize_f64(), vec![(1.0, 2.0), (3.0, -4.0)]);
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn leading_dot_complex_literals_execute() {
    let input = "A = [.1i .5e-2j];";
    let vars = execute_source(input);
    match &vars[0] {
        Value::ComplexTensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 2]);
            assert_eq!(tensor.materialize_f64(), vec![(0.0, 0.1), (0.0, 0.005)]);
        }
        other => panic!("expected complex tensor, got {other:?}"),
    }
}

#[test]
fn imaginary_numeric_suffix_ignores_shadowed_units() {
    let vars = execute_source("i = 7; j = 9; a = 1i; b = 2j; c = 1e3i; d = .5e-2j; e = i; f = j; g = real(2i^2); h = imag(2j');");
    assert!(matches!(&vars[2], Value::Complex(re, im) if *re == 0.0 && *im == 1.0));
    assert!(matches!(&vars[3], Value::Complex(re, im) if *re == 0.0 && *im == 2.0));
    assert!(matches!(&vars[4], Value::Complex(re, im) if *re == 0.0 && *im == 1000.0));
    assert!(matches!(&vars[5], Value::Complex(re, im) if *re == 0.0 && *im == 0.005));
    assert!(matches!(&vars[6], Value::Num(value) if *value == 7.0));
    assert!(matches!(&vars[7], Value::Num(value) if *value == 9.0));
    assert!(matches!(&vars[8], Value::Num(value) if (*value + 4.0).abs() < 1e-12));
    assert!(matches!(&vars[9], Value::Num(value) if *value == -2.0));
}

#[test]
fn matrix_literal_with_leading_dot_entries_executes() {
    let input = "A = [1 .2 .3];";
    let vars = execute_source(input);
    match &vars[0] {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 3]);
            assert_eq!(tensor.materialize_f64(), vec![1.0, 0.2, 0.3]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn elementwise_division_accepts_leading_dot_rhs() {
    let input = "A = [1 2 3]; B = A./.5;";
    let vars = execute_source(input);
    match &vars[1] {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 3]);
            assert_eq!(tensor.materialize_f64(), vec![2.0, 4.0, 6.0]);
        }
        other => panic!("expected tensor, got {other:?}"),
    }
}

#[test]
fn chol_multiassign_reports_failure() {
    let input = "A = [1 2; 2 1]; [R, p] = chol(A);";
    let bytecode = compile_source(input).expect("compile chol multi-assign");
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|instr| matches!(instr, Instr::CallBuiltinMulti(name, 1, 2) if name == "chol")),
        "expected semantic multi-output chol call shape in bytecode"
    );
    let vars = execute_source(input);
    let p: f64 = (&vars[2]).try_into().unwrap();
    assert_eq!(p, 2.0);
    match &vars[1] {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![2, 2]);
        }
        other => panic!("expected chol factor tensor, got {other:?}"),
    }
}

#[test]
fn uint16_cast_is_callable_in_vm() {
    let input = "A = uint16([3.49 -2 70000]);";
    let vars = execute_source(input);
    match &vars[0] {
        Value::Tensor(tensor) => {
            assert_eq!(tensor.shape(), vec![1, 3]);
            assert_eq!(tensor.materialize_f64(), vec![3.0, 0.0, u16::MAX as f64]);
        }
        other => panic!("expected tensor output, got {other:?}"),
    }
}

#[test]
fn atan2_with_rhs_expression_executes_without_stack_underflow() {
    let input = r#"
        Vq_drop = 1.2;
        V_pcc = 2.4;
        Vd_drop = 0.3;
        delta_g0 = atan2(Vq_drop, V_pcc + Vd_drop);
    "#;
    let vars = execute_source(input);
    let delta: f64 = (&vars[3]).try_into().expect("convert delta_g0 to f64");
    assert!((delta - 1.2f64.atan2(2.7)).abs() < 1e-12);
}

#[test]
fn atan2_with_rhs_expression_lowers_to_add_then_builtin_call() {
    let input = "Vq_drop = 1; V_pcc = 2; Vd_drop = 3; delta_g0 = atan2(Vq_drop, V_pcc + Vd_drop);";
    let bytecode = compile_source(input).expect("compile atan2 lowering script");

    let add_index = bytecode
        .instructions
        .iter()
        .position(|instr| matches!(instr, Instr::Add));
    let atan2_index = bytecode
        .instructions
        .iter()
        .position(|instr| matches!(instr, Instr::CallBuiltinMulti(name, 2, 1) if name == "atan2"));

    assert!(
        matches!((add_index, atan2_index), (Some(add), Some(atan2)) if add < atan2),
        "expected Add before atan2 builtin call; got {:?}",
        bytecode.instructions
    );
}

#[test]
fn atan2_explicit_comma_list_argument_path_unpacks_before_call() {
    let input = "C = {1, 2}; x = atan2(C{:});";
    let vars = execute_source(input);
    let x: f64 = (&vars[1]).try_into().expect("convert x to f64");
    assert!((x - 1.0f64.atan2(2.0)).abs() < 1e-12);

    let bytecode = compile_source(input).expect("compile atan2 comma-list script");
    let has_output_list_expansion =
        bytecode
            .instructions
            .iter()
            .enumerate()
            .any(|(position, instr)| {
                matches!(instr, Instr::CallBuiltinExpandMultiOutput(name, specs, out_count)
            if name == "atan2"
                && *out_count == 1
                && specs.len() == 1
                && is_expand_all_cell_contents(&bytecode.instructions[..position], &specs[0], 0))
            });
    assert!(
        has_output_list_expansion,
        "expected explicit CallBuiltinExpandMultiOutput(atan2) expansion in bytecode"
    );
    assert!(
        !bytecode.instructions.iter().any(
            |instr| matches!(instr, Instr::CallBuiltinMulti(name, 2, 1) if name == "atan2")
        ),
        "atan2(C{{:}}) should lower through expand-multi-output call shape, not fixed-arity builtin call"
    );
}

#[test]
fn atan2_compiled_dispatch_gates_integer_extension() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(false);
    let error = execute_source_result("y = atan2(uint64(18446744073709551615), 1);")
        .expect_err("integer atan2 must be gated");
    assert_eq!(
        error.identifier.as_deref(),
        runmat_builtins::ATAN2_INTEGER_INPUT_EXTENSION.error_identifier,
        "integer input must report the canonical compatibility gate: {error}"
    );
}

#[test]
fn atan2_compiled_dispatch_accepts_all_wide_integer_bits_in_extension_mode() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source("y = atan2(uint64(18446744073709551615), 1);");
    let actual: f64 = (&vars[0]).try_into().expect("convert atan2 result");
    let expected = (u64::MAX as f64).atan2(1.0);
    assert_eq!(actual, expected);
}

#[test]
fn audioread_compiled_dispatch_rejects_typed_integer_sample_range_before_io() {
    let error = execute_source_result("y = audioread(\"missing.wav\", uint8([1 2]));")
        .expect_err("typed-integer sample range must reject");
    assert!(
        error
            .message()
            .contains("sample range must be a two-element double vector"),
        "unexpected error: {error}"
    );
}

#[test]
fn fft_output_supports_scalar_and_range_indexing() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        a = Y(1);
        h = Y(1:4);
        n = numel(h);
        ra = real(a);
        ia = imag(a);
    "#;
    let vars = execute_source(input);
    assert!(vars
        .iter()
        .any(|v| matches!(v, Value::Num(n) if (*n - 4.0).abs() < 1e-12)));
    assert!(vars
        .iter()
        .any(|v| matches!(v, Value::Num(n) if (*n - 36.0).abs() < 1e-12)));
    assert!(vars
        .iter()
        .any(|v| matches!(v, Value::Num(n) if n.abs() < 1e-12)));
}

#[test]
fn fft_output_supports_end_arithmetic_range_indexing() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        h = Y(1:end/2);
        ok = (numel(h) == 4);
    "#;
    let bytecode = compile_source(input).expect("compile semantic fft end range script");
    assert!(
        bytecode
            .instructions
            .iter()
            .any(|ins| matches!(ins, Instr::LoadContextualIndexEnd { component: 0 })),
        "expected a contextual end selector in semantic bytecode, got {:?}",
        bytecode.instructions
    );
    let vars = interpret(&bytecode).expect("fft end-range indexing should execute");
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft2_output_supports_two_dimensional_indexing() {
    let input = r#"
        A = [1 2; 3 4];
        F = fft2(A);
        c = F(1,2);
        col = F(:,1);
        n = numel(col);
    "#;
    let vars = execute_source(input);
    assert!(vars
        .iter()
        .any(|v| matches!(v, Value::Num(n) if (*n - 2.0).abs() < 1e-12)));
}

#[test]
fn fft_output_accepts_gpu_backed_range_selector() {
    let input = r#"
        fs = 1000;
        t = (0:fs-1)'/fs;
        x = 0.8*sin(2*pi*120*t) + 0.35*sin(2*pi*260*t);
        N = 2^nextpow2(length(x));
        X = fft(x, N);
        k = floor(N/2) + 1;
        Y = X(1:k);
        ok = (numel(Y) == 513);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft_output_supports_scalar_end_div_indexing() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        a = Y(end/2);
        ok = (abs(real(a) + 4) < 1e-12) && (imag(a) > 1.6) && (imag(a) < 1.7);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn scalar_end_div_indexing_rejects_fractional_result() {
    let input = r#"
        x = [10 20 30 40 50];
        y = x(end/2);
    "#;
    let bytecode = compile_source(input).expect("compile semantic end-div script");
    let err = interpret(&bytecode).expect_err("fractional end/2 scalar index must fail");
    assert_eq!(
        err.identifier(),
        Some("RunMat:UnsupportedIndexType"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn fft_output_supports_complex_range_assignment_with_end_div() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        Y(1:end/2) = 1 + 2i;
        a = Y(1);
        b = Y(4);
        ok = (real(a) == 1) && (imag(a) == 2) && (real(b) == 1) && (imag(b) == 2);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fftshift_accepts_abs_of_fft2_complex_output() {
    let input = r#"
        A = [1 2; 3 4];
        M = abs(fft2(A));
        C = fftshift(M);
        out = [numel(M), size(M, 1), size(M, 2), numel(C), size(C, 1), size(C, 2)];
    "#;
    let vars = execute_source(input);
    let m = match &vars[1] {
        Value::Tensor(tensor) => tensor,
        other => panic!("abs(fft2(A)) should produce a real tensor, got {other:?}"),
    };
    assert_eq!(m.shape(), vec![2, 2]);
    assert_eq!(m.materialize_f64(), vec![10.0, 4.0, 2.0, 0.0]);

    let out = vars
        .iter()
        .find_map(|value| match value {
            Value::Tensor(tensor) if tensor.shape() == vec![1, 6] => Some(tensor),
            _ => None,
        })
        .expect("expected shape summary tensor");
    assert_eq!(out.materialize_f64(), vec![4.0, 2.0, 2.0, 4.0, 2.0, 2.0]);
}

#[test]
fn fft2_output_supports_complex_multidim_end_ranges() {
    let input = r#"
        A = [1 2; 3 4];
        F = fft2(A);
        S = F(1:end/2, 1:end);
        ok = (numel(S) == 2);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft_end_arithmetic_supports_general_scalar_and_range_forms() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        a = Y(end*1 - 3 + 2/2);
        h = Y(2:(end*1 - 1/2));
        ok = (abs(real(a) + 4) < 1e-12) && (numel(h) == 6);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft_end_arithmetic_out_of_bounds_raises_error() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        z = Y(end + 1);
    "#;
    let bytecode = compile_source(input).expect("compile semantic end arithmetic oob script");
    let err = interpret(&bytecode).expect_err("end+1 should be out-of-bounds");
    assert_eq!(
        err.identifier(),
        Some("RunMat:IndexOutOfBounds"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn scalar_slice_with_nonnumeric_selector_errors() {
    let input = r#"
        x = 42;
        idx = "a";
        y = x(idx);
    "#;
    let bytecode = compile_source(input).expect("compile semantic scalar slice script");
    let err = interpret(&bytecode).expect_err("scalar slice with nonnumeric selector must error");
    assert_eq!(
        err.identifier(),
        Some("RunMat:UnsupportedIndexType"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn primitive_scalar_slices_use_shared_index_plan() {
    let source = "x = 7; column = x(:); one = x(:,1,1); repeated = x([1 1],1); empty = x([],1); \
                  assert(column == 7); assert(one == 7); \
                  assert(isequal(repeated, [7;7])); assert(isempty(empty));";
    let bytecode = compile_source(source).expect("compile scalar slice plans");
    interpret(&bytecode).expect("singleton, repeated, and empty selections execute");

    let out_of_bounds = compile_source("x = 7; y = x(:,2);").expect("compile scalar bounds check");
    let error = interpret(&out_of_bounds).expect_err("second scalar column is out of bounds");
    assert_eq!(error.identifier(), Some("RunMat:IndexOutOfBounds"));
}

#[test]
fn string_slice_assignment_on_scalar_string_reports_slice_non_tensor() {
    let input = r#"
        x = "abc";
        x(1:1) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic string slice assign");
    let err = interpret(&bytecode).expect_err("string scalar slice assignment must error");
    assert_eq!(
        err.identifier(),
        Some("RunMat:SliceNonTensor"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn numeric_linear_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 2];
        x([1 2]) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic numeric linear slice assign");
    let err =
        interpret(&bytecode).expect_err("numeric linear slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn numeric_nd_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 2; 3 4];
        x(:, 1) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic numeric nd slice assign");
    let err = interpret(&bytecode).expect_err("numeric nd slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn complex_linear_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 + 2i, 3 + 4i];
        x([1 2]) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic complex linear slice assign");
    let err =
        interpret(&bytecode).expect_err("complex linear slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn complex_nd_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 + 2i, 3 + 4i; 5 + 6i, 7 + 8i];
        x(:, 1) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic complex nd slice assign");
    let err = interpret(&bytecode).expect_err("complex nd slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn string_linear_slice_assignment_with_numeric_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = ["a", "b"];
        x(1) = 1;
    "#;
    let bytecode = compile_source(input).expect("compile semantic string linear slice assign");
    let err =
        interpret(&bytecode).expect_err("string linear slice assignment must reject numeric rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn string_nd_slice_assignment_with_numeric_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = ["a", "b"; "c", "d"];
        x(:, 1) = 1;
    "#;
    let bytecode = compile_source(input).expect("compile semantic string nd slice assign");
    let err = interpret(&bytecode).expect_err("string nd slice assignment must reject numeric rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn logical_linear_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 0] > 0;
        x([1 2]) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic logical linear slice assign");
    let err =
        interpret(&bytecode).expect_err("logical linear slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn logical_nd_slice_assignment_with_string_rhs_reports_invalid_rhs_identifier() {
    let input = r#"
        x = [1 0; 0 1] > 0;
        x(:, 1) = "z";
    "#;
    let bytecode = compile_source(input).expect("compile semantic logical nd slice assign");
    let err = interpret(&bytecode).expect_err("logical nd slice assignment must reject string rhs");
    assert_eq!(
        err.identifier(),
        Some("RunMat:InvalidSliceAssignmentRhs"),
        "unexpected identifier: {:?} ({err:?})",
        err.identifier()
    );
}

#[test]
fn logical_slice_assignment_executes_and_coerces_numeric_rhs() {
    let input = r#"
        x = [1 0] > 0;
        x([2]) = 2;
        s = sum(x);
    "#;
    let vars = execute_source(input);
    assert!(vars
        .iter()
        .any(|v| matches!(v, runmat_value::Value::Num(n) if (*n - 2.0).abs() < 1e-9)));
}

#[test]
fn fft_complex_assignment_covers_scalar_slice_and_multidim_broadcast() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        Y(1) = 3 + 4i;
        Y(1:end/2) = 1 + 2i;
        A = [1 2; 3 4];
        F = fft2(A);
        F(:, 1) = 9 + 10i;
        ok = (real(Y(1)) == 1) && (imag(Y(1)) == 2) && (real(F(2,1)) == 9) && (imag(F(2,1)) == 10);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn object_range_end_assignment_accepts_rich_end_expression_payload() {
    let input = r#"
        __register_test_classes();
        o = new_object('OverIdx');
        o(1:(end*1 - 1/2)) = 7;
        r = o(1);
        ok = (r == 99);
    "#;
    let bytecode = compile_source(input).expect("compile object end-range assignment");
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::LoadContextualIndexEnd { component: 0 })));
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::StoreSlice(1, ..))));
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn runtime_variable_range_bound_slice_uses_live_value() {
    let input = r#"
        a = single(zeros(1, 9));
        n = 0;
        for i = 1:6
            n = n + 1;
            a(n) = single(i) / single(10);
        end
        a = a(1:n);
        ok = (numel(a) == 6) && (min(a) < 0.100001) && (max(a) > 0.599999);
    "#;
    let bytecode = compile_source(input).expect("compile runtime range-bound slice");
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::IndexSlice(1, ..))));
    let vars = interpret(&bytecode).expect("execute runtime range-bound slice");
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected slice/min/max check to pass, got {vars:?}"
    );
}

#[test]
fn runtime_call_range_bound_slice_uses_live_value_when_static_analysis_is_unavailable() {
    let input = r#"
        a = single([10 20 30 40]);
        n = numel(a);
        b = a(1:n);
        ok = (numel(b) == 4) && (b(4) == 40);
    "#;
    let bytecode = compile_source(input).expect("compile call-derived range-bound slice");
    assert!(bytecode
        .instructions
        .iter()
        .any(|instr| matches!(instr, Instr::IndexSlice(1, ..))));
    let vars = interpret(&bytecode).expect("execute call-derived range-bound slice");
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected call-derived slice check to pass, got {vars:?}"
    );
}

#[test]
fn object_range_end_indexing_accepts_mixed_string_selector_payload() {
    let input = r#"
        __register_test_classes();
        o = new_object('OverIdx');
        r = o(1:(end*1 - 1/2), "key");
        ok = (r == 99);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn object_range_end_assignment_accepts_mixed_string_selector_payload() {
    let input = r#"
        __register_test_classes();
        o = new_object('OverIdx');
        o(1:(end*1 - 1/2), "key") = 7;
        r = o.last;
        ok = (r == 7);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft_end_arithmetic_supports_pow_round_floor_fix_and_leftdiv() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        Y = fft(x);
        a = Y(round(end^1 / 2));
        b = Y(floor(end ./ 2));
        c = Y(fix(2 \ end));
        ok = (abs(real(a) - real(b)) < 1e-12) && (abs(real(c) - real(Y(2))) < 1e-12);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fft_end_arithmetic_supports_variable_offsets() {
    let input = r#"
        x = [1 2 3 4 5 6 7 8];
        k = 2;
        Y = fft(x);
        a = Y(end - k);
        h = Y(1:(end - k));
        ok = (abs(real(a) + 4) < 1e-12) && (numel(h) == 6);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn end_expression_supports_builtin_calls_in_index_context() {
    let input = r#"
        x = [10 20 30 40 50 60 70 80];
        a = x(abs(end-3));
        b = x(max(end-6, 2));
        ok = (a == 50) && (b == 20);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn end_expression_supports_user_function_calls_in_index_context() {
    let input = r#"
        function y = pick(n)
            y = n;
        end
        x = [10 20 30 40 50 60 70 80];
        a = x(pick(end-3));
        ok = (a == 50);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}

#[test]
fn fftn_and_ifftn_execute_with_size_vector_and_indexing() {
    let input = r#"
        A = reshape(1:8, [2 2 2]);
        F = fftn(A, [2 2 2]);
        s = F(1:end/2);
        B = ifftn(F, [2 2 2]);
        ok = (numel(s) == 4) && (round(real(B(1))) == 1);
    "#;
    let vars = execute_source(input);
    assert!(
        vars.iter().any(|v| {
            matches!(v, Value::Bool(true)) || matches!(v, Value::Num(n) if (*n - 1.0).abs() < 1e-12)
        }),
        "expected true/equivalent marker in vars, got {vars:?}"
    );
}
