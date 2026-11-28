#![cfg(target_arch = "wasm32")]

//! Browser coverage for the 0.7.3 numerics, statistics and finance family:
//! every portable catalog example of each closed API runs in the wasm runtime,
//! plus the call forms, classes and error identifiers the examples do not
//! exercise.

use runmat_builtins::{
    builtin_catalog_entry_by_name, BuiltinExampleFixture, BuiltinExampleHarness,
    BuiltinExampleVerification,
};
use serde::Deserialize;
use wasm_bindgen::JsValue;
use wasm_bindgen_test::wasm_bindgen_test;

#[path = "support/symptom_regressions_shared.rs"]
#[allow(dead_code)]
mod shared;

wasm_bindgen_test::wasm_bindgen_test_configure!(run_in_browser);

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
struct ExecPayload {
    error: Option<ExecError>,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase")]
#[allow(dead_code)] // read through Debug in assertion messages
struct ExecError {
    message: String,
    identifier: Option<String>,
}

fn init_options() -> JsValue {
    let options = js_sys::Object::new();
    js_sys::Reflect::set(&options, &JsValue::from_str("enableGpu"), &JsValue::FALSE)
        .expect("disable browser GPU for portable examples");
    js_sys::Reflect::set(
        &options,
        &JsValue::from_str("telemetryConsent"),
        &JsValue::FALSE,
    )
    .expect("disable telemetry for browser qualification");
    // The browser app always installs a filesystem provider; class-method
    // resolution for object operands (such as half) consults it.
    js_sys::Reflect::set(&options, &"fsProvider".into(), &shared::test_fs_provider())
        .expect("install the browser test filesystem");
    options.into()
}

fn text_request(name: &str, text: &str) -> JsValue {
    let source = js_sys::Object::new();
    for (key, value) in [("kind", "text"), ("name", name), ("text", text)] {
        js_sys::Reflect::set(&source, &JsValue::from_str(key), &JsValue::from_str(value))
            .expect("set source field");
    }
    let request = js_sys::Object::new();
    js_sys::Reflect::set(&request, &JsValue::from_str("source"), source.as_ref())
        .expect("set source request");
    request.into()
}

async fn execute(runtime: &runmat_wasm::RunMatWasm, name: &str, program: &str) -> ExecPayload {
    serde_wasm_bindgen::from_value(
        runtime
            .execute_request_js(text_request(name, program))
            .await
            .expect("execute browser program"),
    )
    .expect("decode browser execution payload")
}

const FAMILY: &[&str] = &[
    "cast",
    "dist",
    "fit",
    "fixed.interp1",
    "fixed.interp2",
    "fixed.interp3",
    "fixed.interpn",
    "fma",
    "half",
    "hess",
    "isapprox",
    "lime",
    "mle",
    "nearest",
    "Portfolio",
    "storedInteger",
    "tstat",
];

#[wasm_bindgen_test(async)]
async fn portable_numerics_family_catalog_examples_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    for name in FAMILY {
        let entry = builtin_catalog_entry_by_name(name)
            .unwrap_or_else(|| panic!("{name} has a catalog entry"));
        let mut ran = 0usize;
        for example in entry.documentation.examples {
            if !matches!(
                example.harness,
                BuiltinExampleHarness::Portable | BuiltinExampleHarness::Browser
            ) || example.fixture != BuiltinExampleFixture::None
            {
                continue;
            }
            let file = format!("{}_{}.m", name, example.id.replace(['-', '.'], "_"));
            let program = match example.verification {
                BuiltinExampleVerification::Succeeds => example.program.to_string(),
                BuiltinExampleVerification::Assertions { source } => {
                    format!("{}\n{}\n", example.program, source)
                }
                _ => continue,
            };
            let payload = execute(&runtime, &file, &program).await;
            assert!(
                payload.error.is_none(),
                "{name} example {} failed: {:?}",
                example.id,
                payload.error
            );
            ran += 1;
        }
        assert!(
            ran > 0,
            "{name} has no portable example to run in the browser"
        );
    }
}

const ERROR_CHECK: &str = "function expectError(f, id)\n\
    threw = false;\n\
    try\n\
        f();\n\
    catch err\n\
        threw = strcmp(err.identifier, id);\n\
    end\n\
    assert(threw, id);\n\
end\n";

#[wasm_bindgen_test(async)]
async fn numerics_family_forms_classes_and_errors_execute_in_browser() {
    let runtime = runmat_wasm::init_runmat(init_options())
        .await
        .expect("initialize browser runtime without GPU");
    let programs: &[(&str, &str)] = &[
        (
            "dist_forms.m",
            "W = [0 0; 3 4];\n\
             P = [0 3 0; 0 4 4];\n\
             Z = dist(W, P);\n\
             assert(isequal(Z, [0 5 4; 5 0 3]));\n\
             assert(isequal(dist(P), [0 5 4; 5 0 3; 4 3 0]));\n\
             assert(isequal(dist('size', 3, 2, struct()), [3 2]));\n\
             dw = dist('dw', W, P, Z, struct());\n\
             assert(iscell(dw) && isequal(size(dw), [1 3]));\n\
             assert(isequal(dw{1}, [0 0; 0.6 0.8]) && isequal(dw{2}, [-0.6 -0.8; 0 0]));\n\
             assert(isa(dist(single(W), P), 'single'));\n\
             expectError(@() dist('dw', W, P, Z(:, 1:2), struct()), 'RunMat:dist:InvalidInput');\n\
             expectError(@() dist('name'), 'RunMat:dist:UnsupportedForm');\n\
             expectError(@() dist(int8(W), P), 'RunMat:dist:InvalidInput');\n",
        ),
        (
            "hess_forms.m",
            "A = [-149 -50 -154; 537 180 546; -27 -9 -25];\n\
             [P, H] = hess(A);\n\
             assert(norm(P*H*P' - A) < 1e-9 && H(3,1) == 0);\n\
             B = [1 2 3; 1 4 5; 1 1 6];\n\
             [AA, BB, Q, Z] = hess(A, B);\n\
             assert(norm(Q*A*Z - AA) < 1e-8 && norm(Q*B*Z - BB) < 1e-8);\n\
             [AAm, BBm] = hess(single(A), B);\n\
             assert(isa(AAm, 'single') && isa(BBm, 'single'));\n\
             Hs = hess(sparse(A));\n\
             assert(~issparse(Hs) && norm(Hs - hess(A)) < 1e-12);\n\
             expectError(@() hess(int8(A)), 'RunMat:hess:InvalidInput');\n\
             expectError(@() hess([1 NaN; 2 3]), 'RunMat:hess:Numerical');\n",
        ),
        (
            "isapprox_forms.m",
            "assert(isapprox(sin(3/4*pi), 1/sqrt(2)));\n\
             assert(isequal(isapprox([1 2 3.1 NaN], [0.99 2.01 3.15 NaN], AbsoluteTolerance=0.02), [true true false false]));\n\
             assert(isequal(isapprox([1; 2], [1, 2 + 1e-12], \"tight\"), [true false; false true]));\n\
             assert(isapprox(single(0), single(4e-7)) && ~isapprox(0, 4e-7));\n\
             assert(isapprox(Inf, Inf) && ~isapprox(Inf, -Inf));\n\
             assert(isequal(isapprox(sparse([0 2]), [0 3]), [true false]));\n\
             expectError(@() isapprox(1, 1, \"tight\", 'AbsoluteTolerance', 1), 'RunMat:isapprox:InvalidArgument');\n\
             expectError(@() isapprox(1, 1, 'RelativeTolerance', 1), 'RunMat:isapprox:InvalidArgument');\n\
             expectError(@() isapprox(int8(1), complex(1, 1)), 'RunMat:isapprox:InvalidArgument');\n",
        ),
        (
            "nearest_forms.m",
            "G = graph([1 1 2 3 1], [2 3 4 4 1], [2 5 1 1 7]);\n\
             [ids, d] = nearest(G, 1, 3);\n\
             assert(isequal(ids, [2;4]) && isequal(d, [2;3]));\n\
             assert(isequal(nearest(G, 1, 1, 'Method', 'unweighted'), [2;3]));\n\
             assert(isequal(size(nearest(G, 1, 0)), [0 1]));\n\
             H = digraph([1 2 4], [2 3 3], [1 1 1], {'a', 'b', 'c', 'x'});\n\
             [inn, din] = nearest(H, \"c\", Inf, 'Direction', 'incoming');\n\
             assert(isequal(inn, {'b'; 'x'; 'a'}) && isequal(din, [1;1;2]));\n\
             M = digraph([1 1 2], [2 3 3], [4 1 -2]);\n\
             [mi, md] = nearest(M, 1, Inf);\n\
             assert(isequal(mi, [3;2]) && isequal(md, [1;4]));\n\
             expectError(@() nearest(G, 1, 2, 'Direction', 'incoming'), 'RunMat:graph:InvalidArgument');\n\
             expectError(@() nearest(M, 1, 2, 'Method', 'positive'), 'RunMat:graph:InvalidArgument');\n",
        ),
        (
            "qz_mixed_class.m",
            "[AA, BB, Q, Z] = qz(single([1 2; 3 4]), [2 0; 1 3]);\n\
             assert(isa(AA, 'single') && isa(BB, 'single') && isa(Q, 'single') && isa(Z, 'single'));\n\
             [AA, BB] = qz([1 2; 3 4], [2 0; 1 3]);\n\
             assert(isa(AA, 'double'));\n",
        ),
        (
            "cast_forms.m",
            "assert(isequal(cast(int8([-5 5]), 'uint8'), uint8([0 5])));\n\
             assert(isequal(cast([1.5 -2.5 300], \"int8\"), int8([2 -3 127])));\n\
             z = cast(complex(3, 0), 'int16');\n\
             assert(isa(z, 'int16') && ~isreal(z));\n\
             b = cast(int32([-3 5]), like=1 + 2i);\n\
             assert(isa(b, 'double') && ~isreal(b));\n\
             b = cast(zeros(2, 3, 'uint32'), 'like', sparse(eye(2)));\n\
             assert(issparse(b) && isequal(size(b), [2 3]));\n\
             assert(isa(cast([1 2], 'half'), 'half') && ischar(cast(65, 'like', 'a')));\n\
             expectError(@() cast(1, 'Int8'), 'RunMat:cast:UnsupportedClass');\n\
             expectError(@() cast(\"1\", 'double'), 'RunMat:cast:InvalidInput');\n\
             expectError(@() cast(1, 'like', {1}), 'RunMat:cast:InvalidPrototype');\n",
        ),
        (
            "half_forms.m",
            "e = half.empty(2, 0, 3);\n\
             assert(isa(e, 'half') && isequal(size(e), [2 0 3]) && isequal(size(half.empty), [0 0]));\n\
             assert(isa(half([1 2.5]), 'half') && isequal(double(half(2.5)), 2.5));\n\
             r = half(1) + half(2);\n\
             assert(isa(r, 'half') && double(r) == 3);\n\
             r = half([1.5 3]) .* 2 - 1;\n\
             assert(isa(r, 'half') && isequal(double(r), [2 5]));\n\
             r = half(1) ./ half(3);\n\
             assert(double(r) == double(half(1/3)));\n\
             z = half(5 + 5i) ./ half(3 - 1i);\n\
             assert(isequal(double(z), 1 + 2i));\n\
             h = half([1.5 -2; 3 0.25]);\n\
             assert(isa(h * h, 'half') && isequal(double(h * h), [-3.75 -3.5; 5.25 -5.9375]));\n\
             assert(isequal(double(h / h), eye(2)) && isequal(double(h \\ h), eye(2)));\n\
             assert(isequal(double(h .^ 2), [2.25 4; 9 0.0625]) && isa(h ^ 2, 'half'));\n\
             assert(double(exp(half(1))) == double(half(exp(1))) && isa(round(h), 'half'));\n\
             assert(double(log(half(-1))) == double(half(pi * 1i)));\n\
             assert(isa(sum(h), 'half') && isequal(double(sum(h)), [4.5 -1.75]) && isa(sum(h, 'double'), 'double'));\n\
             assert(isequal(double(prod(h)), [4.5 -0.5]) && isequal(double(mean(h)), [2.25 -0.875]));\n\
             [m, i] = max(h);\n\
             assert(isa(m, 'half') && isequal(double(m), [3 0.25]) && isequal(i, [2 2]));\n\
             [v, k] = sort(half([1.5 3 -2 0.25]));\n\
             assert(isequal(double(v), [-2 0.25 1.5 3]) && isequal(k, [3 4 1 2]));\n\
             assert(isequal(h < 1, [false true; false true]) && isequal(h == half(3), [false false; true false]));\n\
             assert(typecast(half(1), 'uint16') == uint16(15360) && double(typecast(uint16(15360), 'half')) == 1);\n\
             expectError(@() h * true, 'RunMat:mtimes:InvalidInput');\n",
        ),
        (
            "half_concatenation.m",
            "h1 = half(1.5); h2 = half(-2);\n\
             r = [h1 h2];\n\
             assert(isa(r, 'half') && isequal(double(r), [1.5 -2]));\n\
             m = [h1 0.1; 2 h2];\n\
             assert(isa(m, 'half') && isequal(double(m), [1.5 double(half(0.1)); 2 -2]));\n\
             assert(isa(vertcat(h1, 3), 'half') && isa(cat(3, half(1), 2), 'half') && isa([half(1) int8(2)], 'int8'));\n\
             assert(isequal(double(conv(half([1 2 3]), half([1 1]))), [1 3 5 3]));\n\
             f = fft(half([1 2 3 4]));\n\
             assert(isa(f, 'half') && isequal(double(f), double(half(fft([1 2 3 4])))));\n\
             assert(isa(chol(half([4 2; 2 3])), 'half'));\n\
             s = half(0):0.25:1;\n\
             assert(isa(s, 'half') && isequal(double(s), 0:0.25:1));\n",
        ),
        (
            "catch_in_loops.m",
            "n = 0;\n\
             try\n\
               for k = 1:400\n\
                 try\n\
                   error('a:b', 'x %d', k);\n\
                 catch e\n\
                   n = n + 1;\n\
                   if k == 300\n\
                     error('c:d', 'stop');\n\
                   end\n\
                 end\n\
               end\n\
               n = -1;\n\
             catch outer\n\
               assert(strcmp(outer.identifier, 'c:d'));\n\
             end\n\
             assert(n == 300);\n\
             k = 0; n = 0;\n\
             try\n\
               while k < 50\n\
                 k = k + 1;\n\
                 try, error('a:b', 'x'); catch e, n = n + 1; if k == 20, rethrow(e); end, end\n\
               end\n\
             catch outer\n\
               assert(strcmp(outer.identifier, 'a:b'));\n\
             end\n\
             assert(n == 20 && k == 20);\n\
             t = 0; for k = 1:3, try, error('a:b', 'x'); end, t = t + 1; end\n\
             assert(t == 3);\n",
        ),
        (
            "mle_censored_custom.m",
            "x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];\n\
             c = [0 0 1 0 0 1 0 0 0 0 1 0 0 0 0];\n\
             p = mle(x, Distribution=\"exponential\", Censoring=c);\n\
             assert(abs(p - sum(x) / sum(1 - c)) < 1e-6 * p);\n\
             [q, ci] = mle(x, Censoring=c);\n\
             assert(all(ci(1, :) < q & q < ci(2, :)));\n\
             assert(numel(mle(x, TruncationBounds=[0 5])) == 2);\n\
             d = [x' x']; d(3, :) = [2 2.6]; d(6, :) = [3 Inf];\n\
             assert(numel(mle(d, Distribution=\"weibull\")) == 2);\n\
             pdf = @(t, l) l * exp(-l * t); cdf = @(t, l) 1 - exp(-l * t);\n\
             assert(abs(mle(x, pdf=pdf, cdf=cdf, Start=1, Censoring=c) - sum(1 - c) / sum(x)) < 1e-3);\n\
             nl = @(params, data, cens, freq) -sum(freq .* (log(params(1)) - params(1) * data));\n\
             assert(abs(mle(x, nloglf=nl, Start=1) - 1 / mean(x)) < 1e-3);\n\
             assert(isa(mle(single(x)), 'single'));\n\
             expectError(@() mle(x, pdf=pdf), 'RunMat:mle:InvalidArgument');\n",
        ),
        (
            "mle_closed_form.m",
            "[p, ci] = mle([3 5], 'Distribution', 'binomial', 'NTrials', 10);\n\
             assert(abs(p - 0.4) < 1e-15 && ci(1) < p && p < ci(2));\n\
             [ab, ci] = mle([2 4 3], Distribution=\"Uniform\");\n\
             assert(isequal(ab, [2 4]) && isequal(size(ci), [2 2]));\n\
             assert(abs(mle([1 2 2], Distribution=\"Rayleigh\") - sqrt(1.5)) < 1e-15);\n\
             assert(mle([3 7 2], Distribution=\"unid\") == 7);\n\
             expectError(@() mle([0 2], Distribution=\"Bernoulli\"), 'RunMat:mle:InvalidArgument');\n",
        ),
        (
            "mle_optimized.m",
            "y = [-2.1 0.3 1.2 -0.4 0.8 5.5 -0.2 0.1 1.7 -1.3 0.6 -3.9 0.4 0.9 -0.7];\n\
             x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];\n\
             [p, ci] = mle(y, Distribution=\"Logistic\");\n\
             nll = @(q) -sum(-abs((y - q(1)) / q(2)) - 2 * log(1 + exp(-abs((y - q(1)) / q(2)))) - log(q(2)));\n\
             assert(all(ci(1, :) < p & p < ci(2, :)));\n\
             assert(nll(p) <= nll(p + [1e-3 0]) && nll(p) <= nll(p - [1e-3 0]) && nll(p) <= nll(p .* [1 1.001]));\n\
             assert(numel(mle(x, Distribution=\"gev\")) == 3 && numel(mle(x, Distribution=\"Burr\")) == 3);\n\
             assert(numel(mle([0 1 2 3 1 0 5 2], Distribution=\"nbin\")) == 2);\n\
             assert(numel(mle(x + 1, Distribution=\"gp\", Theta=0.5)) == 2);\n\
             expectError(@() mle([0.5 1.5], Distribution=\"Beta\"), 'RunMat:mle:InvalidArgument');\n",
        ),
        (
            "fma_stored_integer.m",
            "x = fma(half(10), half(10), half(2));\n\
             assert(isa(x, 'half') && double(x) == 102);\n\
             assert(fma(1 + 2^-30, 1 - 2^-30, -1) == -2^-60);\n\
             s = fma(single([1; 2]), [10 20], 0.5);\n\
             assert(isa(s, 'single') && isequal(s, single([10.5 20.5; 20.5 40.5])));\n\
             expectError(@() fma(int8(1), 2, 3), 'RunMat:fma:InvalidInput');\n\
             expectError(@() fma([1 2], [1 2 3], 0), 'RunMat:fma:SizeMismatch');\n\
             y = storedInteger(half([1 -2 0.5 Inf]));\n\
             assert(isa(y, 'uint16') && isequal(y, uint16([15360 49152 14336 31744])));\n\
             assert(isequal(storedInteger(int16([-300 7])), int16([-300 7])));\n\
             expectError(@() storedInteger(1.5), 'RunMat:storedInteger:InvalidInput');\n",
        ),
        (
            "fixed_interp_tables.m",
            "x = [0 1 2 3]; v = [0 10 15 17];\n\
             assert(isequal(fixed.interp1(x, v, [0.5 2.5 4], \"linear\", 100), [5 16 17]));\n\
             assert(isequal(fixed.interp1(x, [v' 2*v'], [0.5 1.5]), [5 10; 12.5 25]));\n\
             h = fixed.interp1(half(x), half(v), half([0.5 9]), 'linear', half(100));\n\
             assert(isa(h, 'half') && isequal(double(h), [5 17]));\n\
             [X, Y] = meshgrid(1:3, 1:2); W = 10 * Y + X;\n\
             assert(isequal(fixed.interp2(X, Y, W, [1.5 2.5], [1 1.5]), [11.5 17.5]));\n\
             assert(isequal(fixed.interp2(single(W), single([1 3]), single([1; 2]), 'nearest'), single([11 13; 21 23])));\n\
             [X3, Y3, Z3] = meshgrid(1:3, 1:2, 1:2);\n\
             assert(isequal(fixed.interp3(100 * Z3 + 10 * Y3 + X3, [1 3], [1 2], [2 1]), [211 123]));\n\
             assert(isequal(fixed.interpn([0 2; 4 6]), [0 1 2; 2 3 4; 4 5 6]));\n\
             assert(isequal(fixed.interpn(1:2, 1:3, cat(3, W, -W), 1.5, 2.5), cat(3, 17.5, -17.5)));\n\
             expectError(@() fixed.interp1(x, single(v), 1), 'RunMat:fixed.interp1:ClassMismatch');\n\
             expectError(@() fixed.interp2(W, 1, 1, 'next'), 'RunMat:fixed.interp2:InvalidMethod');\n",
        ),
        (
            "lime_forms.m",
            "rng('default');\n\
             X = randn(200, 3); f = @(X) 3*X(:,1) - 2*X(:,2) + 0.1*X(:,3);\n\
             r = lime(f, X, 'Type', 'regression', 'NumSyntheticData', 1000);\n\
             r = fit(r, [0.5 -0.5 0], 2, 'Distance', 'seuclidean');\n\
             assert(isequal(r.ImportantPredictors, [1; 2]) && all(abs(r.SimpleModel.Beta - [3; -2]) < 0.1));\n\
             l = lime(f, X, 'Type', 'regression', 'DataLocality', 'local', 'NumNeighbors', 50, 'NumSyntheticData', 400);\n\
             l = fit(l, [0 0 0], 1, 'SimpleModelType', 'tree');\n\
             assert(isa(l.SimpleModel, 'RegressionTree') && l.NumSyntheticData == 400);\n\
             Xc = [randn(80,2) + 1.5; randn(80,2) - 1.5]; Y = [ones(80,1); 2*ones(80,1)];\n\
             c = lime(fitctree(Xc, Y), 'QueryPoint', [1 1], 'NumImportantPredictors', 2, 'NumSyntheticData', 600);\n\
             assert(c.BlackboxFitted == 1 && c.SimpleModelFitted == 1);\n\
             tbl = table(2 + rand(90,1), repmat([\"US\"; \"EU\"; \"JP\"], 30, 1), 'VariableNames', {'Weight', 'Origin'});\n\
             s = lime(@(T) 10*T.Weight + 5*(T.Origin == \"EU\"), tbl, 'Type', 'regression', 'NumSyntheticData', 500);\n\
             s = fit(s, tbl(2,:), 2, 'Distance', 'ofd');\n\
             assert(s.CategoricalPredictors == 2 && istable(s.SyntheticData));\n\
             assert(abs(predict(r.SimpleModel, [0.5 -0.5]) - r.SimpleModelFitted) < 1e-10);\n\
             assert(abs(predict(l.SimpleModel, [0 0 0]) - l.SimpleModelFitted) < 1e-12);\n\
             t = fitctree([repmat([1;2;3], 20, 1), randn(60,1)], repmat([1;2;1], 20, 1), 'CategoricalPredictors', 1);\n\
             assert(isequal(predict(t, [1 0; 2 0; 3 0]), [1; 2; 1]));\n\
             fig = plot(c);\n\
             assert(numel(findobj(gca, 'Type', 'bar')) == 1);\n\
             expectError(@() lime(f, X), 'RunMat:lime:InvalidArgument');\n\
             expectError(@() fit(r, [0 1], 2), 'RunMat:lime:InvalidArgument');\n",
        ),
        (
            "mle_families_stable.m",
            "x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];\n\
             c = [0 0 1 0 0 1 0 0 0 0 1 0 0 0 0];\n\
             lg = @(t, q) -(t - q(1)) / q(2) - log(q(2)) - 2 * log(1 + exp(-(t - q(1)) / q(2)));\n\
             Fl = @(t, q) 1 ./ (1 + exp(-(t - q(1)) / q(2)));\n\
             nll = @(q) -sum((c == 0) .* lg(x, q)) - sum(log(1 - Fl(x(c == 1), q)));\n\
             [p, ci] = mle(x, Distribution=\"logistic\", Censoring=c);\n\
             assert(all(ci(1, :) < p & p < ci(2, :)));\n\
             assert(nll(p) <= nll(p + [1e-3 0]) && nll(p) <= nll(p - [1e-3 0]) && nll(p) <= nll(p .* [1 1.001]));\n\
             assert(numel(mle(x, Distribution=\"rayleigh\", TruncationBounds=[0.2 6])) == 1);\n\
             yg = ((1 - (1:30) / 31).^(-0.2) - 1) / 0.2;\n\
             tg = @(q) sum((1 + 1 / q(1)) * log(1 + q(1) * yg / q(2)) + log(q(2))) + 30 * log(1 - (1 + 6 * q(1) / q(2))^(-1 / q(1)));\n\
             pg = mle(yg, Distribution=\"gp\", TruncationBounds=[0 6]);\n\
             assert(tg(pg) <= tg(pg + [1e-4 0]) && tg(pg) <= tg(pg - [1e-4 0]) && tg(pg) <= tg(pg + [0 1e-4]) && tg(pg) <= tg(pg - [0 1e-4]));\n\
             kk = 0:200; xr = x + 2; lam = @(q) q(1)^2 / (2 * q(2)^2);\n\
             Qm = @(t, q) arrayfun(@(u) sum(exp(-lam(q) + kk * log(lam(q)) - gammaln(kk + 1)) .* cumsum(exp(-u + kk * log(u) - gammaln(kk + 1)))), t.^2 / (2 * q(2)^2));\n\
             assert(abs(Qm(1, [1 1]) - 0.7328798038) < 1e-9);\n\
             pr = mle(xr, Distribution=\"rician\", Censoring=c);\n\
             assert(numel(pr) == 2 && pr(1) > 0 && pr(2) > 0);\n\
             expectError(@() mle(x, Distribution=\"uniform\", Censoring=c), 'RunMat:mle:InvalidArgument');\n\
             expectError(@() mle(x, Distribution=\"burr\", TruncationBounds=[0 9]), 'RunMat:mle:InvalidArgument');\n\
             s = [-2.1 -0.9 -0.4 -0.2 0.0 0.1 0.3 0.4 0.6 0.9 1.3 2.2 4.8 -6.5 0.2 -0.1 0.5 -0.6 1.1 -1.4];\n\
             p = mle(s(1:10), Distribution=\"Stable\", Options=statset(\"MaxIter\", 20, \"MaxFunEvals\", 40));\n\
             assert(isequal(size(p), [1 4]) && p(1) > 0 && p(1) <= 2 && p(3) > 0);\n",
        ),
        (
            "portfolio_forms.m",
            "m = [0.05; 0.1; 0.12; 0.18];\n\
             C = [0.0064 0.00408 0.00192 0; 0.00408 0.0289 0.0204 0.0119; 0.00192 0.0204 0.0576 0.0336; 0 0.0119 0.0336 0.1225];\n\
             p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));\n\
             wq = estimateFrontier(p, 4);\n\
             wl = estimateFrontier(setSolver(p, 'lcprog', 'TieBreak', 'last'), 4);\n\
             assert(max(abs(wq(:) - wl(:))) < 1e-6);\n\
             [a, b] = p.getBounds();\n\
             assert(isequal(a, zeros(4,1)) && isempty(b));\n\
             [risk, ret] = p.estimatePortMoments(wq);\n\
             assert(all(diff(risk) > 0) && all(diff(ret) > 0));\n\
             w2 = estimateFrontierLimits(setMinMaxNumAssets(p, 2, 2), 'min');\n\
             assert(nnz(w2) == 2 && abs(sum(w2) - 1) < 1e-9);\n\
             bad = setGroups(setBounds(p, 0, 0.4), [1 1 0 0], 0.9, 1);\n\
             expectError(@() estimateFrontierLimits(bad, 'min'), 'RunMat:Portfolio:InfeasibleSet');\n\
             expectError(@() estimateFrontierLimits(setSolver(bad, 'lcprog'), 'min'), 'RunMat:Portfolio:InfeasibleSet');\n\
             [x, fval, flag] = linprog([1;1], [], [], [1 1], 3, [0;0], [1;1]);\n\
             assert(flag == -2 && isempty(x));\n\
             [~, ~, flag] = quadprog(2*C, zeros(4,1), [], [], ones(1,4), 1, zeros(4,1), 0.2*ones(4,1));\n\
             assert(flag == -2);\n\
             f = @(w) -(m' * w) / sqrt(w' * C * w);\n\
             [w, ~, ~, ef] = estimateCustomObjectivePortfolio(p, f);\n\
             assert(ef == \"OptimalSolution\" && ef ~= 'NoFeasiblePointFound');\n",
        ),
    ];
    for (name, program) in programs {
        let program = format!("{program}\n{ERROR_CHECK}");
        let payload = execute(&runtime, name, &program).await;
        assert!(
            payload.error.is_none(),
            "{name} failed: {:?}",
            payload.error
        );
    }
}
