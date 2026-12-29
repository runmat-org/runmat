use runmat_value::{LogicalArray, Value};

#[path = "support/mod.rs"]
mod test_helpers;
use test_helpers::execute_source;

/// Run with the program source registered, so `table(A, B)` names its
/// variables from the argument text as a script run does. Same result type
/// as the shared `execute_source` helper.
#[allow(clippy::result_large_err)]
fn execute_source_with_text(
    source: &str,
) -> Result<runmat_runtime::execution::RootedValues, runmat_runtime::RuntimeError> {
    let bytecode = test_helpers::compile_source(source)?;
    test_helpers::interpret_with_program_source(&bytecode, "lime_script.m", source)
}

fn has_num(vars: &[Value], expected: f64) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::Num(value) if (*value - expected).abs() < 1.0e-8))
}

fn has_tensor_shape(vars: &[Value], shape: &[usize]) -> bool {
    vars.iter().any(|value| match value {
        Value::Tensor(tensor) => tensor.shape() == shape,
        _ => false,
    })
}

fn has_tensor_data(vars: &[Value], shape: &[usize], expected: &[f64]) -> bool {
    vars.iter().any(|value| match value {
        Value::Tensor(tensor) => {
            let data = tensor.materialize_f64();
            tensor.shape() == shape
                && data.len() == expected.len()
                && data
                    .iter()
                    .zip(expected)
                    .all(|(actual, expected)| (*actual - *expected).abs() < 1.0e-8)
        }
        _ => false,
    })
}

fn has_bool(vars: &[Value], expected: bool) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::Bool(value) if *value == expected))
}

fn has_string(vars: &[Value], expected: &str) -> bool {
    vars.iter()
        .any(|value| matches!(value, Value::String(value) if value == expected))
}

/// `class` returns a char row vector, as in MATLAB.
fn has_char_row(vars: &[Value], expected: &str) -> bool {
    vars.iter().any(
        |value| matches!(value, Value::CharArray(chars) if chars.row_string().as_deref() == Some(expected)),
    )
}

fn has_logical_shape(vars: &[Value], shape: &[usize]) -> bool {
    vars.iter().any(|value| match value {
        Value::LogicalArray(LogicalArray {
            shape: logical_shape,
            ..
        }) => logical_shape == shape,
        _ => false,
    })
}

fn has_logical_true_at(vars: &[Value], index: usize) -> bool {
    vars.iter().any(|value| match value {
        Value::LogicalArray(LogicalArray { data, .. }) => {
            data.get(index).copied().unwrap_or(0) != 0
        }
        _ => false,
    })
}

fn disable_interactive_plots_for_test() -> runmat_runtime::builtins::plotting::PlotTestLockGuard {
    let guard = runmat_runtime::builtins::plotting::lock_plot_test_context();
    runmat_runtime::builtins::plotting::reset_plot_state();
    guard
}

#[test]
fn legacy_dist_weight_geometry_executes_from_scripts() {
    execute_source(
        r#"
        W = [0 0; 3 4];
        P = [0 3 0; 0 4 4];
        assert(isequal(dist(W,P), [0 5 4; 5 0 3]));
        assert(isequal(dist(P), [0 5 4; 5 0 3; 4 3 0]));
        assert(isequal(dist('size',3,2,struct()), [3 2]));
        Z = dist(W,P);
        dw = dist('dw',W,P,Z,struct());
        assert(iscell(dw) && isequal(size(dw), [1 3]));
        assert(isequal(dw{1}, [0 0; 0.6 0.8]));
        assert(isequal(dw{2}, [-0.6 -0.8; 0 0]));
        assert(isa(dist(single(W),P), 'single'));
        assert(isequal(dist(single(W),P), single([0 5 4; 5 0 3])));
        dws = dist('dw',W,single(P),Z,struct());
        assert(isa(dws{1}, 'single'));
        threw = false;
        try
            dist('dw',W,P,Z(:,1:2),struct());
        catch err
            threw = strcmp(err.identifier, 'RunMat:dist:InvalidInput');
        end
        assert(threw);
        threw = false;
        try
            dist('name');
        catch err
            threw = strcmp(err.identifier, 'RunMat:dist:UnsupportedForm');
        end
        assert(threw);
        "#,
    )
    .expect("legacy dist weight, position and size commands");
}

#[test]
fn lasso_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0 1; 1 1; 2 1; 3 1; 4 1]; y = [1; 3; 5; 7; 9]; [B,FitInfo] = lasso(X, y, 'Lambda', 0, 'Standardize', false); slope = B(1); intercept = FitInfo.Intercept(1);",
    )
    .expect("lasso script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 1.0));
}

#[test]
fn lassoglm_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3; 4; 5]; y = [0; 0; 0; 1; 1; 1]; opts = statset('lassoglm'); [B,FitInfo] = lassoglm(X, y, 'binomial', 'Lambda', [0 0.1], 'CV', 3, 'Options', opts); sz = size(B); rows = sz(1); cols = sz(2); d = FitInfo.Deviance(1); i = FitInfo.Intercept(1); idx = FitInfo.IndexMinDeviance; lp = FitInfo.LambdaMinDeviance; score = (d >= 0) + (idx >= 1) + (lp >= 0);",
    )
    .expect("lassoglm script");
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 3.0));
}

#[test]
fn ridge_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3]; y = [1; 3; 5; 7]; B = ridge(y, X, [0 1], 0); b0 = B(1,1); b1 = B(2,1); shrink = B(2,2);",
    )
    .expect("ridge script");
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 1.5));
}

#[test]
fn fitlm_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3]; y = [1; 3; 5; 7]; mdl = fitlm(X, y); coefs = mdl.Coefficients.Estimate; b0 = coefs(1); b1 = coefs(2); yhat = predict(mdl, [4; 5]); p1 = yhat(1); p2 = yhat(2); r2 = mdl.Rsquared.Ordinary;",
    )
    .expect("fitlm script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 9.0));
    assert!(has_num(&vars, 11.0));
}

#[test]
fn fitdist_surface_executes_from_scripts() {
    let vars = execute_source(
        "pd = fitdist([1; 2; 3], 'Normal'); vals = pd.ParameterValues; mu = vals(1); sigma = vals(2); assert(abs(sigma-1)<1e-12); y = pdf(pd, 2); p = cdf(pd, 2); x = icdf(pd, 0.5); r = random(pd, [2 3]); yn = pdf('Normal', 0, 0, 1); pn = cdf('Poisson', 2, 3); rn = random('Weibull', 2, 3, 2, 2); sz = size(r); rows = sz(1); cols = sz(2);",
    )
    .expect("fitdist script");
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 0.5));
    assert!(has_tensor_shape(&vars, &[2, 3]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, 3.0));
}

#[test]
fn mle_point_estimates_use_the_compiled_fitting_path() {
    execute_source(
        r#"
        p = mle([1;2;3]);
        assert(isequal(size(p), [1 2]) && isa(p, 'double'));
        assert(abs(p(1)-2)<1e-12 && abs(p(2)-sqrt(2/3))<1e-12);
        p = mle([1;3;NaN;6;10], Frequency=[1;3;11;NaN;0]);
        assert(abs(p(1)-2.5)<1e-12 && abs(p(2)-sqrt(0.75))<1e-12);
        p = mle([1 exp(2)], 'Distribution', "Lognormal", 'Alpha', 0.1);
        assert(abs(p(1)-1)<1e-12 && abs(p(2)-1)<1e-12);
        assert(mle([0 2 4], Distribution="Exponential") == 2);
        assert(mle([0;1;5], Distribution="Poisson") == 2);
        assert(mle([0;0], Distribution="Poisson") == 0);
        bad = false;
        try
            mle([0.2;0.5], Distribution="NoSuchFamily");
        catch err
            bad = strcmp(err.identifier, 'RunMat:mle:UnsupportedForm');
        end
        assert(bad);
        bad = false;
        try
            mle([1;2], Frequency=[1;1.5]);
        catch err
            bad = strcmp(err.identifier, 'RunMat:mle:InvalidArgument');
        end
        assert(bad);
        "#,
    )
    .expect("compiled mle fits shared distributions and rejects unsupported forms");
}

#[test]
fn mle_closed_form_families_publish_estimates_and_intervals() {
    execute_source(
        r#"
        [p, ci] = mle([1 0 1 1], Distribution="Bernoulli");
        assert(p == 0.75 && isequal(size(ci), [2 1]) && ci(1) < p && p < ci(2) && ci(2) < 1);
        [p, ci] = mle([3 5], 'Distribution', 'binomial', 'NTrials', 10);
        assert(abs(p - 0.4) < 1e-15 && max(abs(ci - [0.1911901; 0.6394574])) < 1e-6);
        assert(abs(mle([3; 5], Distribution="Binomial", NTrials=[10; 20]) - 8/30) < 1e-15);
        assert(abs(mle([0 1 2 5], Distribution="Geometric") - 1/3) < 1e-15);
        [n, ci] = mle([3 7 2], Distribution="Discrete Uniform", Alpha=0.1);
        assert(n == 7 && isequal(ci, [7; floor(7 / 0.1^(1/3))]));
        assert(mle([3 7 2], Distribution="unid") == 7);
        [ab, ci] = mle([2 4 3], Distribution="Uniform");
        s = 2 / 0.05^(1/3);
        assert(isequal(ab, [2 4]) && max(abs(ci(:) - [4 - s; 2; 4; 2 + s])) < 1e-12);
        [b, ci] = mle([1 2 2], Distribution="Rayleigh");
        assert(abs(b - sqrt(1.5)) < 1e-15 && ci(1) < b && b < ci(2));
        assert(abs(mle([1 3], Distribution="hn") - sqrt(5)) < 1e-14);
        assert(abs(mle([2 4], Distribution="Half Normal", mu=1) - sqrt(5)) < 1e-14);
        [ig, ci] = mle([1 2 4], Distribution="InverseGaussian");
        assert(isequal(size(ig), [1 2]) && isequal(size(ci), [2 2]) && all(ci(1,:) < ig & ig < ci(2,:)));
        p = mle([0 1 1], Distribution="Bernoulli", Frequency=[3 1 0]);
        assert(p == 0.25);
        bad = {@() mle([0 2], Distribution="Bernoulli"), @() mle([1 2], Distribution="Binomial"), ...
               @() mle([3 11], Distribution="Binomial", NTrials=10), @() mle([1.5 2], Distribution="Geometric"), ...
               @() mle([0 2], Distribution="unid"), @() mle([-1 2], Distribution="Rayleigh"), ...
               @() mle([-1 2], Distribution="hn"), @() mle([1 2], NTrials=3), @() mle([0 2], Distribution="InverseGaussian")};
        for k = 1:numel(bad)
            threw = false;
            try
                bad{k}();
            catch err
                threw = strcmp(err.identifier, 'RunMat:mle:InvalidArgument');
            end
            assert(threw, sprintf('case %d', k));
        end
        "#,
    )
    .expect("compiled mle closed-form families");
}

#[test]
fn mle_optimized_families_maximize_the_likelihood_and_publish_wald_intervals() {
    execute_source(
        r#"
        x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];
        y = [-2.1 0.3 1.2 -0.4 0.8 5.5 -0.2 0.1 1.7 -1.3 0.6 -3.9 0.4 0.9 -0.7];
        c = [0 1 2 3 1 0 5 2 4 1 2 7 3 0 1 2];
        b = x / 5;
        i0 = @(v) arrayfun(@(w) trapz(linspace(0, pi, 801), exp(w * cos(linspace(0, pi, 801)))) / pi, v);
        lg = @(z, s) -abs(z) - 2 * log(1 + exp(-abs(z))) - log(s);
        cases = { ...
            'Beta', b, @(p) -sum((p(1) - 1) * log(b) + (p(2) - 1) * log(1 - b) - (gammaln(p(1)) + gammaln(p(2)) - gammaln(p(1) + p(2)))); ...
            'BirnbaumSaunders', x, @(p) -sum(log((sqrt(x / p(1)) + sqrt(p(1) ./ x)) ./ (2 * p(2) * x)) + log(normpdf((sqrt(x / p(1)) - sqrt(p(1) ./ x)) / p(2)))); ...
            'Burr', x, @(p) -sum(log(p(3) * p(2) / p(1)) + (p(2) - 1) * log(x / p(1)) - (p(3) + 1) * log(1 + (x / p(1)).^p(2))); ...
            'ExtremeValue', y, @(p) -sum((y - p(1)) / p(2) - exp((y - p(1)) / p(2)) - log(p(2))); ...
            'GeneralizedExtremeValue', x, @(p) -sum(-log(p(2)) - (1 + 1 / p(1)) * log(1 + p(1) * (x - p(3)) / p(2)) - (1 + p(1) * (x - p(3)) / p(2)).^(-1 / p(1))); ...
            'Logistic', y, @(p) -sum(lg((y - p(1)) / p(2), p(2))); ...
            'LogLogistic', x, @(p) -sum(lg((log(x) - p(1)) / p(2), p(2)) - log(x)); ...
            'Nakagami', x, @(p) -sum(log(2) + p(1) * log(p(1) / p(2)) - gammaln(p(1)) + (2 * p(1) - 1) * log(x) - p(1) * x.^2 / p(2)); ...
            'NegativeBinomial', c, @(p) -sum(gammaln(c + p(1)) - gammaln(p(1)) - gammaln(c + 1) + p(1) * log(p(2)) + c * log(1 - p(2))); ...
            'Rician', x + 2, @(p) -sum(log((x + 2) / p(2)^2) - ((x + 2).^2 + p(1)^2) / (2 * p(2)^2) + log(i0((x + 2) * p(1) / p(2)^2))); ...
            'tLocationScale', y, @(p) -sum(gammaln((p(3) + 1) / 2) - gammaln(p(3) / 2) - 0.5 * log(p(3) * pi) - log(p(2)) - (p(3) + 1) / 2 * log(1 + ((y - p(1)) / p(2)).^2 / p(3)))};
        for k = 1:size(cases, 1)
            name = cases{k, 1}; data = cases{k, 2}; nll = cases{k, 3};
            [p, ci] = mle(data, 'Distribution', name);
            assert(isequal(size(ci), [2 numel(p)]), name);
            assert(all(ci(1, :) <= p & p < ci(2, :)), name);
            f = nll(p);
            assert(isfinite(f), name);
            for j = 1:numel(p)
                d = zeros(size(p));
                d(j) = 1e-3 * max(abs(p(j)), 1);
                assert(f <= nll(p + d) + 1e-9 && f <= nll(p - d) + 1e-9, sprintf('%s parameter %d', name, j));
            end
        end
        q = mle(x + 1, Distribution="gp", Theta=0.5);
        r = mle(x + 0.5, Distribution="Generalized Pareto");
        assert(max(abs(q - r)) < 1e-6 * max(abs(r)) && numel(q) == 2);
        nll = @(p) -sum(-log(p(2)) - (1 + 1 / p(1)) * log(1 + p(1) * (x + 0.5) / p(2)));
        f = nll(q);
        assert(f <= nll(q + [1e-3 0]) && f <= nll(q - [1e-3 0]) && f <= nll(q .* [1 1.001]) && f <= nll(q .* [1 0.999]));
        p = mle(y, Distribution="Logistic", Frequency=ones(size(y)) * 2);
        assert(max(abs(p - mle(y, Distribution="logistic"))) < 1e-6);
        assert(numel(mle(x, Distribution="ev")) == 2 && numel(mle(x, Distribution="gev")) == 3);
        assert(numel(mle(c, Distribution="nbin")) == 2 && numel(mle(x, Distribution="burr")) == 3);
        bad = {@() mle([0.5 1.5], Distribution="Beta"), @() mle([-1 2], Distribution="LogLogistic"), ...
               @() mle([1.5 2], Distribution="nbin"), @() mle([1 2], Distribution="Normal", Theta=1), ...
               @() mle([0.5 2], Distribution="gp", Theta=1)};
        for k = 1:numel(bad)
            threw = false;
            try
                bad{k}();
            catch err
                threw = strcmp(err.identifier, 'RunMat:mle:InvalidArgument');
            end
            assert(threw, sprintf('case %d', k));
        end
        "#,
    )
    .expect("compiled mle optimized families");
}

#[test]
fn mle_exact_continuous_intervals_use_the_compiled_output_contract() {
    execute_source(
        r#"
        [p,ci] = mle([1;4;99;NaN;20], Frequency=[2;1;NaN;7;0], Alpha=0.1);
        assert(isequal(size(p),[1 2]) && isequal(size(ci),[2 2]));
        assert(isa(ci,'double') && abs(p(1)-2)<1e-11 && abs(p(2)-sqrt(2))<1e-11);
        % Expanded sample [1;1;4] has SSE=6 and two degrees of freedom.
        % Student-t(2) and chi-square(2) have closed-form quantiles.
        expected = [-0.9199855803537265 1.0007120475371536;
                     4.9199855803537265 7.6476909743183965];
        assert(all(all(abs(ci-expected)<1e-10)));
        [lp,lc] = mle(exp([1;1;4]), 'Distribution','Lognormal', 'Alpha',0.1);
        assert(isequal(size(lc),[2 2]));
        assert(all(abs(lp-p)<1e-11) && all(all(abs(lc-expected)<1e-10)));
        [m,ec] = mle(2, Distribution="Exponential");
        assert(m == 2 && isequal(size(ec),[2 1]));
        assert(abs(ec(1)-0.5421700613636335)<1e-11 && abs(ec(2)-78.99578041041443)<1e-10);
        % An upper-tail inverse must keep the requested probability, since
        % subtracting this Alpha/2 from one rounds back to one.
        [~,wide] = mle(2, Distribution="Exponential", Alpha=1e-20);
        assert(abs(wide(1)-0.04278546280617398)<1e-11 && abs(wide(2)/4e20-1)<1e-11);
        % Expanded sample [0;1;1;1] has total count 3 and exposure 4.
        % The exact bounds solve the two Poisson tails of the total.
        [rate,pc] = mle([0;1;2;100], Distribution="Poisson", Frequency=[1;3;0;0], Alpha=0.1);
        assert(rate == 0.75 && isequal(size(pc),[2 1]) && isa(pc,'double'));
        assert(all(abs(pc-[0.2044228617909883;1.9384141319831817])<1e-10));
        [zero,zc] = mle(0, Distribution="Poisson", Frequency=3);
        assert(zero == 0 && zc(1) == 0 && abs(zc(2)+log(0.025)/3)<1e-11);
        "#,
    )
    .expect("compiled mle returns exact confidence limits and the correct Poisson boundary");
    assert!(execute_source("[a,b,c] = mle([1;2;3]);").is_err());
}

#[test]
fn mle_gamma_and_weibull_publish_only_converged_shape_estimates() {
    execute_source(
        r#"
        % For this sample log(mean(x))-mean(log(x)) is Euler's constant,
        % so shape = 1 solves the Gamma score and scale = mean(x) = 3.
        [g,gc] = mle(3*[0.17249577142300554;1.8275042285769945], Distribution="Gamma");
        assert(isequal(size(g),[1 2]) && all(abs(g-[1 3])<1e-8));
        % trigamma(1)=pi^2/6. Invert the full two-parameter information
        % and apply the log Jacobian before taking the marginal bounds.
        gammaCI = [0.17804120386896638 0.3280019893716872;
                   5.616677366077425 27.438857969246424];
        assert(isequal(size(gc),[2 2]) && all(all(abs(gc./gammaCI-1)<1e-8)));
        % Independent bisection of the Weibull profile score for [1,2,2,4].
        expected = [2.553919562414496 2.226662217930973];
        [w,wc] = mle([1;2;4], 'Distribution', 'Weibull', 'Frequency', [1;2;1]);
        assert(isequal(size(w),[1 2]) && all(abs(w-expected)<1e-10));
        % Direct Hessian inversion on [1;2;2;4], in log scale and shape,
        % gives marginal log standard errors 0.23793527 and 0.38449608.
        weibullCI = [1.602051032025188 1.0480226857594142;
                     4.071346668051022 4.730837127985083];
        assert(isequal(size(wc),[2 2]) && all(all(abs(wc./weibullCI-1)<1e-8)));
        % Scaling the observations changes only scale. Raw powers at the
        % fitted shape would overflow for this otherwise representable fit.
        [big,bc] = mle([1e200;2e200;4e200], Distribution="wbl", Frequency=[1;2;1]);
        assert(abs(big(1)/1e200-expected(1))<1e-10 && abs(big(2)-expected(2))<1e-10);
        assert(all(abs(bc(:,1)/1e200-wc(:,1))<1e-8) && all(abs(bc(:,2)-wc(:,2))<1e-8));
        families = ["Gamma", "Weibull"];
        for i = 1:2
            bad = false;
            try
                mle([5;5;5], Distribution=families(i));
            catch err
                bad = strcmp(err.identifier, 'RunMat:mle:Numerical');
            end
            assert(bad);
        end
        % Censored Gamma fits run on the likelihood engine.
        [p,ci] = mle([1;2;4;3;0.5], Distribution="Gamma", Censoring=[0;1;0;0;0]);
        assert(all(p > 0) && all(ci(1,:) < p & p < ci(2,:)));
        "#,
    )
    .expect("compiled Gamma/Weibull intervals use the converged fit's joint information");
}

#[test]
fn mnrfit_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3; 4]; y = [1; 2; 1; 2; 2]; [B,dev,stats] = mnrfit(X, y, 'IterationLimit', 200, 'Tolerance', 1e-7); sz = size(B); rows = sz(1); cols = sz(2); se = stats.se; sesz = size(se); serows = sesz(1); secols = sesz(2); dfe = stats.dfe; cn = stats.classNames; c1 = cn(1); c2 = cn(2);",
    )
    .expect("mnrfit script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 3.0));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if value.is_finite())));
}

#[test]
fn fitctree_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3]; y = [0; 0; 1; 1]; mdl = fitctree(X, y, 'MaxNumSplits', 1, 'MinParentSize', 2); [label,score,node,cnum] = predict(mdl, [0.5; 2.5]); a = label(1); b = label(2); s11 = score(1,1); n1 = node(1); c2 = cnum(2);",
    )
    .expect("fitctree script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, 0.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn fitclinear_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0; 1; 2; 3]; y = [0; 0; 1; 1]; [mdl,FitInfo] = fitclinear(X, y, 'Learner', 'logistic', 'Lambda', 0, 'Solver', 'sgd'); [label,score] = predict(mdl, [0.2; 2.8]); a = label(1); b = label(2); beta = mdl.Beta(1); bias = mdl.Bias(1); obj = FitInfo.Objective(1);",
    )
    .expect("fitclinear script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, 0.0));
    assert!(has_num(&vars, 1.0));
}

#[test]
fn fitting_integer_semantics_execute_from_compiled_source() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    execute_source(
        "base = uint64(9007199254740992); labels = base + uint64([1;1;2;2]); X = [0;1;2;3]; linear = fitclinear(X, labels, 'Learner', 'logistic', 'Lambda', 0, 'Solver', 'sgd'); linear_labels = predict(linear, [0;3]); tree = fitctree(X, labels, 'MaxNumSplits', uint8(1), 'MinParentSize', uint16(2)); tree_labels = predict(tree, [0;3]); if ~strcmp(class(linear_labels),'uint64') || linear_labels(1) ~= base+uint64(1) || linear_labels(2) ~= base+uint64(2) || ~strcmp(class(tree_labels),'uint64') || tree_labels(1) ~= base+uint64(1) || tree_labels(2) ~= base+uint64(2); error('compiled classifier integer labels lost identity'); end; pd = fitdist(uint16([1;2;3]), 'Normal', 'Frequency', uint8([1;1;1])); if abs(pd.ParameterValues(1)-2) > 1e-10; error('compiled fitdist integer boundary failed'); end; mdl = fitlm(int16([0;1;2;3]), int32([1;3;5;7]), 'Intercept', uint8(1)); coefficients = mdl.Coefficients.Estimate; if abs(coefficients(1)-1) > 1e-8 || abs(coefficients(2)-2) > 1e-8; error('compiled fitlm integer boundary failed'); end;",
    )
    .expect("compiled fitting integer semantics");
}

#[test]
fn tsne_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng('default'); X = [0 0; 0.2 0.1; 9.8 9.9; NaN 1]; [Y,loss] = tsne(X, 'Algorithm', 'exact', 'Perplexity', 2, 'NumDimensions', 2, 'Options', struct('MaxIter', 5)); s = size(Y); rows = s(1); cols = s(2);",
    )
    .expect("tsne script");
    assert!(has_tensor_shape(&vars, &[3, 2]));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 2.0));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if value.is_finite())));
}

#[test]
fn statset_and_statget_surface_executes_from_scripts() {
    let vars = execute_source(
        "opts = statset('nbinfit'); opts = statset(opts, 'TolX', 1e-8, 'UseParallel', 'off'); tx = statget(opts, 'TolX'); mi = statget(opts, 'MaxIter'); tf = statget(opts, 'TolFun', 7); up = statget(opts, 'UseParallel'); missing = statget(opts, 'OutputFcn', 42);",
    )
    .expect("statset/statget script");
    assert!(has_num(&vars, 1.0e-8));
    assert!(has_num(&vars, 200.0));
    assert!(has_num(&vars, 1.0e-6));
    assert!(has_num(&vars, 42.0));
    assert!(has_bool(&vars, false));
}

#[test]
fn kstest_surface_executes_from_scripts() {
    let vars = execute_source(
        "h = kstest([-1 -0.25 0 0.25 1]); [h2,p2,ks,cv] = kstest([2;2.5;3;3.5;4], 'Tail', 'smaller');",
    )
    .expect("kstest script");
    assert!(has_bool(&vars, false));
    assert!(has_bool(&vars, true));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if *value > 0.0 && *value < 1.0)));
}

#[test]
fn refline_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "plot([2 4], [10 20]); h = refline(2, 1); xd = get(h, 'XData'); yd = get(h, 'YData'); x1 = xd(1); x2 = xd(2); y1 = yd(1); y2 = yd(2);",
    )
    .expect("refline script");
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 4.0));
    assert!(has_num(&vars, 5.0));
    assert!(has_num(&vars, 9.0));
}

#[test]
fn lsline_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "scatter([1 2 3], [2 4 6]); h = lsline; xd = get(h, 'XData'); yd = get(h, 'YData'); x1 = xd(1); x2 = xd(2); y1 = yd(1); y2 = yd(2);",
    )
    .expect("lsline script");
    assert!(has_tensor_shape(&vars, &[1, 3]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 6.0));
}

#[test]
fn statset_options_feed_named_stats_builtins() {
    let vars = execute_source(
        "X = [0 0; 0.2 0.1; 9.8 9.9; 10 10.1]; kopts = statset('kmeans'); [idx,C] = kmeans(X, 2, 'Start', [0 0; 10 10], 'Options', kopts); rng('default'); topts = statset('tsne'); Y = tsne(X, 'Algorithm', 'exact', 'Perplexity', 2, 'Options', topts); ks = size(C); ts = size(Y); krows = ks(1); kcols = ks(2); trows = ts(1); tcols = ts(2);",
    )
    .expect("statset options should feed supported stats builtins");
    assert!(has_tensor_shape(&vars, &[4, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[4, 2]));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 4.0));
}

#[test]
fn classify_surface_executes_from_scripts() {
    let vars = execute_source(
        "training = [0; 0.5; 2; 2.5]; group = [1; 1; 2; 2]; [class,err,posterior,logp,coeff] = classify([0.2; 2.2], training, group, 'linear', 'empirical'); c1 = class(1); c2 = class(2); p11 = posterior(1,1); k = coeff(1,2).const;",
    )
    .expect("classify script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 0.0));
    let coeff = vars
        .iter()
        .find_map(|value| match value {
            Value::StructArray(array) if array.shape() == [2, 2] => Some(array),
            _ => None,
        })
        .expect("classify must return a 2-by-2 coefficient structure array");
    let boundary = coeff.get_linear(2).expect("coeff(1,2)");
    assert!(boundary.fields.contains_key("type"));
    assert!(boundary.fields.contains_key("name1"));
    assert!(boundary.fields.contains_key("name2"));
    assert!(boundary.fields.contains_key("const"));
    assert!(boundary.fields.contains_key("linear"));
}

#[test]
fn confusionmat_surface_executes_from_scripts() {
    let vars = execute_source(
        "truth = [1; 1; 2; 2; NaN]; pred = [1; 2; 2; 1; 1]; [C,ord] = confusionmat(truth, pred, 'Order', [2; 1]); a = C(1,1); b = C(1,2); c = C(2,1); d = C(2,2); o1 = ord(1); labels = [\"cat\";\"dog\";\"dog\"]; guesses = [\"dog\";\"dog\";\"cat\"]; [S,sord] = confusionmat(labels, guesses); s11 = S(1,1); s12 = S(1,2);",
    )
    .expect("confusionmat script");
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn confusionmat_preserves_typed_integer_order_through_compiled_dispatch() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    execute_source(
        "hi = intmax('uint64'); truth = [hi-uint64(1); hi; hi]; predicted = [hi-uint64(1); hi-uint64(1); hi]; [C,ord] = confusionmat(truth,predicted); if ~strcmp(class(ord),'uint64') || ord(1) ~= hi-uint64(1) || ord(2) ~= hi || C(1,1) ~= 1 || C(2,1) ~= 1 || C(2,2) ~= 1; error('typed confusionmat mismatch'); end;",
    )
    .expect("typed integer confusionmat script");
}

#[test]
fn perfcurve_surface_executes_from_scripts() {
    let vars = execute_source(
        "labels = [1; 0; 1; 0]; scores = [0.9; 0.8; 0.4; 0.1]; [X,Y,T,AUC,opt,suby,names] = perfcurve(labels, scores, 1); n = length(T); xl = X(end); yl = Y(end); [R,P] = perfcurve(labels, scores, 1, 'XCrit', 'reca', 'YCrit', 'prec', 'TVals', [0.8 0.4]); r2 = R(2); p1 = P(1);",
    )
    .expect("perfcurve script");
    assert!(has_tensor_shape(&vars, &[5, 1]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 0.75));
    assert!(has_num(&vars, 5.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 0.5));
}

#[test]
fn qqplot_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "h = qqplot([1;2;4;8]); xd = get(h(1), 'XData'); yd = get(h(1), 'YData'); mk = get(h(1), 'Marker'); qstyle = get(h(2), 'LineStyle'); rstyle = get(h(3), 'LineStyle'); n = length(h); first = yd(1); last = yd(end); h2 = qqplot([0;10;20], [], [25 50 75]); yd2 = get(h2(1), 'YData'); mid = yd2(2); h3 = qqplot([0.1;0.2], [0.3;0.4]); n3 = length(h3);",
    )
    .expect("qqplot script");
    assert!(has_tensor_shape(&vars, &[3, 1]));
    assert!(has_tensor_shape(&vars, &[1, 4]));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 8.0));
    assert!(has_num(&vars, 10.0));
    assert!(has_string(&vars, "+"));
    assert!(has_string(&vars, "-"));
    assert!(has_string(&vars, "--"));
}

#[test]
fn binscatter_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "h = binscatter([0;0.2;0.8;1], [0;0.1;0.9;1], [2 2]); vals = get(h, 'Values'); nb = get(h, 'NumBins'); typ = get(h, 'Type'); set(h, 'NumBins', [1 1]); vals_after = get(h, 'Values'); nb_after = get(h, 'NumBins'); h2 = binscatter([0;1;2], [0;1;2], 'NumBins', [2 2], 'XLimits', [0 2], 'YLimits', [0 2], 'ShowEmptyBins', 'on', 'FaceAlpha', 0.5, 'DisplayName', 'density'); alpha = get(h2, 'FaceAlpha'); show = get(h2, 'ShowEmptyBins'); edges = get(h2, 'XBinEdges'); name = get(h2, 'DisplayName');",
    )
    .expect("binscatter script");
    assert!(has_tensor_data(&vars, &[2, 2], &[2.0, 0.0, 0.0, 2.0]));
    assert!(has_tensor_data(&vars, &[1, 2], &[2.0, 2.0]));
    assert!(has_tensor_data(&vars, &[1, 1], &[4.0]));
    assert!(has_tensor_data(&vars, &[1, 2], &[1.0, 1.0]));
    assert!(has_tensor_data(&vars, &[1, 3], &[0.0, 1.0, 2.0]));
    assert!(has_num(&vars, 0.5));
    assert!(has_bool(&vars, true));
    assert!(has_string(&vars, "binscatter"));
    assert!(has_string(&vars, "density"));
}

#[test]
fn binscatter_integer_classes_execute_from_compiled_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "h1 = binscatter(int8([0;1]),int8([0;1]),uint8([2 2])); c1 = class(get(h1,'XData')); h2 = binscatter(int16([0;1]),int16([0;1]),uint16([2 2])); c2 = class(get(h2,'XData')); h3 = binscatter(int32([0;1]),int32([0;1]),uint32([2 2])); c3 = class(get(h3,'XData')); h4 = binscatter(int64([0;1]),int64([0;1]),uint64([2 2])); c4 = class(get(h4,'XData')); h5 = binscatter(uint8([0;1]),uint8([0;1]),int8([2 2])); c5 = class(get(h5,'XData')); h6 = binscatter(uint16([0;1]),uint16([0;1]),int16([2 2])); c6 = class(get(h6,'XData')); h7 = binscatter(uint32([0;1]),uint32([0;1]),int32([2 2])); c7 = class(get(h7,'XData')); h8 = binscatter(uint64([0;1]),uint64([0;1]),int64([2 2])); c8 = class(get(h8,'XData')); vals = get(h8,'Values');",
    )
    .expect("compiled integer binscatter script");
    for class in [
        "int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64",
    ] {
        assert!(has_char_row(&vars, class), "missing class {class}");
    }
    assert!(has_tensor_data(&vars, &[2, 2], &[1.0, 0.0, 0.0, 1.0]));
}

#[test]
fn scatterhist_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "h = scatterhist([0;0.2;0.8;1], [0;0.1;0.9;1], 'NBins', [2 2]); n = length(h); g = [\"a\";\"b\";\"a\";\"b\"]; h2 = scatterhist([0;0.2;0.8;1], [0;0.1;0.9;1], 'Group', g, 'Kernel', 'on', 'Legend', 'on', 'Location', 'southwest', 'Direction', 'in'); n2 = length(h2);",
    )
    .expect("scatterhist script");
    assert!(has_tensor_shape(&vars, &[3, 1]));
    assert!(has_num(&vars, 3.0));
}

#[test]
fn encoding_surface_executes_from_scripts() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "D = dummyvar([1;2;1]); labels = [\"red\";\"blue\";\"red\"]; H = onehotencode(labels, 2, 'ClassNames', [\"blue\";\"red\"], 'OutputType', 'logical'); dec = onehotdecode(H, [\"blue\";\"red\"], 2, 'string'); d11 = D(1,1); d22 = D(2,2);",
    )
    .expect("encoding script");
    assert!(has_tensor_shape(&vars, &[3, 2]));
    assert!(has_logical_shape(&vars, &[3, 2]));
    assert!(has_num(&vars, 1.0));
}

#[test]
fn regress_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [1 0; 1 1; 1 2; 1 3]; y = [1; 3; 5; 7]; [b,bint,r,rint,stats] = regress(y, X); intercept = b(1); slope = b(2); r2 = stats(1);",
    )
    .expect("regress script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[4, 1]));
    assert!(has_tensor_shape(&vars, &[4, 2]));
    assert!(has_tensor_shape(&vars, &[1, 4]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn nlparci_jacobian_and_covariance_forms_execute_from_scripts() {
    let vars = execute_source(
        "beta = [1; 2]; r = [1; -1; 1; -1]; J = [1 -1; 1 -1; 1 1; 1 1]; CovB = [0.5 0; 0 0.5]; ciJ = nlparci(beta,r,'Jacobian',J); ciC = nlparci(beta,r,'Covar',CovB,'Alpha',0.05); difference = max(abs(ciJ(:)-ciC(:)));",
    )
    .expect("nlparci source forms");
    let half_width = 4.302_652_729_749_462 * 0.5_f64.sqrt();
    let expected = [
        1.0 - half_width,
        2.0 - half_width,
        1.0 + half_width,
        2.0 + half_width,
    ];
    assert!(has_tensor_data(&vars, &[2, 2], &expected));
    assert!(has_num(&vars, 0.0));
}

#[test]
fn lscov_surface_executes_from_scripts() {
    let vars = execute_source(
        "A = [1 0; 1 1; 1 2]; B = [1; 2; 10]; V = [1; 1; 100]; [x,stdx,mse,S] = lscov(A, B, V, 'orth'); intercept = x(1); slope = x(2);",
    )
    .expect("lscov script");
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[1, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, -0.3972055888223553));
    assert!(has_num(&vars, 5.191616766467066));
}

#[test]
fn kmeans_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0 0; 0.2 0.1; 9.8 9.9; 10 10.1]; [idx,C,sumd,D] = kmeans(X, 2, 'Start', [0 0; 10 10], 'MaxIter', 20); a = idx(1); b = idx(4); c11 = C(1,1); c22 = C(2,2); dshape = size(D);",
    )
    .expect("kmeans script");
    assert!(has_tensor_shape(&vars, &[4, 1]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[4, 2]));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 0.1));
    assert!(has_num(&vars, 10.0));
}

#[test]
fn student_t_distribution_surface_executes_from_scripts() {
    let vars = execute_source(
        "p = tcdf(0, 10); q = tcdf(10, 99, 'upper'); d = tpdf(0, 1); x = tinv(0.95, 50); r = trnd(5, 2, 3); \
         m = tstat([3; 4]); \
         assert(isequal(m, [0; 0])); \
         [ms, vs] = tstat(single([1 1.5 2 3])); \
         assert(isa(ms, 'single') && isa(vs, 'single') && isequal(size(vs), [1 4])); \
         assert(isnan(ms(1)) && all(ms(2:end) == 0)); \
         assert(all(isnan(vs(1:3))) && vs(4) == 3);",
    )
    .expect("student t distribution script");
    assert!(has_num(&vars, 0.5));
    assert!(has_num(&vars, std::f64::consts::FRAC_1_PI));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (*value - 1.675905).abs() < 1.0e-5)));
    assert!(has_tensor_shape(&vars, &[2, 3]));
}

#[test]
fn grpstats_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [1 10; 3 30; 2 20; 4 40]; g = [2; 1; 2; 1]; [m,s,names] = grpstats(X, g, [\"mean\", \"std\", \"gname\"]); firstMean = m(1,1); secondMean = m(2,2);",
    )
    .expect("grpstats script");
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_num(&vars, 3.5));
    assert!(has_num(&vars, 15.0));
}

#[test]
fn ttest2_surface_executes_from_scripts() {
    let vars = execute_source(
        "x = [1;2;3;4]; y = [2;4;6;8]; [h,p,ci,stats] = ttest2(x, y); tval = stats.tstat; df = stats.df; sd = stats.sd; lo = ci(1); hi = ci(2);",
    )
    .expect("ttest2 script");
    assert!(has_bool(&vars, false));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_num(&vars, 0.133_974_596));
    assert!(has_num(&vars, -1.732_050_808));
    assert!(has_num(&vars, 6.0));
    assert!(has_num(&vars, 2.041_241_452));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (*value + 6.031_813).abs() < 1.0e-6)));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (*value - 1.031_813).abs() < 1.0e-6)));
}

#[test]
fn bootstrp_surface_executes_from_scripts() {
    let vars =
        execute_source("rng('default'); x = [1;2;3;4]; [b,s] = bootstrp(4, @mean, x); n = s(1,1);")
            .expect("bootstrp script");
    assert!(has_tensor_shape(&vars, &[4, 1]));
    assert!(has_tensor_shape(&vars, &[4, 4]));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (1.0..=4.0).contains(value))));
}

#[test]
fn bootstrp_integer_extensions_preserve_exact_compiled_callback_output() {
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "rng('default'); wide = uint64(9007199254740992) + uint64(1); x = [wide; uint64(7)]; w = uint8([1;0]); [b,s] = bootstrp(uint16(2), @min, x, \"Weights\", w);",
    )
    .expect("compiled integer bootstrp");
    assert!(vars.iter().any(|value| {
        matches!(
            value,
            Value::Tensor(tensor)
                if tensor.shape() == vec![2, 1]
                    && tensor.integer_storage()
                        == Some(&runmat_value::IntegerStorage::U64(vec![
                            9_007_199_254_740_993,
                            9_007_199_254_740_993,
                        ]))
        )
    }));
    assert!(vars.iter().any(
        |value| matches!(value, Value::Tensor(tensor) if tensor.shape() == vec![2, 2] && tensor.materialize_f64() == vec![1.0; 4])
    ));
}

#[test]
fn dividerand_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng('default'); [tr,val,te] = dividerand(10, 0.6, 0.2, 0.2); ntr = numel(tr); nv = numel(val); nt = numel(te); total = ntr + nv + nt; first = tr(1);",
    )
    .expect("dividerand script");
    assert!(has_tensor_shape(&vars, &[1, 6]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 6.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 10.0));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (1.0..=10.0).contains(value))));
}

#[test]
fn ecdf_and_cdfplot_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "y = [3;1;2;2]; [f,x] = ecdf(y); f2 = f(2); x3 = x(3); [h,stats] = cdfplot([1;2;3]); mn = stats.mean; md = stats.median;",
    )
    .expect("ecdf and cdfplot script");
    assert!(has_tensor_shape(&vars, &[4, 1]));
    assert!(has_num(&vars, 0.25));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn cdfplot_integer_extensions_execute_from_compiled_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "[h1,s1] = cdfplot(int8([-3;1])); [h2,s2] = cdfplot(int16([-3;1])); [h3,s3] = cdfplot(int32([-3;1])); [h4,s4] = cdfplot(int64([-3;1])); [h5,s5] = cdfplot(uint8([1;3])); [h6,s6] = cdfplot(uint16([1;3])); [h7,s7] = cdfplot(uint32([1;3])); [h8,s8] = cdfplot(uint64([1;3])); signed_mean = s1.mean+s2.mean+s3.mean+s4.mean; unsigned_mean = s5.mean+s6.mean+s7.mean+s8.mean;",
    )
    .expect("compiled integer cdfplot");
    assert!(has_num(&vars, -4.0));
    assert!(has_num(&vars, 8.0));
    assert!(
        vars.iter()
            .filter(|value| matches!(value, Value::Num(handle) if *handle > 0.0))
            .count()
            >= 8
    );
}

#[test]
fn boxplot_surface_executes_from_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let vars = execute_source(
        "h = boxplot([1;2;10;20], {'A';'A';'B';'B'}, 'Labels', {'First','Second'}, 'GroupOrder', {'A','B'}, 'Orientation', 'horizontal', 'Whisker', 1, 'Symbol', '+r'); n = numel(h); first = h(1);",
    )
    .expect("boxplot script");
    assert!(has_tensor_shape(&vars, &[1, 12]));
    assert!(has_num(&vars, 12.0));
}

#[test]
fn boxplot_integer_extensions_execute_from_compiled_scripts() {
    let _plot_guard = disable_interactive_plots_for_test();
    let _runmat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "wide = uint64(9007199254740992) + uint64(1); x = int16([1;2;10;20]); g = [wide;wide+uint64(1);wide;wide+uint64(1)]; h = boxplot(x, g, 'Whisker', uint8(1), 'Labels', [wide,wide+uint64(1)]); n = numel(h);",
    )
    .expect("compiled integer boxplot");
    assert!(has_tensor_shape(&vars, &[1, 12]));
    assert!(has_num(&vars, 12.0));
}

#[test]
fn outlier_cleanup_surface_executes_from_scripts() {
    let vars = execute_source(
        "A = [1;2;100;4;5]; [tf,L,U,C] = isoutlier(A); B = filloutliers(A, 'linear'); C2 = filloutliers(A, -1); b3 = B(3); c3 = C2(3);",
    )
    .expect("outlier cleanup script");
    assert!(has_logical_shape(&vars, &[5, 1]));
    assert!(has_logical_true_at(&vars, 2));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, -1.0));
}

#[test]
fn lhsdesign_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng('default'); X = lhsdesign(6, 3, 'Smooth', 'off', 'Criterion', 'correlation', 'Iterations', 3); s = size(X); first = X(1,1);",
    )
    .expect("lhsdesign script");
    assert!(has_tensor_shape(&vars, &[6, 3]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(vars
        .iter()
        .any(|value| { matches!(value, Value::Num(value) if *value > 0.0 && *value < 1.0) }));
}

#[test]
fn distance_helper_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0 0; 3 4; 4 0; 0 2]; D = pdist(X); M = squareform(D); D2 = squareform(M); Y = [1 0; 3 0]; P = pdist2(X, Y, 'squaredeuclidean'); [N,I] = pdist2(X, Y, 'euclidean', 'Smallest', 1); [Idx,KD] = knnsearch(X, Y, 'K', 2, 'Distance', 'euclidean'); T = knnsearch(X, [0 0], 'K', 1, 'IncludeTies', true); d12 = D(1); d14 = D(3); m14 = M(1,4); p22 = P(2,2); n2 = N(2); i2 = I(2); idx21 = Idx(2,1); kd21 = KD(2,1); tie1 = T{1}(1);",
    )
    .expect("distance helper script");
    assert!(has_tensor_shape(&vars, &[1, 6]));
    assert!(has_tensor_shape(&vars, &[4, 4]));
    assert!(has_tensor_shape(&vars, &[4, 2]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(has_num(&vars, 5.0));
    assert!(has_num(&vars, 2.0));
    assert!(has_num(&vars, 16.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 1.0));
}

#[test]
fn linkage_surface_executes_from_scripts() {
    let vars = execute_source(
        "X = [0 0; 3 4; 4 0; 0 2]; Z = linkage(X, 'single'); D = pdist(X); Zc = linkage(D, 'complete'); Za = linkage(X, 'average', {'minkowski', 3}, 'savememory', 'off'); zcheck = 100*Z(1,1) + 10*Z(1,2) + Z(1,3); zccheck = 100*Zc(3,1) + 10*Zc(3,2) + Zc(3,3); za13 = Za(1,3);",
    )
    .expect("linkage script");
    assert!(has_tensor_shape(&vars, &[3, 3]));
    assert!(has_num(&vars, 142.0));
    assert!(has_num(&vars, 565.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn covariance_conversion_surface_executes_from_scripts() {
    let vars = execute_source(
        "C = [4 2; 2 9]; [R,s] = corrcov(C); [qs,Q] = cov2corr(C); r12 = R(1,2); s2 = s(2); qs2 = qs(2); q21 = Q(2,1);",
    )
    .expect("corrcov script");
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_tensor_shape(&vars, &[1, 2]));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (*value - (1.0 / 3.0)).abs() < 1.0e-8)));
    assert!(has_num(&vars, 3.0));
}

#[test]
fn distribution_compatibility_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng('default'); b = binocdf(55,100,0.5); bu = binocdf(55,100,0.5,'upper'); c = chi2cdf(3,5); w = wblinv(0.5,3,4); icn = icdf('Normal',0.5,10,2); ict = icdf('t',0.95,50); icw = icdf('Weibull',0.5,3,4); icc = icdf('Chi-square',0.5,2); icb = icdf('Binomial',0.75,10,0.5); ice = icdf('Exponential',0.5,4); icu = icdf('Uniform',0.25,10,20); icl = icdf('Lognormal',0.5,1,2); icp = icdf('Poisson',0.8,3); icg = icdf('Gamma',0.5,2,3); icbeta = icdf('Beta',0.5,2,2); icf = icdf('F',0.5,5,10); gr = gamrnd(2,3,2,2); br = binornd(10,0.5,2,3); wr = wblrnd(4,3,[2 2]);",
    )
    .expect("distribution compatibility script");
    assert!(has_num(&vars, 0.864_373_487_963_083));
    assert!(has_num(&vars, 0.135_626_512_036_917));
    assert!(has_num(&vars, 0.300_014_164_121_372));
    assert!(has_num(&vars, 10.0));
    assert!(has_num(&vars, 6.0));
    assert!(has_num(&vars, 4.0 * std::f64::consts::LN_2));
    assert!(has_num(&vars, 12.5));
    assert!(has_num(&vars, std::f64::consts::E));
    assert!(has_num(&vars, 4.0));
    assert!(has_num(&vars, 0.5));
    assert!(vars
        .iter()
        .any(|value| matches!(value, Value::Num(value) if (*value - 3.0 * std::f64::consts::LN_2.powf(0.25)).abs() < 1.0e-8)));
    assert!(vars.iter().any(
        |value| matches!(value, Value::Num(value) if (*value - 2.0 * std::f64::consts::LN_2).abs() < 1.0e-10)
    ));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[2, 3]));
}

#[test]
fn binocdf_integer_extensions_cover_every_class_and_preserve_single_output() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "x = [binocdf(int8(1),2,0.5) binocdf(int16(1),2,0.5) binocdf(int32(1),2,0.5) binocdf(int64(1),2,0.5) binocdf(uint8(1),2,0.5) binocdf(uint16(1),2,0.5) binocdf(uint32(1),2,0.5) binocdf(uint64(1),2,0.5)]; n = [binocdf(0,int8(1),0.5) binocdf(0,int16(1),0.5) binocdf(0,int32(1),0.5) binocdf(0,int64(1),0.5) binocdf(0,uint8(1),0.5) binocdf(0,uint16(1),0.5) binocdf(0,uint32(1),0.5) binocdf(0,uint64(1),0.5)]; p = [binocdf(0,1,int8(1)) binocdf(0,1,int16(1)) binocdf(0,1,int32(1)) binocdf(0,1,int64(1)) binocdf(0,1,uint8(1)) binocdf(0,1,uint16(1)) binocdf(0,1,uint32(1)) binocdf(0,1,uint64(1))]; score = sum(x) + sum(n) + sum(p); integer_class = class(x); single_class = class(binocdf(single([1 1]),2,0.5));",
    )
    .expect("binocdf integer extension script");
    assert!(has_num(&vars, 10.0));
    assert!(has_char_row(&vars, "double"));
    assert!(has_char_row(&vars, "single"));
}

#[test]
fn cdf_integer_extensions_cover_every_class_broadcast_upper_and_single_output() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "x = [cdf('Normal',int8(1),0,1) cdf('Normal',int16(1),0,1) cdf('Normal',int32(1),0,1) cdf('Normal',int64(1),0,1) cdf('Normal',uint8(1),0,1) cdf('Normal',uint16(1),0,1) cdf('Normal',uint32(1),0,1) cdf('Normal',uint64(1),0,1)]; a = [cdf('Poisson',0,int8(1)) cdf('Poisson',0,int16(1)) cdf('Poisson',0,int32(1)) cdf('Poisson',0,int64(1)) cdf('Poisson',0,uint8(1)) cdf('Poisson',0,uint16(1)) cdf('Poisson',0,uint32(1)) cdf('Poisson',0,uint64(1))]; u = cdf('Normal',single([0;2]),[0;1],1,'upper'); score = numel(x) + numel(a) + numel(u); upper0 = u(1); integer_class = class(x); single_class = class(u);",
    )
    .expect("cdf integer extension script");
    assert!(has_num(&vars, 18.0));
    assert!(has_tensor_shape(&vars, &[2, 1]));
    assert!(has_char_row(&vars, "double"));
    assert!(has_char_row(&vars, "single"));
}

#[test]
fn binornd_integer_extensions_cover_every_class_input_position_and_single_output() {
    let _compat = runmat_runtime::compatibility::push_runmat_extensions_enabled(true);
    let vars = execute_source(
        "rng('default'); n = [binornd(int8(1),1) binornd(int16(1),1) binornd(int32(1),1) binornd(int64(1),1) binornd(uint8(1),1) binornd(uint16(1),1) binornd(uint32(1),1) binornd(uint64(1),1)]; p = [binornd(1,int8(1)) binornd(1,int16(1)) binornd(1,int32(1)) binornd(1,int64(1)) binornd(1,uint8(1)) binornd(1,uint16(1)) binornd(1,uint32(1)) binornd(1,uint64(1))]; sizes = numel(binornd(1,1,int8(2))) + numel(binornd(1,1,int16(2))) + numel(binornd(1,1,int32(2))) + numel(binornd(1,1,int64(2))) + numel(binornd(1,1,uint8(2))) + numel(binornd(1,1,uint16(2))) + numel(binornd(1,1,uint32(2))) + numel(binornd(1,1,uint64(2))); score = sum(n) + sum(p); integer_class = class(n); single_class = class(binornd(single([1 1]),1));",
    )
    .expect("binornd integer extension script");
    assert!(has_num(&vars, 16.0));
    assert!(has_num(&vars, 32.0));
    assert!(has_char_row(&vars, "double"));
    assert!(has_char_row(&vars, "single"));
}

#[test]
fn mvnrnd_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng('default'); R = mvnrnd([1 2], [4 1; 1 9], 5); S = mvnrnd([0 0; 10 20], cat(3, eye(2), [4 0; 0 9])); T = mvnrnd([0 0], [1 4], 3); U = mvnrnd([0; 10; 20], 4); rcheck = 100*size(R,1)+size(R,2); scheck = 100*size(S,1)+size(S,2); tcheck = 100*size(T,1)+size(T,2); ucheck = 100*size(U,1)+size(U,2); r11 = R(1,1); s22 = S(2,2);",
    )
    .expect("mvnrnd script");
    assert!(has_tensor_shape(&vars, &[5, 2]));
    assert!(has_tensor_shape(&vars, &[2, 2]));
    assert!(has_tensor_shape(&vars, &[3, 2]));
    assert!(has_tensor_shape(&vars, &[3, 1]));
    assert!(has_num(&vars, 502.0));
    assert!(has_num(&vars, 202.0));
    assert!(has_num(&vars, 302.0));
    assert!(has_num(&vars, 301.0));
}

#[test]
fn cvpartition_surface_executes_from_scripts() {
    let vars = execute_source(
        "c = cvpartition(6, 'KFold', 3); te = test(c, 2); tr = training(c, 'all'); nts = c.NumTestSets; ts = c.TestSize(1); h = cvpartition([1;1;2;2], 'Holdout', 0.5); hm = test(h); hs = h.TestSize;",
    )
    .expect("cvpartition script");
    assert!(has_logical_shape(&vars, &[6, 1]));
    assert!(has_logical_shape(&vars, &[6, 3]));
    assert!(has_logical_shape(&vars, &[4, 1]));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn crossvalind_surface_executes_from_scripts() {
    let vars = execute_source(
        "rng(2026); idx = crossvalind('HoldOut', 10, 0.3); ntrain = sum(idx); ntest = sum(~idx); rng(7); fold = crossvalind('KFold', 9, 3); fmin = min(fold); fmax = max(fold); [tr,te] = crossvalind('LeaveMOut', 6, 2); ltrain = sum(tr); ltest = sum(te);",
    )
    .expect("crossvalind script");
    assert!(has_logical_shape(&vars, &[10, 1]));
    assert!(has_tensor_shape(&vars, &[9, 1]));
    assert!(has_logical_shape(&vars, &[6, 1]));
    assert!(has_num(&vars, 7.0));
    assert!(has_num(&vars, 3.0));
    assert!(has_num(&vars, 1.0));
    assert!(has_num(&vars, 4.0));
    assert!(has_num(&vars, 2.0));
}

#[test]
fn mle_censored_truncated_interval_custom_and_single_fits() {
    execute_source(
        r#"
        x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];
        cens = [0 0 1 0 0 1 0 0 0 0 1 0 0 0 0];
        % Each estimate is a local minimum of an independently written
        % negative log-likelihood.
        localmin = @(f, p) all(arrayfun(@(k) f(p) <= f(p + 1e-4 * max(abs(p(k)), 1) * ((1:numel(p)) == k)) ...
            && f(p) <= f(p - 1e-4 * max(abs(p(k)), 1) * ((1:numel(p)) == k)), 1:numel(p)));

        % Right censoring: the exponential estimate has a closed form.
        p = mle(x, 'Distribution', 'exponential', 'Censoring', cens);
        assert(abs(p - sum(x) / sum(1 - cens)) < 1e-6 * p);
        % Logical censoring flags are the same call.
        assert(abs(mle(x, 'Distribution', 'exponential', 'Censoring', logical(cens)) - p) < 1e-9);

        % Normal with right and left censoring, and Wald intervals.
        lr = cens; lr(1) = -1;
        nll = @(q) -sum((lr == 0) .* log(normpdf(x, q(1), q(2))) + (lr == 1) .* log(1 - normcdf(x, q(1), q(2))) ...
            + (lr == -1) .* log(normcdf(x, q(1), q(2))));
        [p, ci] = mle(x, 'Censoring', lr);
        assert(localmin(nll, p));
        assert(isequal(size(ci), [2 2]) && all(ci(1, :) < p) && all(ci(2, :) > p));

        % Gamma, Weibull and Lognormal under right censoring.
        gd = @(t, q) exp((q(1) - 1) * log(t) - t / q(2) - gammaln(q(1)) - q(1) * log(q(2)));
        gs = @(t, q) integral(@(u) gd(u, q), t, Inf, 'AbsTol', 1e-14, 'RelTol', 1e-12);
        g = @(q) -sum((1 - cens) .* log(gd(x, q))) - sum(arrayfun(@(t) log(gs(t, q)), x(cens == 1)));
        assert(localmin(g, mle(x, 'Distribution', 'gamma', 'Censoring', cens)));
        w = @(q) -sum((1 - cens) .* (log(q(2) / q(1)) + (q(2) - 1) * log(x / q(1)) - (x / q(1)).^q(2)) - cens .* (x / q(1)).^q(2));
        assert(localmin(w, mle(x, 'Distribution', 'wbl', 'Censoring', cens)));
        ln = @(q) -sum((1 - cens) .* log(normpdf(log(x), q(1), q(2)) ./ x) + cens .* log(1 - normcdf(log(x), q(1), q(2))));
        assert(localmin(ln, mle(x, 'Distribution', 'lognormal', 'Censoring', cens)));

        % Truncation rescales by F(U) - F(L).
        tn = @(q) -sum(log(normpdf(x, q(1), q(2))) - log(normcdf(5, q(1), q(2)) - normcdf(0, q(1), q(2))));
        assert(localmin(tn, mle(x, 'TruncationBounds', [0 5])));
        k = [0 1 2 3 1 0 2 2 4 1 2 3 3 0 1 2];
        tp = @(q) -sum(k * log(q) - q - gammaln(k + 1) - log(sum(exp(-q) * q.^(0:4) ./ factorial(0:4))));
        assert(localmin(tp, mle(k, 'Distribution', 'poisson', 'TruncationBounds', [-1 4])));

        % Interval data: [t t] exact, [-Inf t] left, [t Inf] right, [a b] interval.
        d = [x' x']; d(3, :) = [2 2.6]; d(5, :) = [-Inf 2]; d(6, :) = [3 Inf];
        F = @(t, q) 1 - exp(-(max(t, 0) / q(1)).^q(2));
        e = true(1, 15); e([3 5 6]) = false;
        wi = @(q) -sum(log(q(2) / q(1)) + (q(2) - 1) * log(x(e) / q(1)) - (x(e) / q(1)).^q(2)) ...
            - log(F(2.6, q) - F(2, q)) - log(F(2, q)) - log(1 - F(3, q));
        assert(localmin(wi, mle(d, 'Distribution', 'weibull')));

        % Custom pdf, pdf + cdf, logpdf + logsf and nloglf.
        pdf = @(data, lambda) lambda * exp(-lambda * data);
        assert(abs(mle(x, 'pdf', pdf, 'Start', 1) - 1 / mean(x)) < 1e-3);
        cdf = @(data, lambda) 1 - exp(-lambda * data);
        target = sum(1 - cens) / sum(x);
        assert(abs(mle(x, 'pdf', pdf, 'cdf', cdf, 'Start', 1, 'Censoring', cens) - target) < 1e-3);
        p = mle(x, 'logpdf', @(d, l) log(l) - l * d, 'logsf', @(d, l) -l * d, 'Start', 1, 'Censoring', cens);
        assert(abs(p - target) < 1e-3);
        nl = @(params, data, c, f) -sum(f .* ((1 - c) .* (log(params(1)) - params(1) * data) - c .* params(1) .* data));
        assert(abs(mle(x, 'nloglf', nl, 'Start', 1, 'Censoring', cens) - target) < 1e-3);
        % A truncated nloglf receives the bounds as a fifth argument.
        nt = @(params, data, c, f, t) nl(params, data, c, f) + numel(data) * log(1 - exp(-params(1) * t(2)));
        cm = mle(x, 'pdf', pdf, 'cdf', cdf, 'Start', 1, 'TruncationBounds', [0 5]);
        assert(abs(mle(x, 'nloglf', nt, 'Start', 1, 'TruncationBounds', [0 5]) - cm) < 1e-3);
        % Extra arguments through {handle, args...}.
        assert(abs(mle(x, 'pdf', {@(d, l, s) s * l * exp(-l * d) / s, 2}, 'Start', 1) - 1 / mean(x)) < 1e-3);
        % Two parameters with intervals.
        [p, ci] = mle(x, 'pdf', @(d, m, s) normpdf(d, m, s), 'Start', [1 1]);
        assert(abs(p(1) - mean(x)) < 1e-3 && abs(p(2) - std(x, 1)) < 1e-3);
        assert(all(ci(1, :) < p) && all(ci(2, :) > p));

        % Bounds: fminsearch keeps the search inside; fmincon maps the box.
        p = mle(x, 'pdf', pdf, 'Start', 0.3, 'LowerBound', 0.1, 'UpperBound', 0.4);
        assert(p <= 0.4 && p > 0.39);
        p = mle(x, 'pdf', pdf, 'Start', 0.3, 'LowerBound', 0.1, 'UpperBound', 0.4, 'OptimFun', 'fmincon');
        assert(abs(p - 0.4) < 1e-3);
        % Options limit the search.
        p = mle(x, 'pdf', pdf, 'Start', 1, 'Options', statset('MaxIter', 1, 'MaxFunEvals', 2));
        assert(abs(p - 1 / mean(x)) > 1e-2);

        % Single data returns single estimates and intervals.
        [ps, cs] = mle(single(x));
        assert(isa(ps, 'single') && isa(cs, 'single'));
        assert(max(abs(double(ps) - mle(x))) < 1e-5);
        assert(isa(mle(single(x), 'Distribution', 'exponential', 'Censoring', cens), 'single'));

        % Errors.
        try, mle(x, 'pdf', pdf); error('x:x', 'no error'); catch err, assert(strcmp(err.identifier, 'RunMat:mle:InvalidArgument')); end
        try, mle(x, 'pdf', pdf, 'Start', 1, 'Censoring', cens); error('x:x', 'no error'); catch err, assert(strcmp(err.identifier, 'RunMat:mle:InvalidArgument')); end
        try, mle(x, 'Distribution', 'poisson', 'Censoring', cens); error('x:x', 'no error'); catch err, assert(strcmp(err.identifier, 'RunMat:mle:InvalidArgument')); end
        try, mle(x, 'TruncationBounds', [1 5]); error('x:x', 'no error'); catch err, assert(strcmp(err.identifier, 'RunMat:mle:InvalidArgument')); end
        try, mle(x, 'Distribution', 'normal', 'pdf', pdf, 'Start', 1); error('x:x', 'no error'); catch err, assert(strcmp(err.identifier, 'RunMat:mle:InvalidArgument')); end
        "#,
    )
    .expect("censored, truncated, interval, custom and single mle fits");
}

#[test]
fn mle_family_censoring_truncation_and_stable() {
    execute_source(
        r#"
        x = [0.5 1.2 2.3 0.8 1.9 3.1 1.1 0.7 2.6 1.4 4.2 0.9 1.6 2.0 1.3];
        c = [0 0 1 0 0 1 0 0 0 0 1 0 0 0 0];
        b = c; b(1) = -1;
        localmin = @(f, p) all(arrayfun(@(k) f(p) <= f(p + 1e-4 * max(abs(p(k)), 1) * ((1:numel(p)) == k)) ...
            && f(p) <= f(p - 1e-4 * max(abs(p(k)), 1) * ((1:numel(p)) == k)), 1:numel(p)));
        % Censored log-likelihood from a log density and a cdf.
        cl = @(lf, F, q, cc) -sum((cc == 0) .* lf(x, q)) - sum(log(1 - F(x(cc == 1), q))) - sum(log(F(x(cc == -1), q)));

        lg = @(t, q) -(t - q(1)) / q(2) - log(q(2)) - 2 * log(1 + exp(-(t - q(1)) / q(2)));
        Fl = @(t, q) 1 ./ (1 + exp(-(t - q(1)) / q(2)));
        [p, ci] = mle(x, 'Distribution', 'logistic', 'Censoring', b);
        assert(localmin(@(q) cl(lg, Fl, q, b), p));
        assert(isequal(size(ci), [2 2]) && all(ci(1, :) < p) && all(ci(2, :) > p));

        ll = @(t, q) lg(log(t), q) - log(t);
        assert(localmin(@(q) cl(ll, @(t, q) Fl(log(t), q), q, c), mle(x, 'Distribution', 'loglogistic', 'Censoring', c)));

        ev = @(t, q) (t - q(1)) / q(2) - exp((t - q(1)) / q(2)) - log(q(2));
        Fe = @(t, q) 1 - exp(-exp((t - q(1)) / q(2)));
        assert(localmin(@(q) cl(ev, Fe, q, c), mle(x, 'Distribution', 'ev', 'Censoring', c)));

        br = @(t, q) log(q(3) * q(2) / q(1)) + (q(2) - 1) * log(t / q(1)) - (q(3) + 1) * log(1 + (t / q(1)).^q(2));
        Fb = @(t, q) 1 - (1 + (t / q(1)).^q(2)).^(-q(3));
        assert(localmin(@(q) cl(br, Fb, q, c), mle(x, 'Distribution', 'burr', 'Censoring', c)));

        bs = @(t, q) log((sqrt(t / q(1)) + sqrt(q(1) ./ t)) ./ (2 * q(2) * t)) + log(normpdf((sqrt(t / q(1)) - sqrt(q(1) ./ t)) / q(2)));
        Fs = @(t, q) normcdf((sqrt(t / q(1)) - sqrt(q(1) ./ t)) / q(2));
        assert(localmin(@(q) cl(bs, Fs, q, b), mle(x, 'Distribution', 'BirnbaumSaunders', 'Censoring', b)));

        ig = @(t, q) 0.5 * log(q(2) ./ (2 * pi * t.^3)) - q(2) * (t - q(1)).^2 ./ (2 * q(1)^2 * t);
        Fi = @(t, q) normcdf(sqrt(q(2) ./ t) .* (t / q(1) - 1)) + exp(2 * q(2) / q(1)) * normcdf(-sqrt(q(2) ./ t) .* (t / q(1) + 1));
        assert(localmin(@(q) cl(ig, Fi, q, c), mle(x, 'Distribution', 'inversegaussian', 'Censoring', c)));

        ts = @(t, q) log(tpdf((t - q(1)) / q(2), q(3))) - log(q(2));
        Ft = @(t, q) tcdf((t - q(1)) / q(2), q(3));
        assert(localmin(@(q) cl(ts, Ft, q, c), mle(x, 'Distribution', 'tlocationscale', 'Censoring', c)));

        % Densities integrated numerically for the cdf.
        nk = @(t, q) log(2) + q(1) * log(q(1) / q(2)) - gammaln(q(1)) + (2 * q(1) - 1) * log(t) - q(1) * t.^2 / q(2);
        Fn = @(t, q) arrayfun(@(u) integral(@(v) exp(nk(v, q)), 0, u, 'AbsTol', 1e-14, 'RelTol', 1e-12), t);
        assert(localmin(@(q) cl(nk, Fn, q, c), mle(x, 'Distribution', 'nakagami', 'Censoring', c)));
        % Rician: the survivor function is the Marcum Q function Q1(s/sigma, x/sigma),
        % written here as its Poisson mixture of regularized gamma tails.
        lam = @(q) q(1)^2 / (2 * q(2)^2);
        kk = 0:400;
        % Q(k+1, u) for integer shape is exp(-u) * sum_{j<=k} u^j / j!.
        Qm = @(t, q) arrayfun(@(u) sum(exp(-lam(q) + kk * log(max(lam(q), realmin)) - gammaln(kk + 1)) ...
            .* cumsum(exp(-u + kk * log(u) - gammaln(kk + 1)))), t.^2 / (2 * q(2)^2));
        % log(I0(z)) from its power series, scaled by exp(-z).
        li0 = @(z) log(arrayfun(@(w) sum(exp(2 * kk * log(max(abs(w), realmin) / 2) - 2 * gammaln(kk + 1) - abs(w))), z)) + abs(z);
        rc = @(t, q) log(t / q(2)^2) - (t.^2 + q(1)^2) / (2 * q(2)^2) + li0(t * q(1) / q(2)^2);
        rq = @(q) -sum((c == 0) .* rc(x, q)) - sum(log(Qm(x(c == 1), q)));
        xr = x + 2;
        rr = @(q) -sum((c == 0) .* rc(xr, q)) - sum(log(Qm(xr(c == 1), q)));
        assert(abs(Qm(1, [1 1]) - 0.7328798) < 1e-6);
        pr = mle(xr, 'Distribution', 'rician', 'Censoring', c);
        assert(localmin(rr, pr));
        pr = mle(x, 'Distribution', 'rician', 'Censoring', c);
        assert(numel(pr) == 2 && all(isfinite(pr)) && pr(2) > 0 && localmin(rq, pr));

        % Interval-censored rows through the family cdf.
        iv = [x' x']; iv(2, :) = [1 1.5]; iv(5, :) = [-Inf 2]; iv(7, :) = [1 Inf];
        pi2 = mle(iv, 'Distribution', 'logistic');
        il = @(q) -sum(lg(iv(iv(:, 1) == iv(:, 2), 1), q)) - log(Fl(1.5, q) - Fl(1, q)) - log(Fl(2, q)) - log(1 - Fl(1, q));
        assert(localmin(il, pi2));

        % Truncation: each family's F(U) - F(L).
        tl = @(lf, F, q, lo, hi) -sum(lf(x, q)) + numel(x) * log(F(hi, q) - F(lo, q));
        assert(localmin(@(q) tl(lg, Fl, q, 0, 5), mle(x, 'Distribution', 'logistic', 'TruncationBounds', [0 5])));
        ry = @(t, q) log(t / q^2) - t.^2 / (2 * q^2);
        Fy = @(t, q) 1 - exp(-t.^2 / (2 * q^2));
        assert(localmin(@(q) tl(ry, Fy, q, 0.2, 6), mle(x, 'Distribution', 'rayleigh', 'TruncationBounds', [0.2 6])));
        hn = @(t, q) 0.5 * log(2 / pi) - log(q) - 0.5 * (t / q).^2;
        Fh = @(t, q) erf(t / (q * sqrt(2)));
        assert(localmin(@(q) tl(hn, Fh, q, 0, 4.5), mle(x, 'Distribution', 'hn', 'TruncationBounds', [0 4.5])));
        gp = @(t, q) -log(q(2)) - (1 + 1 / q(1)) * log(1 + q(1) * t / q(2));
        Fg = @(t, q) 1 - (1 + q(1) * t / q(2)).^(-1 / q(1));
        % A sample at Generalized Pareto quantiles (k = 0.2, sigma = 1) has an
        % interior optimum under truncation to [0 6].
        yg = ((1 - (1:30) / 31).^(-0.2) - 1) / 0.2;
        tg = @(q) -sum(gp(yg, q)) + numel(yg) * log(Fg(6, q) - Fg(0, q));
        assert(localmin(tg, mle(yg, 'Distribution', 'gp', 'TruncationBounds', [0 6])));
        y = x / 5;
        bt = @(t, q) (q(1) - 1) * log(t) + (q(2) - 1) * log(1 - t) - (gammaln(q(1)) + gammaln(q(2)) - gammaln(q(1) + q(2)));
        Fbt = @(t, q) arrayfun(@(u) integral(@(v) exp(bt(v, q)), 0, u, 'AbsTol', 1e-14, 'RelTol', 1e-12), t);
        pb = mle(y, 'Distribution', 'beta', 'TruncationBounds', [0.05 0.9]);
        assert(localmin(@(q) -sum(bt(y, q)) + numel(y) * log(Fbt(0.9, q) - Fbt(0.05, q)), pb));

        % Families outside the reference lists, and Start requirements.
        bad = {{'Distribution', 'uniform', 'Censoring', c}, {'Distribution', 'gev', 'Censoring', c}, ...
            {'Distribution', 'nbin', 'TruncationBounds', [0 9]}, {'Distribution', 'Stable', 'Censoring', c}, ...
            {'Distribution', 'burr', 'TruncationBounds', [0 9]}, {'Distribution', 'burr', 'Censoring', b}, ...
            {'Distribution', 'Stable', 'TruncationBounds', [-9 9]}};
        for k = 1:numel(bad)
            threw = false;
            try
                mle(round(x), bad{k}{:});
            catch err
                threw = strcmp(err.identifier, 'RunMat:mle:InvalidArgument');
            end
            assert(threw);
        end
        assert(all(mle(x, 'Distribution', 'burr', 'TruncationBounds', [0 9], 'Start', [1.5 2 1]) > 0));

        % Stable: Chambers-Mallows-Stuck samples of S(1.5, 0.5, 2, 1; 0).
        rng(7);
        a = 1.5; be = 0.5; g = 2; d = 1; n = 200;
        V = pi * (rand(n, 1) - 0.5); W = -log(rand(n, 1));
        B = atan(be * tan(pi * a / 2)) / a; S = (1 + be^2 * tan(pi * a / 2)^2)^(1 / (2 * a));
        X1 = S * sin(a * (V + B)) ./ cos(V).^(1 / a) .* (cos(V - a * (V + B)) ./ W).^((1 - a) / a);
        s = g * (X1 - be * tan(pi * a / 2)) + d;
        [p, ci] = mle(s, 'Distribution', 'Stable');
        assert(isequal(size(p), [1 4]) && isequal(size(ci), [2 4]));
        assert(abs(p(1) - a) < 0.3 && abs(p(2) - be) < 0.5 && abs(p(3) - g) < 0.6 && abs(p(4) - d) < 0.8);
        assert(all(ci(1, :) <= p) && all(ci(2, :) >= p) && ci(1, 1) > 0 && ci(2, 1) <= 2 && ci(1, 2) >= -1 && ci(2, 2) <= 1);
        % The estimate is a local maximum of the inversion-integral likelihood.
        f0 = @(z, q) integral(@(t) exp(-t.^q(1)) .* cos(z * t + q(2) * tan(pi * q(1) / 2) * (t - t.^q(1))), 0, Inf, 'AbsTol', 1e-13, 'RelTol', 1e-10) / pi;
        sn = s(1:40);
        pn = mle(sn, 'Distribution', 'Stable');
        nl = @(q) -sum(arrayfun(@(z) log(f0((z - q(4)) / q(3), q) / q(3)), sn));
        assert(localmin(nl, pn));
        % Truncated stable with Start.
        pt = mle(s, 'Distribution', 'Stable', 'TruncationBounds', [-200 200], 'Start', p);
        assert(max(abs(pt - p)) < 0.05);
        "#,
    )
    .expect("family censoring, truncation and stable mle fits");
}

#[test]
fn compiled_lime_explanations() {
    let _guard = disable_interactive_plots_for_test();
    execute_source(
        r#"
        rng('default');
        X = randn(300, 3);
        f = @(X) 3*X(:,1) - 2*X(:,2) + 0.1*X(:,3);
        % lime(blackbox,X) with a function handle: Type is required.
        try
            lime(f, X);
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:lime:InvalidArgument'));
        end
        r = lime(f, X, 'Type', 'regression', 'NumSyntheticData', 2000);
        assert(isa(r, 'lime') && strcmp(r.Type, 'regression') && strcmp(r.DataLocality, 'global'));
        assert(isequal(size(r.SyntheticData), [2000 3]) && isequal(size(r.Fitted), [2000 1]));
        assert(r.NumSyntheticData == 2000 && isempty(r.SimpleModel) && isempty(r.QueryPoint));
        assert(max(abs(r.Fitted - f(r.SyntheticData))) < 1e-12);
        assert(isempty(r.CategoricalPredictors) && isequal(r.X, X));
        % Properties are read-only.
        try
            r.NumImportantPredictors = 2;
            readonly = false;
        catch
            readonly = true;
        end
        assert(readonly);
        try
            fit(r, [0.5 -0.5 0]);
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:lime:InvalidArgument'));
        end
        % fit: linear simple model recovers the local slopes.
        r = fit(r, [0.5 -0.5 0], 2);
        assert(isequal(r.ImportantPredictors, [1; 2]) && r.NumImportantPredictors == 2);
        assert(all(abs(r.SimpleModel.Beta - [3; -2]) < 0.05));
        assert(abs(r.BlackboxFitted - 2.5) < 1e-12 && abs(r.SimpleModelFitted - 2.5) < 0.05);
        assert(isequal(r.QueryPoint, [0.5 -0.5 0]));
        reused = fit(r, [0.5 -0.5 0], 'KernelWidth', 2);
        explicit = fit(r, [0.5 -0.5 0], 2, 'KernelWidth', 2);
        assert(reused.NumImportantPredictors == 2);
        assert(isequal(reused.ImportantPredictors, explicit.ImportantPredictors));
        assert(max(abs(reused.SimpleModel.Beta - explicit.SimpleModel.Beta)) < 1e-10);
        % QueryPoint and NumImportantPredictors fit at construction; they go together.
        r2 = lime(f, X, 'Type', 'regression', 'QueryPoint', [0 0 1], 'NumImportantPredictors', 1, 'NumSyntheticData', 500);
        assert(isequal(r2.ImportantPredictors, 1));
        try
            lime(f, X, 'Type', 'regression', 'QueryPoint', [0 0 1]);
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:lime:InvalidArgument'));
        end
        % CustomSyntheticData: X is empty and NumSyntheticData follows the data.
        D = randn(400, 3);
        r3 = lime(f, 'CustomSyntheticData', D, 'Type', 'regression');
        assert(isempty(r3.X) && r3.NumSyntheticData == 400 && isequal(r3.SyntheticData, D));
        r3 = fit(r3, [1 1 1], 3, 'KernelWidth', 2);
        assert(numel(r3.ImportantPredictors) == 3);
        % Distance set on the continuous owners, with their parameters.
        for m = {'euclidean', 'seuclidean', 'mahalanobis', 'cityblock', 'minkowski', 'chebychev', 'cosine', 'correlation', 'spearman'}
            rr = fit(r, [0.5 -0.5 0.2], 2, 'Distance', m{1}, 'KernelWidth', 3);
            assert(isequal(rr.ImportantPredictors, [1; 2]));
        end
        rr = fit(r, [0.5 -0.5 0.2], 2, 'Distance', 'minkowski', 'P', 3);
        rr = fit(r, [0.5 -0.5 0.2], 2, 'Distance', 'seuclidean', 'Scale', [1 1 1]);
        rr = fit(r, [0.5 -0.5 0.2], 2, 'Distance', 'mahalanobis', 'Cov', eye(3), 'KernelWidth', 2);
        rr = fit(r, [0.5 -0.5 0.2], 2, 'Distance', @(zi, zj) sqrt(sum((zj - zi).^2, 2)));
        assert(isequal(rr.ImportantPredictors, [1; 2]));
        try
            fit(r, [0 0 0], 2, 'P', 3);
            assert(false);
        catch err
            assert(contains(err.message, 'minkowski'));
        end
        % Tree simple model for regression.
        g = @(X) 4*(X(:,1) > 0) + X(:,3);
        t = lime(g, X, 'Type', 'regression', 'NumSyntheticData', 1000);
        t = fit(t, [0.2 0 0], 1, 'SimpleModelType', 'tree');
        assert(isa(t.SimpleModel, 'RegressionTree') && t.ImportantPredictors == 1);
        assert(t.SimpleModel.NumNodes == 3);
        % Local data locality with NumNeighbors: new synthetic data per fit.
        X2 = randn(400, 2);
        h = @(X) sin(X(:,1)) + X(:,2).^2;
        l = lime(h, X2, 'Type', 'regression', 'DataLocality', 'local', 'NumNeighbors', 60, 'NumSyntheticData', 500);
        assert(isempty(l.SyntheticData) && isempty(l.Fitted));
        l = fit(l, [0 1], 2, 'Distance', 'cityblock', 'KernelWidth', 0.5);
        assert(isequal(size(l.SyntheticData), [500 2]) && abs(l.SimpleModel.Beta(end) - 2) < 0.5);
        l2 = fit(l, [0 1], 2, 'NumNeighbors', 40, 'NumSyntheticData', 300);
        assert(l2.NumSyntheticData == 300 && ~isequal(l2.SyntheticData(1:5, :), l.SyntheticData(1:5, :)));
        try
            fit(r, [0 0 0], 2, 'NumNeighbors', 10);
            assert(false);
        catch err
            assert(contains(err.message, 'local'));
        end
        % Query width, missing values and the predictor count are checked.
        try
            fit(r, [0 1], 2);
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:lime:InvalidArgument'));
        end
        try
            fit(r, [0 NaN 1], 2);
            assert(false);
        catch err
            assert(contains(err.message, 'missing'));
        end
        % Rows of X with missing values are dropped.
        Xm = X; Xm(3, 2) = NaN;
        rm = lime(f, Xm, 'Type', 'regression', 'NumSyntheticData', 100);
        assert(size(rm.X, 1) == 299);
        "#,
    )
    .expect("lime regression forms, options and errors");
}

#[test]
fn compiled_lime_classification_and_tables() {
    let _guard = disable_interactive_plots_for_test();
    execute_source_with_text(
        r#"
        rng('default');
        X = [randn(100,2) + 1.5; randn(100,2) - 1.5];
        Y = [ones(100,1); 2*ones(100,1)];
        mdl = fitctree(X, Y);
        % A full model carries X: lime(blackbox).
        r = lime(mdl, 'NumSyntheticData', 1000);
        assert(strcmp(r.Type, 'classification') && isequal(r.X, X) && numel(r.Fitted) == 1000);
        try
            lime(mdl, 'Type', 'regression');
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:lime:InvalidArgument'));
        end
        % One-vs-all linear simple model: +1 when it agrees with the black box.
        r = fit(r, [1 1], 2);
        assert(r.BlackboxFitted == 1 && isa(r.SimpleModel, 'ClassificationLinear'));
        assert(r.SimpleModelFitted == 1 && ~isempty(r.ImportantPredictors));
        % Tree simple model by fitctree.
        t = lime(mdl, 'QueryPoint', [1 1], 'NumImportantPredictors', 2, 'SimpleModelType', 'tree', 'NumSyntheticData', 1000);
        assert(isa(t.SimpleModel, 'ClassificationTree') && t.SimpleModelFitted == 1);
        assert(all(ismember(t.ImportantPredictors, [1; 2])));
        % A labelling function handle with text classes.
        cf = @(X) cellstr(char('a' + (X(:,1) + X(:,2) > 0)));
        c = lime(cf, X, 'Type', 'classification', 'QueryPoint', [2 2], 'NumImportantPredictors', 2, 'NumSyntheticData', 800);
        assert(isequal(c.BlackboxFitted, {'b'}) && c.SimpleModelFitted == 1);

        % Tables with a categorical predictor: goodall3 by default, ofd on request.
        Weight = 2 + rand(120,1);
        Origin = repmat(["US"; "EU"; "JP"], 40, 1);
        tbl = table(Weight, Origin);
        g = @(T) 10*T.Weight + 5*(T.Origin == "EU");
        s = lime(g, tbl, 'Type', 'regression', 'NumSyntheticData', 1000);
        assert(s.CategoricalPredictors == 2 && istable(s.SyntheticData) && height(s.SyntheticData) == 1000);
        s = fit(s, tbl(2,:), 2);
        assert(isa(s.SimpleModel, 'RegressionLinear') && abs(s.BlackboxFitted - g(tbl(2,:))) < 1e-12);
        names = string(s.SimpleModel.PredictorNames);
        assert(any(startsWith(names, "Origin (")) && any(names == "Weight"));
        s2 = fit(s, tbl(1,:), 2, 'Distance', 'ofd', 'SimpleModelType', 'tree');
        assert(isa(s2.SimpleModel, 'RegressionTree'));
        try
            fit(s, tbl(1,:), 2, 'Distance', 'euclidean');
            assert(false);
        catch err
            assert(contains(err.message, 'goodall3'));
        end
        % CategoricalPredictors on a matrix, by index, logical, name and 'all'.
        M = [randn(200,1), randi(3, 200, 1)];
        mf = @(M) 0.2*M(:,1) + 2*(M(:,2) == 3);
        a = lime(mf, M, 'Type', 'regression', 'CategoricalPredictors', 2, 'NumSyntheticData', 600);
        assert(a.CategoricalPredictors == 2 && all(ismember(a.SyntheticData(:,2), [1 2 3])));
        a = lime(mf, M, 'Type', 'regression', 'CategoricalPredictors', [false true], 'NumSyntheticData', 300);
        assert(a.CategoricalPredictors == 2);
        a = lime(mf, M, 'Type', 'regression', 'CategoricalPredictors', 'x2', 'NumSyntheticData', 300);
        assert(a.CategoricalPredictors == 2);
        a = lime(mf, M, 'Type', 'regression', 'CategoricalPredictors', 'all', 'NumSyntheticData', 300);
        assert(isequal(a.CategoricalPredictors, [1 2]));
        a = lime(mf, M, 'Type', 'regression', 'CategoricalPredictors', 2, 'NumSyntheticData', 600, ...
            'QueryPoint', [0 3], 'NumImportantPredictors', 1);
        assert(a.ImportantPredictors == 2);
        % plot draws bars with the documented labels.
        fig = plot(t);
        assert(isequal(fig, gcf()));
        bars = findobj(gca, 'Type', 'bar');
        assert(numel(bars) == 1);
        assert(strcmp(get(get(gca, 'Title'), 'String'), 'LIME with Decision Tree Model'));
        fig = plot(gca(), s);
        assert(isequal(fig, gcf()));
        assert(strcmp(get(get(gca, 'XLabel'), 'String'), 'Coefficient'));
        "#,
    )
    .expect("lime classification, tables, categorical predictors and plot");
}

#[test]
fn compiled_lime_owner_forms() {
    execute_source_with_text(
        r#"
        % fitctree categorical splits: three classes keyed by a 4-level predictor.
        rng('default');
        c = repmat([10; 20; 30; 40], 30, 1);
        y = 1 + (c == 20) + 2*(c == 40);
        X = [c, randn(120, 1)];
        t = fitctree(X, y, 'CategoricalPredictors', 1);
        assert(isequal(t.CategoricalPredictors, 1));
        assert(isequal(predict(t, [10 0; 20 0; 30 0; 40 0]), [1; 2; 1; 3]));
        cats = t.CutCategories;
        assert(isequal(size(cats), [t.NumNodes 2]) && ~isempty(cats{1,1}) && ~isempty(cats{1,2}));
        % Every algorithm finds the same pure partition; a level not seen stops at the node.
        for alg = ["Exact", "PullLeft", "PCA", "OVAbyClass"]
            ta = fitctree(X, y, 'CategoricalPredictors', [true false], 'AlgorithmForCategorical', alg);
            assert(isequal(predict(ta, [10 0; 20 0; 30 0; 40 0]), [1; 2; 1; 3]));
        end
        tm = fitctree(X, y, 'CategoricalPredictors', 'x1', 'MaxNumCategories', 2);
        assert(isequal(predict(tm, [20 0; 40 0]), [2; 3]));
        [~, ~, node] = predict(t, [50 0]);
        assert(node == 1);
        % Logical table variables are categorical by default.
        Flag = logical(mod((1:40)', 2)); Z = randn(40, 1); Label = double(Flag);
        tt = fitctree(table(Flag, Z, Label), 'Label');
        assert(isequal(tt.CategoricalPredictors, 1));
        try
            fitctree(X, y, 'CategoricalPredictors', 3);
            assert(false);
        catch err
            assert(contains(err.message, 'CategoricalPredictors'));
        end

        % fitclinear BetaTolerance and GradientTolerance end the iterations.
        Xl = [randn(50,2) + 1; randn(50,2) - 1]; yl = [ones(50,1); -ones(50,1)];
        [m1, f1] = fitclinear(Xl, yl, 'Learner', 'logistic', 'BetaTolerance', 1e-2, 'GradientTolerance', 0);
        [m2, f2] = fitclinear(Xl, yl, 'Learner', 'logistic', 'BetaTolerance', 1e-8, 'GradientTolerance', 0);
        assert(f1.NumIterations < f2.NumIterations);
        assert(m1.ModelParameters.BetaTolerance == 1e-2);
        assert(isequal(predict(m2, [2 2; -2 -2]), [1; -1]));
        try
            fitclinear(Xl, yl, 'BetaTolerance', -1);
            assert(false);
        catch err
            assert(contains(err.message, 'BetaTolerance'));
        end

        % predict on the regression simple models lime returns.
        Xr = randn(300, 3);
        f = @(X) 3*X(:,1) - 2*X(:,3);
        r = lime(f, Xr, 'Type', 'regression', 'QueryPoint', [0.5 0 0.2], 'NumImportantPredictors', 2, 'NumSyntheticData', 2000);
        lin = r.SimpleModel;
        assert(isa(lin, 'RegressionLinear'));
        q = [0.5 0.2];
        assert(abs(predict(lin, q) - r.SimpleModelFitted) < 1e-10);
        assert(abs(predict(lin, q', 'ObservationsIn', 'columns') - r.SimpleModelFitted) < 1e-10);
        rt = fit(r, [0.5 0 0.2], 3, 'SimpleModelType', 'tree');
        tree = rt.SimpleModel;
        assert(isa(tree, 'RegressionTree'));
        [yfit, nodes] = predict(tree, [0.5 0 0.2]);
        assert(abs(yfit - rt.SimpleModelFitted) < 1e-12 && nodes >= 1);
        % Categorical cuts in a regression tree simple model on a table.
        Weight = 2 + rand(120,1);
        Origin = repmat(["US"; "EU"; "JP"], 40, 1);
        tbl = table(Weight, Origin);
        g = @(T) 10*T.Weight + 5*(T.Origin == "EU");
        s = lime(g, tbl, 'Type', 'regression', 'QueryPoint', tbl(2,:), 'NumImportantPredictors', 2, ...
            'SimpleModelType', 'tree', 'NumSyntheticData', 1000);
        assert(abs(predict(s.SimpleModel, tbl(2,:)) - s.SimpleModelFitted) < 1e-12);
        "#,
    )
    .expect("fitctree categorical splits, fitclinear tolerances and regression simple-model predict");
}

#[test]
fn compiled_fitctree_text_table_predictors() {
    execute_source_with_text(
        r#"
        color = ["red"; "blue"; "red"; "green"; "blue"; "green"; "red"; "blue"];
        shape = {'sq'; 'sq'; 'ci'; 'ci'; 'sq'; 'ci'; 'sq'; 'ci'};
        size_ = categorical({'S'; 'L'; 'S'; 'L'; 'L'; 'S'; 'S'; 'L'});
        y = [1; 0; 1; 0; 0; 0; 1; 0];
        T = table(color, shape, size_, y);
        t = fitctree(T, 'y', 'MinParentSize', 2);
        assert(isequal(t.CategoricalPredictors, [1 2 3]));
        p = predict(t, T);
        assert(isequal(p, y));
        % An unseen level stops at the node and predicts its majority class.
        U = table("purple", {'sq'}, categorical({'S'}), 0, 'VariableNames', {'color', 'shape', 'size_', 'y'});
        q = predict(t, U);
        assert(isscalar(q));
        % Model display uses the fitted-model summary.
        s = evalc('t');
        assert(contains(s, 'ClassificationTree') && contains(s, 'ResponseName') && contains(s, 'Properties, Methods'));
        assert(~contains(s, '__RunMat'));
        "#,
    )
    .expect("fitctree with string, cellstr and categorical predictors");
}
