//! Portfolio: construction, property methods, frontier estimates, the
//! Sharpe ratio, mixed-integer constraints, custom objectives and plots.

#[path = "support/mod.rs"]
mod test_helpers;
use test_helpers::execute_source;

const MOMENTS: &str = r#"
    m = [0.05; 0.1; 0.12; 0.18];
    C = [0.0064 0.00408 0.00192 0; 0.00408 0.0289 0.0204 0.0119; 0.00192 0.0204 0.0576 0.0336; 0 0.0119 0.0336 0.1225];
"#;

fn run(body: &str) {
    let source = format!("{MOMENTS}\n{body}");
    if let Err(error) = execute_source(&source) {
        panic!("Portfolio script failed: {error:?}");
    }
}

#[test]
fn compiled_portfolio_construction_and_properties() {
    run(r#"
        p = Portfolio;
        assert(isa(p, 'Portfolio') && isempty(p.NumAssets) && isempty(p.AssetMean));
        p = Portfolio('mean', m, 'covar', C, 'Name', 'Fund', 'lb', 0, 'budget', 1);
        assert(p.NumAssets == 4 && isequal(p.AssetMean, m) && isequal(p.AssetCovar, C));
        assert(isequal(p.LowerBound, zeros(4,1)) && p.LowerBudget == 1 && p.UpperBudget == 1);
        assert(strcmp(p.Name, 'Fund'));
        q = Portfolio(p, 'RiskFreeRate', 0.01, 'UpperBound', 0.5);
        assert(q.RiskFreeRate == 0.01 && isequal(q.UpperBound, 0.5*ones(4,1)));
        assert(isempty(p.RiskFreeRate));   % value semantics: p is unchanged
        p.Name = "Renamed";
        assert(p.Name == "Renamed");
        % Dimension conflicts and invalid covariance are errors.
        try
            Portfolio('AssetMean', [1;2], 'AssetCovar', eye(3));
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:Portfolio:InvalidInput'));
        end
        try
            Portfolio('AssetCovar', [1 2; 2 1]);
            assert(false);
        catch err
            assert(contains(err.message, 'positive semidefinite'));
        end
        % Scalar covariance and diagonal vector covariance.
        p = Portfolio('NumAssets', 3, 'AssetCovar', 0.04);
        assert(isequal(p.AssetCovar, 0.04*eye(3)));
        p = setAssetMoments(Portfolio, 0.1, [0.01 0.04], 2);
        assert(isequal(p.AssetMean, [0.1; 0.1]) && isequal(p.AssetCovar, diag([0.01 0.04])));
        [mm, cc] = getAssetMoments(p);
        assert(isequal(mm, [0.1; 0.1]) && isequal(cc, diag([0.01 0.04])));
        % Dot-call form.
        p = p.setDefaultConstraints();
        [lb, ub] = getBounds(p);
        assert(isequal(lb, [0; 0]) && isempty(ub));
        [lo, hi] = getBudget(p);
        rejected = false;
        try
            estimatePortReturn(p, [1;0;0;0], 42);
        catch err
            rejected = strcmp(err.identifier,'RunMat:Portfolio:InvalidInput');
        end
        assert(rejected);
        rejected = false;
        try
            setSolver(p, 'lcprog', 'MaxIter');
        catch err
            rejected = strcmp(err.identifier,'RunMat:Portfolio:InvalidInput');
        end
        assert(rejected);
        assert(lo == 1 && hi == 1);
        % Asset lists.
        p = setAssetList(Portfolio('NumAssets', 3));
        assert(isequal(p.AssetList, {'Asset1', 'Asset2', 'Asset3'}));
        p = setAssetList(p, 'A', 'B', 'C');
        assert(isequal(p.AssetList, {'A', 'B', 'C'}));
        p = setAssetList(p, ["x" "y" "z"]);
        assert(isequal(p.AssetList, {'x', 'y', 'z'}));
        p = setInitPort(Portfolio, 1/4, 4);
        assert(isequal(p.InitPort, 0.25*ones(4,1)) && p.NumAssets == 4);
    "#);
}

#[test]
fn compiled_portfolio_constraint_methods() {
    run(r#"
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));
        p = setBounds(p, [0.5 0 0 0], [0 0.6 0.6 0.6]);    % mis-ordered first bound is swapped
        assert(isequal(p.LowerBound, [0; 0; 0; 0]) && isequal(p.UpperBound, [0.5; 0.6; 0.6; 0.6]));
        assert(isa(p.BoundType, 'categorical') && all(p.BoundType == 'simple'));
        p = setBounds(p, 0.05, 0.6, 'BoundType', 'Conditional');
        assert(all(p.BoundType == 'conditional'));
        p = setBounds(p, 0, 0.6, 'BoundType', ["simple" "conditional" "simple" "simple"]);
        % Categorical paren indexing is a shared categorical gap; compare whole arrays.
        assert(isequal(p.BoundType == 'conditional', [false; true; false; false]));
        p = setBudget(p, 0.8, 1);
        [lo, hi] = getBudget(p); assert(lo == 0.8 && hi == 1);
        p = setEquality(p, [1 1 0 0], 0.5);
        p = addEquality(p, [0 0 1 0], 0.2);
        [A, b] = getEquality(p); assert(isequal(A, [1 1 0 0; 0 0 1 0]) && isequal(b, [0.5; 0.2]));
        p = setInequality(p, [1 0 0 1], 0.7);
        p = addInequality(p, [0 1 1 0], 0.9);
        [A, b] = getInequality(p); assert(isequal(size(A), [2 4]) && isequal(b, [0.7; 0.9]));
        p = setGroups(p, [1 1 0 0], 0.1, 0.8);
        p = addGroups(p, [0 0 1 1], 0.2);
        [G, gl, gu] = getGroups(p);
        assert(isequal(G, [1 1 0 0; 0 0 1 1]) && isequal(gl, [0.1; 0.2]) && isequal(gu, [0.8; Inf]));
        p = setGroupRatio(p, [1 0 0 0], [0 1 0 0], 0.5, 2);
        p = addGroupRatio(p, [0 0 1 0], [0 0 0 1], 0.25);
        [GA, GB, lr, ur] = getGroupRatio(p);
        assert(isequal(size(GA), [2 4]) && isequal(lr, [0.5; 0.25]) && isequal(ur, [2; Inf]));
        p = setCosts(p, 0.001, 0.002, 0.25);
        [bc, sc] = getCosts(p);
        assert(isequal(bc, 0.001*ones(4,1)) && isequal(sc, 0.002*ones(4,1)) && isequal(p.InitPort, 0.25*ones(4,1)));
        p = setTurnover(p, 0.3);
        assert(p.Turnover == 0.3);
        p = setOneWayTurnover(p, 0.2, 0.25);
        [bt, st] = getOneWayTurnover(p); assert(bt == 0.2 && st == 0.25);
        p = setTrackingPort(p, 0.25);
        assert(isequal(p.TrackingPort, 0.25*ones(4,1)));
        p = setTrackingError(p, 0.05);
        assert(p.TrackingError == 0.05);
        p = setTrackingError(p, []);
        assert(isempty(p.TrackingError) && isempty(p.TrackingPort));
        p = setMinMaxNumAssets(p, 2, 3);
        assert(p.MinNumAssets == 2 && p.MaxNumAssets == 3);
        p = setMinMaxNumAssets(p, [], []);
        assert(isempty(p.MinNumAssets));
        p = setConditionalBudget(p, 0.1, 0.5);
        assert(isequal(p.ConditionalBudgetThreshold, 0.1*ones(4,1)) && p.ConditionalUpperBudget == 0.5);
        p = setSolver(p, 'lcprog');
        assert(strcmp(p.solverType, 'lcprog') && p.solverOptions.TolPiv == 1e-9);
        p = setSolver(p, 'quadprog', 'MaxIterations', 500);
        assert(strcmp(p.solverType, 'quadprog'));
        p = setSolverMINLP(p, 'TrustRegionCP', 'MaxIterations', 200);
        assert(strcmp(p.solverTypeMINLP, 'TrustRegionCP') && p.solverOptionsMINLP.MaxIterations == 200);
        assert(p.solverOptionsMINLP.RelativeGapTolerance == 1e-5);
    "#);
}

#[test]
fn compiled_portfolio_frontier_and_moments() {
    run(r#"
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));
        [pwgt, pbuy, psell] = estimateFrontier(p, 6);
        assert(isequal(size(pwgt), [4 6]) && isequal(pbuy, max(0, pwgt)) && isequal(psell, max(0, -pwgt)));
        assert(all(abs(sum(pwgt) - 1) < 1e-7) && all(pwgt(:) > -1e-8));
        [prsk, pret] = estimatePortMoments(p, pwgt);
        assert(all(diff(pret) > 0) && all(diff(prsk) > 0));
        assert(max(abs(diff(diff(pret)))) < 1e-6);   % equally spaced returns
        assert(norm(prsk - estimatePortRisk(p, pwgt)) < 1e-12 && norm(pret - estimatePortReturn(p, pwgt)) < 1e-12);
        % The minimum-risk portfolio solves the KKT conditions of the long-only problem.
        w = estimateFrontierLimits(p, 'Min');
        assert(abs(prsk(1) - sqrt(w'*C*w)) < 1e-6);
        g = 2*C*w;
        held = w > 1e-6;
        assert(max(g(held)) - min(g(held)) < 1e-5 && all(g(~held) >= min(g(held)) - 1e-5));
        lim = estimateFrontierLimits(p);
        assert(isequal(size(lim), [4 2]) && abs(lim(4,2) - 1) < 1e-7);   % the max-return portfolio holds the best asset
        wmax = estimateFrontierLimits(p, "max");
        assert(norm(wmax - lim(:,2)) < 1e-6);
        % By return and by risk, with targets outside the range clamped.
        wr = estimateFrontierByReturn(p, [0.1 0.14 1]);
        assert(abs(estimatePortReturn(p, wr(:,1)) - 0.1) < 1e-6 && abs(estimatePortReturn(p, wr(:,3)) - 0.18) < 1e-6);
        wk = estimateFrontierByRisk(p, [0.1 0.2]);
        assert(max(abs(estimatePortRisk(p, wk) - [0.1; 0.2])) < 1e-5);
        wi = estimateFrontierByRisk(p, 0.15, 'Method', 'iterative');
        wd = estimateFrontierByRisk(p, 0.15);
        assert(norm(wi - wd) < 1e-4);
        w1 = estimateFrontier(p, 1);
        assert(norm(w1 - w) < 1e-6);
        % Two assets: the closed-form minimum-variance portfolio.
        q = setBudget(Portfolio('AssetMean', [0.1; 0.2], 'AssetCovar', [0.04 0.01; 0.01 0.09]), 1, 1);
        q = setBounds(q, -10, 10);
        w2 = estimateFrontierLimits(q, 'min');
        assert(abs(w2(1) - (0.09 - 0.01)/(0.04 + 0.09 - 0.02)) < 1e-6);
        % Bounds of the portfolio set and feasibility.
        [glb, gub, isb] = estimateBounds(p);
        assert(isb && max(abs(glb)) < 1e-8 && max(abs(gub - 1)) < 1e-8);
        r = setBudget(Portfolio('NumAssets', 2), 0, 1);
        [glb, gub, isb] = estimateBounds(r);
        assert(~isb && all(isinf(glb)));
        e = setBounds(setBudget(Portfolio('NumAssets', 2), 3, 3), 0, 1);
        [glb, gub, isb] = estimateBounds(e);
        assert(all(isnan(glb)) && isempty(isb));
        assert(isequal(checkFeasibility(p, [pwgt [2; -1; 0; 0]]), [true(1,6) false]));
        % Unset requirements and unbounded problems are errors.
        try
            estimateFrontier(Portfolio('AssetMean', m, 'AssetCovar', C));
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:Portfolio:UnboundedSet'));
        end
    "#);
}

#[test]
fn compiled_portfolio_costs_turnover_tracking_and_sharpe() {
    run(r#"
        x0 = [0.3; 0.3; 0.2; 0.2];
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C, 'InitPort', x0));
        p = setTurnover(p, 0.15);
        w = estimateFrontier(p, 4);
        assert(all(0.5*sum(abs(w - x0)) <= 0.15 + 1e-6));
        p = setOneWayTurnover(setTurnover(p, []), 0.1, 0.1);
        [w, b, s] = estimateFrontierLimits(p);
        assert(all(sum(b) <= 0.1 + 1e-6) && all(sum(s) <= 0.1 + 1e-6) && norm(w - x0 - b + s) < 1e-12);
        % Costs reduce the net return.
        c = setCosts(setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C)), 0.01, 0.02, x0);
        wn = [0; 0; 0; 1];
        assert(abs(estimatePortReturn(c, wn) - (0.18 - 0.01*0.8 - 0.02*0.8)) < 1e-12);
        wc = estimateFrontierLimits(c, 'max');
        assert(abs(wc(4) - 1) < 1e-6);
        % Tracking error.
        t = setTrackingError(setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C)), 0.02, 0.25);
        wt = estimateFrontier(t, 3);
        for k = 1:3
            d = wt(:,k) - 0.25;
            assert(sqrt(d'*C*d) <= 0.02 + 1e-6);
        end
        % Maximum Sharpe ratio: direct and iterative agree and beat the frontier.
        s = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C, 'RiskFreeRate', 0.03));
        ws = estimateMaxSharpeRatio(s);
        wi = estimateMaxSharpeRatio(s, 'Method', 'iterative', 'TolX', 1e-8);
        sr = @(w) (estimatePortReturn(s, w) - 0.03) ./ estimatePortRisk(s, w);
        assert(abs(sr(ws) - sr(wi)) < 1e-6);
        assert(all(sr(ws) >= sr(estimateFrontier(s, 20)) - 1e-9));
        % When every return is below the risk-free rate, the max-return portfolio.
        h = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C, 'RiskFreeRate', 0.5));
        wh = estimateMaxSharpeRatio(h);
        assert(abs(wh(4) - 1) < 1e-6);
    "#);
}

#[test]
fn compiled_portfolio_mixed_integer_constraints() {
    run(r#"
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));
        p = setBounds(p, 0.15, 0.8, 'BoundType', 'Conditional');
        p = setMinMaxNumAssets(p, 2, 2);
        w = estimateFrontier(p, 4);
        held = sum(w > 1e-8);
        assert(all(held == 2));
        assert(all(w(w > 1e-8) >= 0.15 - 1e-6) && all(w(:) <= 0.8 + 1e-6));
        assert(all(checkFeasibility(p, w)));
        % The continuous optimum of the min-risk problem holds more assets;
        % the cardinality-limited portfolio has higher risk.
        q = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));
        assert(estimatePortRisk(p, w(:,1)) >= estimatePortRisk(q, estimateFrontierLimits(q, 'min')) - 1e-9);
        ws = estimateMaxSharpeRatio(setMinMaxNumAssets(p, [], 3));
        assert(sum(ws > 1e-8) <= 3);
        % Conditional budget: weights at or above 0.3 sum to at most 0.4.
        b = setBounds(setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C)), 0, 0.6);
        b = setConditionalBudget(b, 0.3, 0.4);
        wb = estimateFrontier(b, 3);
        for k = 1:3
            assert(sum(wb(wb(:,k) >= 0.3, k)) <= 0.4 + 1e-6);
        end
        assert(all(checkFeasibility(b, wb)));
        % Bounds ignore the mixed-integer parts.
        [glb, gub] = estimateBounds(p);
        assert(all(glb >= -1e-8));
    "#);
}

#[test]
fn compiled_portfolio_custom_objective_and_moments_from_data() {
    run(r#"
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C));
        % Minimizing variance reproduces the minimum-risk portfolio.
        [w, b, s, flag] = estimateCustomObjectivePortfolio(p, @(x) x'*C*x);
        assert(norm(w - estimateFrontierLimits(p, 'min')) < 1e-4);
        % Continuous problems return an OptimizationExitflag member.
        assert(string(flag) == "OptimalSolution");
        % Mixed-integer problems (asset-count limits, conditional bounds)
        % run a branch and bound and return an integer exitflag.
        pi2 = setMinMaxNumAssets(p, [], 2);
        [wi, ~, ~, fi] = estimateCustomObjectivePortfolio(pi2, @(x) x'*C*x);
        assert(isnumeric(fi) && fi == 1 && nnz(wi > 1e-6) <= 2 && abs(sum(wi) - 1) < 1e-6);
        assert(norm(wi - estimateFrontierLimits(pi2, 'min')) < 1e-4);
        pc = setBounds(p, 0.15, 0.6, 'BoundType', 'conditional');
        wc = estimateCustomObjectivePortfolio(pc, @(x) x'*C*x - 0.5*m'*x);
        assert(all(wc < 1e-6 | (wc > 0.15 - 1e-6 & wc < 0.6 + 1e-6)));
        % Maximize a mean-variance utility with a return floor.
        u = @(x) m'*x - 2*x'*C*x;
        wu = estimateCustomObjectivePortfolio(p, u, ObjectiveSense="maximize", TargetReturn=0.12);
        assert(m'*wu >= 0.12 - 1e-6 && abs(sum(wu) - 1) < 1e-6);
        wv = estimateCustomObjectivePortfolio(p, @(x) -m'*x, TargetVolatility=0.15);
        assert(sqrt(wv'*C*wv) <= 0.15 + 1e-5);
        x0 = 0.25*ones(4,1);
        t = setTurnover(setInitPort(p, x0), 0.1);
        wt = estimateCustomObjectivePortfolio(t, @(x) -m'*x, InitialPoint=x0);
        assert(0.5*sum(abs(wt - x0)) <= 0.1 + 1e-6);
        % Moments from returns, prices, tables and missing data.
        rng(7);
        R = 0.01 + 0.05*randn(200, 3);
        e = estimateAssetMoments(Portfolio, R);
        assert(norm(e.AssetMean - mean(R)') < 1e-12 && norm(e.AssetCovar - cov(R), 'fro') < 1e-12);
        P = cumprod([ones(1,3); 1 + R]);
        e2 = estimateAssetMoments(Portfolio, P, 'DataFormat', 'Prices');
        assert(norm(e2.AssetMean - mean(R)') < 1e-10);
        T = array2table(R, 'VariableNames', {'AAA', 'BBB', 'CCC'});
        e3 = estimateAssetMoments(Portfolio, T, 'GetAssetList', true);
        assert(isequal(e3.AssetList, {'AAA', 'BBB', 'CCC'}));
        Rm = R; Rm(5, 2) = NaN;
        e4 = estimateAssetMoments(Portfolio, Rm);
        assert(norm(e4.AssetMean - mean(Rm([1:4 6:end], :))') < 1e-12);
        e5 = estimateAssetMoments(Portfolio, Rm, 'MissingData', true);
        assert(abs(e5.AssetMean(1) - mean(R(:,1))) < 1e-12 && all(isfinite(e5.AssetCovar(:))));
        pr = ones(200,1)/200;
        e6 = estimateAssetMoments(Portfolio, R, 'Probabilities', pr);
        assert(norm(e6.AssetCovar - cov(R, 1), 'fro') < 1e-12);
    "#);
}

#[test]
fn compiled_portfolio_plot_frontier() {
    let _guard = runmat_runtime::builtins::plotting::lock_plot_test_context();
    runmat_runtime::builtins::plotting::reset_plot_state();
    run(r#"
        p = setDefaultConstraints(Portfolio('AssetMean', m, 'AssetCovar', C, 'InitPort', 0.25*ones(4,1)));
        [prsk, pret, h] = plotFrontier(p, 5);
        assert(numel(prsk) == 5 && numel(h) == 2);
        assert(isa(h(1), 'matlab.graphics.chart.primitive.Line'));
        assert(isa(h(2), 'matlab.graphics.chart.primitive.Scatter'));
        ax = gca;
        assert(strcmp(ax.Title.String, 'Efficient Frontier'));
        assert(strcmp(ax.XLabel.String, 'Standard Deviation of Portfolio Returns'));
        assert(strcmp(ax.YLabel.String, 'Mean of Portfolio Returns'));
        assert(h(1).LineWidth == 2);
        p.Name = 'Fund';
        figure; ax2 = axes;
        [r2, m2] = plotFrontier(ax2, p, estimateFrontier(p, 3));
        assert(numel(r2) == 3 && strcmp(ax2.Title.String, 'Fund'));
        [r3, m3] = plotFrontier(p, [0.3 0.1 0.2], [3 1 2], 'Parent', ax2);
        assert(isequal(r3, [0.1; 0.2; 0.3]) && isequal(m3, [1; 2; 3]));
    "#);
}

#[test]
fn compiled_portfolio_display() {
    // The property list of the Portfolio reference page, in its order;
    // solver settings stay hidden. Sizes use MATLAB's `4×1` summary.
    run(r#"
        p = Portfolio('AssetMean', m, 'AssetCovar', C);
        s = evalc('p');
        assert(contains(s, "Portfolio with properties:"));
        assert(contains(s, "AssetMean: [4×1 double]") && contains(s, "NumAssets: 4"));
        assert(strfind(s, "BuyCost") < strfind(s, "AssetMean") && strfind(s, "AssetMean") < strfind(s, "BoundType"));
        assert(~contains(s, "solverType"));
    "#);
}

#[test]
fn compiled_portfolio_lcprog_matches_quadprog() {
    // setSolver(p,'lcprog') solves the minimum-risk problems with Lemke's
    // complementary pivoting; the weights match quadprog on the same problems.
    // https://www.mathworks.com/help/finance/portfolio.setsolver.html
    run(r#"
        p = Portfolio('AssetMean', m, 'AssetCovar', C);
        p = setDefaultConstraints(p);
        q = setSolver(p, 'quadprog');
        for tb = ["first", "last", "random"]
            l = setSolver(p, 'lcprog', 'TieBreak', tb);
            wq = estimateFrontier(q, 6);
            wl = estimateFrontier(l, 6);
            assert(max(abs(wq(:) - wl(:))) < 1e-6);
            assert(abs(estimatePortRisk(l, estimateFrontierLimits(l, 'min')) - estimatePortRisk(q, estimateFrontierLimits(q, 'min'))) < 1e-9);
        end
        % Bounds, a group constraint and a target return.
        p2 = setBounds(p, 0.05, 0.6);
        p2 = setGroups(p2, [1 1 0 0], [], 0.5);
        wq = estimateFrontierByReturn(setSolver(p2, 'quadprog'), [0.09 0.12]);
        wl = estimateFrontierByReturn(setSolver(p2, 'lcprog'), [0.09 0.12]);
        assert(max(abs(wq(:) - wl(:))) < 1e-6);
        % Turnover adds buy/sell variables.
        p3 = setTurnover(setInitPort(p, [0.25;0.25;0.25;0.25]), 0.3);
        wq = estimateFrontierLimits(setSolver(p3, 'quadprog'), 'min');
        wl = estimateFrontierLimits(setSolver(p3, 'lcprog', 'MaxIter', 5000, 'TolPiv', 1e-10), 'min');
        assert(max(abs(wq - wl)) < 1e-6 && abs(sum(wl) - 1) < 1e-9);
        % Mixed-integer: asset-count limits run branch and bound on lcprog relaxations.
        p4 = setMinMaxNumAssets(p, 2, 2);
        wq = estimateFrontierLimits(setSolver(p4, 'quadprog'), 'min');
        wl = estimateFrontierLimits(setSolver(p4, 'lcprog'), 'min');
        assert(max(abs(wq - wl)) < 1e-6 && nnz(wl) == 2);
        % An empty set is reported as infeasible; bad options are errors.
        bad = setSolver(setGroups(setBounds(p, 0, 0.4), [1 1 0 0], 0.9, 1), 'lcprog');
        try
            estimateFrontierLimits(bad, 'min');
            assert(false);
        catch err
            assert(strcmp(err.identifier, 'RunMat:Portfolio:InfeasibleSet'));
        end
        try
            setSolver(p, 'lcprog', 'Bogus', 1);
            assert(false);
        catch err
            assert(contains(err.message, 'Bogus'));
        end
        try
            estimateFrontierLimits(setSolver(p, 'lcprog', 'TieBreak', 'middle'), 'min');
            assert(false);
        catch err
            assert(contains(err.message, 'TieBreak'));
        end
        l = setSolver(p, 'lcprog', 'MaxIter', 1);
        try
            estimateFrontierLimits(l, 'min');
            assert(false);
        catch err
            assert(contains(err.message, 'lcprog'));
        end
    "#);
}

#[test]
fn compiled_dot_calls_keep_the_requested_output_count() {
    // obj.method(...) passes nargout to builtin-registered class methods as
    // method(obj, ...) does: Portfolio and the problem-based OptimizationProblem.
    // Enumeration members compare with text naming them
    // (https://www.mathworks.com/help/matlab/matlab_oop/operations-on-enumerations.html).
    run(r#"
        p = Portfolio('AssetMean', m, 'AssetCovar', C, 'LowerBound', 0, 'UpperBound', 0.5, 'Budget', 1);
        [a, b] = p.getBounds();
        assert(isequal(a, zeros(4,1)) && isequal(b, 0.5*ones(4,1)));
        [lb, ub] = getBounds(p);
        assert(isequal(a, lb) && isequal(b, ub));
        w = p.estimateFrontierLimits('min');
        [risk, ret] = p.estimatePortMoments(w);
        [risk2, ret2] = estimatePortMoments(p, w);
        assert(risk == risk2 && ret == ret2);
        [lo, hi] = p.getBudget();
        assert(lo == 1 && hi == 1);

        x = optimvar('x', 2, 'LowerBound', 0, 'UpperBound', 4);
        prob = optimproblem('Objective', -x(1) - 2*x(2));
        prob.Constraints.c = x(1) + x(2) <= 5;
        [sol, fval, exitflag] = prob.solve();
        [sol2, fval2, exitflag2] = solve(prob);
        assert(abs(fval - fval2) < 1e-9 && abs(fval + 9) < 1e-6);
        assert(exitflag == "OptimalSolution" && exitflag == 'OptimalSolution');
        assert("OptimalSolution" == exitflag && ~(exitflag ~= "OptimalSolution"));
        assert(exitflag ~= "NoFeasiblePointFound" && ~(exitflag == "NoSuchMember"));
        assert(isequal(exitflag == ["OptimalSolution", "SolverLimitExceeded"], [true false]));
        assert(isequal(exitflag ~= {'OptimalSolution'; 'NoFeasiblePointFound'}, [false; true]));
        assert(exitflag == exitflag2);
    "#);
}
