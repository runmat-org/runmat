//! Portfolio methods that check feasibility, estimate portfolios and
//! frontiers, plot the frontier and select the solver, plus the internal
//! custom-objective callbacks.

use super::*;

method!(CHECK_FEASIBILITY_CATALOG_ENTRY, "checkFeasibility", "portfolio.checkfeasibility", "Check portfolios against the constraints.", "`status = checkFeasibility(obj,pwgt)` returns a logical row with one element per column of `pwgt`, true when that portfolio satisfies every constraint of `obj` within 1e-8.", [form!("status = checkFeasibility(obj,pwgt)", &[OBJ, parameter("pwgt")], &[parameter("status")])]);
method!(ESTIMATE_BOUNDS_CATALOG_ENTRY, "estimateBounds", "portfolio.estimatebounds", "Estimate the global bounds of the portfolio set.", "`[glb,gub,isbounded] = estimateBounds(obj,obtainExactBounds)` returns the smallest and largest weight of each asset over the portfolio set, ignoring conditional bounds, asset-count limits and the conditional budget. Unbounded directions are -Inf/Inf with `isbounded` false. An empty set returns NaN bounds and `isbounded = []`. With `obtainExactBounds` false, finite bounds already set are used without solving.", [form!("[glb,gub,isbounded] = estimateBounds(obj)", &[OBJ], &[parameter("glb"), parameter("gub"), parameter("isbounded")]), form!("[glb,gub,isbounded] = estimateBounds(obj,obtainExactBounds)", &[OBJ, parameter("obtainExactBounds")], &[parameter("glb"), parameter("gub"), parameter("isbounded")])]);
method!(ESTIMATE_FRONTIER_CATALOG_ENTRY, "estimateFrontier", "portfolio.estimatefrontier", "Estimate portfolios on the efficient frontier.", "`[pwgt,pbuy,psell] = estimateFrontier(obj,NumPorts)` returns NumPorts (default 10) efficient portfolios spaced equally in return from the minimum-risk to the maximum-return portfolio. `pbuy` and `psell` are purchases and sales relative to InitPort (zero when unset). With NumPorts 1 the minimum-risk portfolio is returned.", [form!("[pwgt,pbuy,psell] = estimateFrontier(obj)", &[OBJ], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")]), form!("[pwgt,pbuy,psell] = estimateFrontier(obj,NumPorts)", &[OBJ, parameter("NumPorts")], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")])]);
method!(ESTIMATE_FRONTIER_BY_RETURN_CATALOG_ENTRY, "estimateFrontierByReturn", "portfolio.estimatefrontierbyreturn", "Estimate efficient portfolios with target returns.", "`[pwgt,pbuy,psell] = estimateFrontierByReturn(obj,TargetReturn)` returns the minimum-risk portfolio for each target return. A target outside the efficient range is replaced by the minimum or maximum efficient return.", [form!("[pwgt,pbuy,psell] = estimateFrontierByReturn(obj,TargetReturn)", &[OBJ, parameter("TargetReturn")], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")])]);
method!(ESTIMATE_FRONTIER_BY_RISK_CATALOG_ENTRY, "estimateFrontierByRisk", "portfolio.estimatefrontierbyrisk", "Estimate efficient portfolios with target risks.", "`[pwgt,pbuy,psell] = estimateFrontierByRisk(obj,TargetRisk,'Method',m)` returns the maximum-return portfolio for each target standard deviation. 'direct' (default) solves one conic problem per target; 'iterative' searches over return. A target outside the efficient range is replaced by the minimum or maximum efficient risk.", [form!("[pwgt,pbuy,psell] = estimateFrontierByRisk(obj,TargetRisk)", &[OBJ, parameter("TargetRisk")], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")]), form!("[pwgt,pbuy,psell] = estimateFrontierByRisk(___,Name,Value)", &[OBJ, parameter("TargetRisk"), OPTIONS], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")])]);
method!(ESTIMATE_FRONTIER_LIMITS_CATALOG_ENTRY, "estimateFrontierLimits", "portfolio.estimatefrontierlimits", "Estimate the endpoints of the efficient frontier.", "`[pwgt,pbuy,psell] = estimateFrontierLimits(obj,Choice)` returns the minimum-risk and maximum-return portfolios ('Both', default), or only one of them ('Min' or 'Max').", [form!("[pwgt,pbuy,psell] = estimateFrontierLimits(obj)", &[OBJ], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")]), form!("[pwgt,pbuy,psell] = estimateFrontierLimits(obj,Choice)", &[OBJ, parameter("Choice")], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")])]);
method!(PLOT_FRONTIER_CATALOG_ENTRY, "plotFrontier", "portfolio.plotfrontier", "Plot the efficient frontier.", "`[prsk,pret,h] = plotFrontier(obj,...)` plots the efficient frontier (10 portfolios by default, a given number, given portfolio weights, or given risks and returns) as a line named \"Efficient Frontier\" with LineWidth 2. The title is the object's Name or \"Efficient Frontier\"; the axis labels are \"Standard Deviation of Portfolio Returns\" and \"Mean of Portfolio Returns\". When InitPort is set, the initial portfolio is plotted and labeled. Axes can be given first or with 'Parent'. `h` holds the graphics objects.",
    [form!("[prsk,pret] = plotFrontier(obj)", &[OBJ], &[parameter("prsk"), parameter("pret"), optional("h")]),
     form!("[prsk,pret] = plotFrontier(obj,NumPortfolios)", &[OBJ, parameter("NumPortfolios")], &[parameter("prsk"), parameter("pret"), optional("h")]),
     form!("[prsk,pret] = plotFrontier(obj,PortfolioWeights)", &[OBJ, parameter("PortfolioWeights")], &[parameter("prsk"), parameter("pret"), optional("h")]),
     form!("[prsk,pret] = plotFrontier(obj,PortfolioRisks,PortfolioReturns)", &[OBJ, parameter("PortfolioRisks"), parameter("PortfolioReturns")], &[parameter("prsk"), parameter("pret"), optional("h")]),
     form!("[prsk,pret] = plotFrontier(ax,obj,___)", &[parameter("ax"), OBJ, optional("PortfolioRisks"), optional("PortfolioReturns")], &[parameter("prsk"), parameter("pret"), optional("h")]),
     form!("[prsk,pret,h] = plotFrontier(___,'Parent',ax)", &[OBJ, optional("PortfolioRisks"), optional("PortfolioReturns"), parameter("Parent"), parameter("ax")], &[parameter("prsk"), parameter("pret"), parameter("h")])]);
method!(ESTIMATE_MAX_SHARPE_RATIO_CATALOG_ENTRY, "estimateMaxSharpeRatio", "portfolio.estimatemaxsharperatio", "Estimate the efficient portfolio with the maximum Sharpe ratio.", "`[pwgt,pbuy,psell] = estimateMaxSharpeRatio(obj,'Method',m,'TolX',tol)` maximizes `(return - RiskFreeRate)/risk` (RiskFreeRate 0 when unset). 'direct' (default) solves one problem after the substitution `y = k*x`; 'iterative' searches the frontier by return with step tolerance TolX (default 1e-6). Problems with conditional bounds or asset-count limits use the iterative search. When the maximum return is below RiskFreeRate, the maximum-return portfolio is returned.", [form!("[pwgt,pbuy,psell] = estimateMaxSharpeRatio(obj)", &[OBJ], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")]), form!("[pwgt,pbuy,psell] = estimateMaxSharpeRatio(___,Name,Value)", &[OBJ, OPTIONS], &[parameter("pwgt"), parameter("pbuy"), parameter("psell")])]);
method!(ESTIMATE_PORT_MOMENTS_CATALOG_ENTRY, "estimatePortMoments", "portfolio.estimateportmoments", "Estimate portfolio risks and returns.", "`[prsk,pret] = estimatePortMoments(obj,pwgt)` returns the standard deviation and the mean of each portfolio's return.", [form!("[prsk,pret] = estimatePortMoments(obj,pwgt)", &[OBJ, parameter("pwgt")], &[parameter("prsk"), parameter("pret")])]);
method!(ESTIMATE_PORT_RETURN_CATALOG_ENTRY, "estimatePortReturn", "portfolio.estimateportreturn", "Estimate portfolio returns.", "`pret = estimatePortReturn(obj,pwgt)` returns `RiskFreeRate*(1-sum(pwgt)) + AssetMean'*pwgt` less buy and sell costs relative to InitPort, one element per column of pwgt.", [form!("pret = estimatePortReturn(obj,pwgt)", &[OBJ, parameter("pwgt")], &[parameter("pret")])]);
method!(
    ESTIMATE_PORT_RISK_CATALOG_ENTRY,
    "estimatePortRisk",
    "portfolio.estimateportrisk",
    "Estimate portfolio risks.",
    "`prsk = estimatePortRisk(obj,pwgt)` returns `sqrt(diag(pwgt'*AssetCovar*pwgt))`.",
    [form!(
        "prsk = estimatePortRisk(obj,pwgt)",
        &[OBJ, parameter("pwgt")],
        &[parameter("prsk")]
    )]
);
method!(ESTIMATE_CUSTOM_OBJECTIVE_PORTFOLIO_CATALOG_ENTRY, "estimateCustomObjectivePortfolio", "portfolio.estimatecustomobjectiveportfolio", "Optimize a custom objective over the portfolio set.", "`[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(obj,fun,Name,Value)` minimizes (or, with `ObjectiveSense` \"maximize\", maximizes) `fun(Port)` over the constraints of obj with fmincon. `TargetReturn` adds a net return floor and `TargetVolatility` a risk limit; `InitialPoint` defaults to equal weights. With conditional bounds, asset-count limits or a conditional budget, a branch and bound over fmincon relaxations solves the mixed-integer problem; the objective must then be convex. `exitflag` is an `OptimizationExitflag` member (such as `OptimalSolution`) for continuous problems and an integer for mixed-integer problems.",
    [form!("[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(obj,fun)", &[OBJ, parameter("fun")], &[parameter("pwgt"), parameter("pbuy"), parameter("psell"), parameter("exitflag")]),
     form!("[pwgt,pbuy,psell,exitflag] = estimateCustomObjectivePortfolio(___,Name,Value)", &[OBJ, parameter("fun"), OPTIONS], &[parameter("pwgt"), parameter("pbuy"), parameter("psell"), parameter("exitflag")])]);
method!(
    SET_SOLVER_CATALOG_ENTRY,
    "setSolver",
    "portfolio.setsolver",
    "Choose the solver for continuous problems.",
    "`obj = setSolver(obj,solverType,Name,Value)` or `setSolver(obj,solverType,options)` sets `solverType` ('quadprog' (default), 'lcprog' or 'fmincon') and `solverOptions`. For quadprog and fmincon the options are an optimoptions object; for lcprog a structure with MaxIter (default `1 + n^3`), TieBreak (`'first'` (default), `'last'` or `'random'`: the pivot row chosen among ties) and TolPiv (default `1e-9`: pivots of smaller magnitude count as zero). With 'lcprog', minimum-risk problems are solved as the linear complementarity problem of their optimality conditions by Lemke's complementary pivoting; an empty portfolio set ends in a ray and is reported as infeasible, and reaching MaxIter is an error. Maximum-return problems use linprog and problems with a tracking-error or risk cone use coneprog whichever solver is set.",
    [form!("obj = setSolver(obj,solverType)", &[OBJ, parameter("solverType")], &[OBJ]), form!("obj = setSolver(obj,solverType,Name,Value)", &[OBJ, parameter("solverType"), OPTIONS], &[OBJ]), form!("obj = setSolver(obj,solverType,optimoptions)", &[OBJ, parameter("solverType"), parameter("optimoptions")], &[OBJ])]
);
method!(SET_SOLVER_MINLP_CATALOG_ENTRY, "setSolverMINLP", "portfolio.setsolverminlp", "Choose the solver for mixed-integer problems.", "`obj = setSolverMINLP(obj,solverTypeMINLP,Name,Value)` sets `solverTypeMINLP` ('OuterApproximation' (default), 'ExtendedCP' or 'TrustRegionCP') and the options structure `solverOptionsMINLP` with the documented defaults (MaxIterations 1000, AbsoluteGapTolerance 1e-7, RelativeGapTolerance 1e-5, ...). Mixed-integer problems arise from conditional bounds, asset-count limits and the conditional budget.", [form!("obj = setSolverMINLP(obj,solverTypeMINLP)", &[OBJ, parameter("solverTypeMINLP")], &[OBJ]), form!("obj = setSolverMINLP(___,Name,Value)", &[OBJ, parameter("solverTypeMINLP"), OPTIONS], &[OBJ])]);

portfolio_entry!(
    PORTFOLIO_OBJECTIVE_CATALOG_ENTRY, "__runmat_portfolio_objective", "portfolio.estimatecustomobjectiveportfolio",
    "Internal objective callback of estimateCustomObjectivePortfolio.",
    "Evaluates the user objective on the asset weights of fmincon's extended variable vector.",
    signatures: [form!("f = __runmat_portfolio_objective(fun,n,sense,z)", &[parameter("fun"), parameter("n"), parameter("sense"), parameter("z")], &[parameter("f")])],
    completion: HiddenInternal,
    examples: &[],
    exemption: Some("Internal callback; exercised by estimateCustomObjectivePortfolio tests."),
);
portfolio_entry!(
    PORTFOLIO_NONLCON_CATALOG_ENTRY, "__runmat_portfolio_nonlcon", "portfolio.estimatecustomobjectiveportfolio",
    "Internal constraint callback of estimateCustomObjectivePortfolio.",
    "Evaluates the tracking-error and target-volatility limits for fmincon.",
    signatures: [form!("[c,ceq] = __runmat_portfolio_nonlcon(C,xT,te2,vol2,z)", &[parameter("C"), parameter("xT"), parameter("te2"), parameter("vol2"), parameter("z")], &[parameter("c"), parameter("ceq")])],
    completion: HiddenInternal,
    examples: &[],
    exemption: Some("Internal callback; exercised by estimateCustomObjectivePortfolio tests."),
);
