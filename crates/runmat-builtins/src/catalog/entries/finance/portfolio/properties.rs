//! Portfolio methods that set and get the object's assets, moments, costs
//! and constraints.

use super::*;

method!(SET_ASSET_LIST_CATALOG_ENTRY, "setAssetList", "portfolio.setassetlist", "Set the asset names of a Portfolio.", "`obj = setAssetList(obj,AssetList)` sets `AssetList` from a cell array of character vectors or a string array; `setAssetList(obj,'a','b',...)` takes the names as separate inputs. With no list, default names `Asset1`, `Asset2`, ... are created for `NumAssets` assets (one asset when NumAssets is unset). Pass `[]` to clear the list.", ["obj = setAssetList(obj,AssetList)", "obj = setAssetList(obj,'asset1','asset2',...)"]);
method!(SET_INIT_PORT_CATALOG_ENTRY, "setInitPort", "portfolio.setinitport", "Set the initial portfolio.", "`obj = setInitPort(obj,InitPort,NumAssets)` sets the initial or current portfolio. A scalar expands to `NumAssets` assets. Pass `[]` to remove it; an unset initial portfolio is zero in turnover and cost calculations.", ["obj = setInitPort(obj,InitPort)", "obj = setInitPort(obj,InitPort,NumAssets)"]);
method!(SET_DEFAULT_CONSTRAINTS_CATALOG_ENTRY, "setDefaultConstraints", "portfolio.setdefaultconstraints", "Set long-only, fully invested constraints.", "`obj = setDefaultConstraints(obj,NumAssets)` sets `LowerBound` to 0, clears `UpperBound`, and sets `LowerBudget` and `UpperBudget` to 1 (`sum(Port) = 1`, `Port >= 0`). Other constraints are unchanged. NumAssets defaults to 1 when the object does not set it.", ["obj = setDefaultConstraints(obj)", "obj = setDefaultConstraints(obj,NumAssets)"]);
method!(GET_ASSET_MOMENTS_CATALOG_ENTRY, "getAssetMoments", "portfolio.getassetmoments", "Get the asset mean and covariance.", "`[AssetMean,AssetCovar] = getAssetMoments(obj)` returns the mean of asset returns (a column vector) and their covariance.", ["[AssetMean,AssetCovar] = getAssetMoments(obj)"]);
method!(SET_ASSET_MOMENTS_CATALOG_ENTRY, "setAssetMoments", "portfolio.setassetmoments", "Set the asset mean and covariance.", "`obj = setAssetMoments(obj,AssetMean,AssetCovar,NumAssets)` sets the moments of asset returns. A scalar mean expands to NumAssets; a scalar covariance is a common variance and a vector covariance is the diagonal. The covariance must be symmetric positive semidefinite.", ["obj = setAssetMoments(obj,AssetMean)", "obj = setAssetMoments(obj,AssetMean,AssetCovar,NumAssets)"]);
method!(ESTIMATE_ASSET_MOMENTS_CATALOG_ENTRY, "estimateAssetMoments", "portfolio.estimateassetmoments", "Estimate the asset mean and covariance from data.", "`obj = estimateAssetMoments(obj,AssetReturns,Name,Value)` estimates `AssetMean` and `AssetCovar` from a matrix, table or timetable with one column per asset. `DataFormat` is \"Returns\" (default) or \"Prices\" (simple returns are computed first). With `MissingData` false (default), rows with NaN are dropped; with true, an expectation conditional maximization estimate uses every observation. `Probabilities` weights the observations (weighted mean, population covariance); without it the covariance uses 1/(n-1). `GetAssetList` true sets `AssetList` from the table variable names or default names.", ["obj = estimateAssetMoments(obj,AssetReturns)", "obj = estimateAssetMoments(___,Name,Value)"]);
method!(SET_COSTS_CATALOG_ENTRY, "setCosts", "portfolio.setcosts", "Set proportional buy and sell costs.", "`obj = setCosts(obj,BuyCost,SellCost,InitPort,NumAssets)` sets proportional transaction costs. Net returns subtract `BuyCost'*max(0,Port-InitPort) + SellCost'*max(0,InitPort-Port)`. Scalars expand to NumAssets; `[]` clears a cost.", ["obj = setCosts(obj,BuyCost)", "obj = setCosts(obj,BuyCost,SellCost,InitPort,NumAssets)"]);
method!(ADD_EQUALITY_CATALOG_ENTRY, "addEquality", "portfolio.addequality", "Add linear equality constraints.", "`obj = addEquality(obj,AEquality,bEquality)` appends rows to the linear equality constraints `AEquality*Port = bEquality`.", ["obj = addEquality(obj,AEquality,bEquality)"]);
method!(ADD_GROUP_RATIO_CATALOG_ENTRY, "addGroupRatio", "portfolio.addgroupratio", "Add group ratio constraints.", "`obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)` appends rows to the group ratio constraints `(GroupB*Port).*LowerRatio <= GroupA*Port <= (GroupB*Port).*UpperRatio`.", ["obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio)", "obj = addGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)"]);
method!(ADD_GROUPS_CATALOG_ENTRY, "addGroups", "portfolio.addgroups", "Add group constraints.", "`obj = addGroups(obj,GroupMatrix,LowerGroup,UpperGroup)` appends rows to the group constraints `LowerGroup <= GroupMatrix*Port <= UpperGroup`. A scalar limit expands to every new group.", ["obj = addGroups(obj,GroupMatrix,LowerGroup)", "obj = addGroups(obj,GroupMatrix,LowerGroup,UpperGroup)"]);
method!(ADD_INEQUALITY_CATALOG_ENTRY, "addInequality", "portfolio.addinequality", "Add linear inequality constraints.", "`obj = addInequality(obj,AInequality,bInequality)` appends rows to the linear inequality constraints `AInequality*Port <= bInequality`.", ["obj = addInequality(obj,AInequality,bInequality)"]);
method!(
    GET_BOUNDS_CATALOG_ENTRY,
    "getBounds",
    "portfolio.getbounds",
    "Get the lower and upper bounds.",
    "`[LowerBound,UpperBound] = getBounds(obj)` returns the bound vectors.",
    ["[LowerBound,UpperBound] = getBounds(obj)"]
);
method!(
    GET_BUDGET_CATALOG_ENTRY,
    "getBudget",
    "portfolio.getbudget",
    "Get the budget limits.",
    "`[LowerBudget,UpperBudget] = getBudget(obj)` returns the budget limits.",
    ["[LowerBudget,UpperBudget] = getBudget(obj)"]
);
method!(
    GET_COSTS_CATALOG_ENTRY,
    "getCosts",
    "portfolio.getcosts",
    "Get the buy and sell costs.",
    "`[BuyCost,SellCost] = getCosts(obj)` returns the proportional transaction costs.",
    ["[BuyCost,SellCost] = getCosts(obj)"]
);
method!(GET_EQUALITY_CATALOG_ENTRY, "getEquality", "portfolio.getequality", "Get the linear equality constraints.", "`[AEquality,bEquality] = getEquality(obj)` returns the equality constraint matrix and right-hand side.", ["[AEquality,bEquality] = getEquality(obj)"]);
method!(GET_GROUP_RATIO_CATALOG_ENTRY, "getGroupRatio", "portfolio.getgroupratio", "Get the group ratio constraints.", "`[GroupA,GroupB,LowerRatio,UpperRatio] = getGroupRatio(obj)` returns the group ratio constraints.", ["[GroupA,GroupB,LowerRatio,UpperRatio] = getGroupRatio(obj)"]);
method!(
    GET_GROUPS_CATALOG_ENTRY,
    "getGroups",
    "portfolio.getgroups",
    "Get the group constraints.",
    "`[GroupMatrix,LowerGroup,UpperGroup] = getGroups(obj)` returns the group constraints.",
    ["[GroupMatrix,LowerGroup,UpperGroup] = getGroups(obj)"]
);
method!(GET_INEQUALITY_CATALOG_ENTRY, "getInequality", "portfolio.getinequality", "Get the linear inequality constraints.", "`[AInequality,bInequality] = getInequality(obj)` returns the inequality constraint matrix and right-hand side.", ["[AInequality,bInequality] = getInequality(obj)"]);
method!(GET_ONE_WAY_TURNOVER_CATALOG_ENTRY, "getOneWayTurnover", "portfolio.getonewayturnover", "Get the one-way turnover limits.", "`[BuyTurnover,SellTurnover] = getOneWayTurnover(obj)` returns the purchase and sale turnover limits.", ["[BuyTurnover,SellTurnover] = getOneWayTurnover(obj)"]);
method!(SET_GROUPS_CATALOG_ENTRY, "setGroups", "portfolio.setgroups", "Set group constraints.", "`obj = setGroups(obj,GroupMatrix,LowerGroup,UpperGroup)` replaces the group constraints `LowerGroup <= GroupMatrix*Port <= UpperGroup`. A scalar limit expands to every group; `[]` removes the constraints.", ["obj = setGroups(obj,GroupMatrix,LowerGroup)", "obj = setGroups(obj,GroupMatrix,LowerGroup,UpperGroup)"]);
method!(SET_INEQUALITY_CATALOG_ENTRY, "setInequality", "portfolio.setinequality", "Set linear inequality constraints.", "`obj = setInequality(obj,AInequality,bInequality)` replaces the constraints `AInequality*Port <= bInequality`; `[]` removes them.", ["obj = setInequality(obj,AInequality,bInequality)"]);
method!(SET_BOUNDS_CATALOG_ENTRY, "setBounds", "portfolio.setbounds", "Set lower and upper bounds and the bound type.", "`obj = setBounds(obj,LowerBound,UpperBound,Name,Value)` sets the bounds. With `BoundType` 'Simple' (default) every weight satisfies `LowerBound <= Port <= UpperBound`; with 'Conditional' a weight is either 0 or within its bounds (semicontinuous; conditional bounds cannot be negative). BoundType may be one value or one per asset. Scalars expand to NumAssets; mis-ordered bounds are swapped; `[]` clears a bound.", ["obj = setBounds(obj,LowerBound)", "obj = setBounds(obj,LowerBound,UpperBound)", "obj = setBounds(___,Name,Value)"]);
method!(SET_BUDGET_CATALOG_ENTRY, "setBudget", "portfolio.setbudget", "Set the budget limits.", "`obj = setBudget(obj,LowerBudget,UpperBudget)` sets `LowerBudget <= sum(Port) <= UpperBudget`. The rest of the capital is in the risk-free asset.", ["obj = setBudget(obj,LowerBudget)", "obj = setBudget(obj,LowerBudget,UpperBudget)"]);
method!(SET_CONDITIONAL_BUDGET_CATALOG_ENTRY, "setConditionalBudget", "portfolio.setconditionalbudget", "Set the conditional budget constraint.", "`obj = setConditionalBudget(obj,ConditionalBudgetThreshold,ConditionalUpperBudget)` limits the total weight of the assets whose weight is at least their threshold: the sum of `w(i)` over `w(i) >= ConditionalBudgetThreshold(i)` is at most `ConditionalUpperBudget`. An Inf threshold excludes the asset. Estimates need finite bounds. When every threshold is at least the upper budget the constraint is redundant and a warning is issued.", ["obj = setConditionalBudget(obj,ConditionalBudgetThreshold,ConditionalUpperBudget)"]);
method!(SET_EQUALITY_CATALOG_ENTRY, "setEquality", "portfolio.setequality", "Set linear equality constraints.", "`obj = setEquality(obj,AEquality,bEquality)` replaces the constraints `AEquality*Port = bEquality`; `[]` removes them.", ["obj = setEquality(obj,AEquality,bEquality)"]);
method!(SET_GROUP_RATIO_CATALOG_ENTRY, "setGroupRatio", "portfolio.setgroupratio", "Set group ratio constraints.", "`obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)` replaces the constraints `(GroupB*Port).*LowerRatio <= GroupA*Port <= (GroupB*Port).*UpperRatio`. A scalar ratio expands to every group.", ["obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio)", "obj = setGroupRatio(obj,GroupA,GroupB,LowerRatio,UpperRatio)"]);
method!(SET_ONE_WAY_TURNOVER_CATALOG_ENTRY, "setOneWayTurnover", "portfolio.setonewayturnover", "Set one-way turnover limits.", "`obj = setOneWayTurnover(obj,BuyTurnover,SellTurnover,InitPort,NumAssets)` limits purchases `sum(max(0,Port-InitPort)) <= BuyTurnover` and sales `sum(max(0,InitPort-Port)) <= SellTurnover`.", ["obj = setOneWayTurnover(obj,BuyTurnover)", "obj = setOneWayTurnover(obj,BuyTurnover,SellTurnover,InitPort,NumAssets)"]);
method!(SET_TURNOVER_CATALOG_ENTRY, "setTurnover", "portfolio.setturnover", "Set the average turnover limit.", "`obj = setTurnover(obj,Turnover,InitPort,NumAssets)` limits the average turnover `0.5*sum(abs(Port-InitPort)) <= Turnover`.", ["obj = setTurnover(obj,Turnover)", "obj = setTurnover(obj,Turnover,InitPort,NumAssets)"]);
method!(SET_TRACKING_PORT_CATALOG_ENTRY, "setTrackingPort", "portfolio.settrackingport", "Set the tracking portfolio.", "`obj = setTrackingPort(obj,TrackingPort,NumAssets)` sets the benchmark used by the tracking-error constraint.", ["obj = setTrackingPort(obj,TrackingPort)", "obj = setTrackingPort(obj,TrackingPort,NumAssets)"]);
method!(SET_TRACKING_ERROR_CATALOG_ENTRY, "setTrackingError", "portfolio.settrackingerror", "Set the tracking-error limit.", "`obj = setTrackingError(obj,TrackingError,TrackingPort,NumAssets)` adds `(Port-TrackingPort)'*AssetCovar*(Port-TrackingPort) <= TrackingError^2`. The tracking portfolio defaults to 0. `setTrackingError(obj,[])` removes the constraint.", ["obj = setTrackingError(obj,TrackingError)", "obj = setTrackingError(obj,TrackingError,TrackingPort,NumAssets)"]);
method!(SET_MIN_MAX_NUM_ASSETS_CATALOG_ENTRY, "setMinMaxNumAssets", "portfolio.setminmaxnumassets", "Set limits on the number of assets held.", "`obj = setMinMaxNumAssets(obj,MinNumAssets,MaxNumAssets)` limits how many assets have a nonzero weight. Use 'Conditional' bounds so that an asset that is held satisfies its bounds. Estimates then solve a mixed-integer problem; `[]` removes a limit.", ["obj = setMinMaxNumAssets(obj,MinNumAssets,MaxNumAssets)"]);
