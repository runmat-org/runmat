% The calling fixture sets selectedGridBrowser to true only for the
% existing Browser run/canvas checkpoints.
fig = uifigure('Name', 'Selected Grid viewport', 'Position', [20 30 640 480], 'Theme', 'light');
panel = uipanel('Parent', fig, 'Position', [14 16 226 204], 'Title', 'Scroll owner');
tabs = uitabgroup(fig, 'Position', [252 16 166 204]);
tab = uitab(tabs, 'Title', 'Grid tab');
tabGrid = uigridlayout(tab, [1 1], 'BackgroundColor', [0.25 0.5 0.75]);
grid = uigridlayout(panel, [3 1], 'RowHeight', {44, 2048, 44}, ...
    'ColumnWidth', {144}, 'Padding', [0 0 0 0], 'RowSpacing', 0, 'Scrollable', 'on');
first = uilabel(grid, 'Text', 'Before the fold');
last = uilabel(grid, 'Text', 'After the fold');
lastCell = get(last, 'Layout');
set(lastCell, 'Row', 3);
assert(isvalid(fig) && isvalid(grid) && isvalid(tabGrid));
assert(strcmp(get(grid, 'Type'), 'uigridlayout'));
assert(isequal(get(grid, 'Parent'), panel) && isequal(get(panel, 'Parent'), fig));
assert(isequal(get(tabGrid, 'Parent'), tab) && isequal(get(tab, 'Parent'), tabs));
assert(isequal(get(first, 'Parent'), grid) && isequal(get(last, 'Parent'), grid));

refused = false;
try
    invalid = uigridlayout(tabs);
catch issue
    refused = contains(issue.message, 'Parent must be an admitted live app container');
end
assert(refused);

lightBackground = get(grid, 'BackgroundColor');
set(fig, 'Theme', 'dark');
darkBackground = get(grid, 'BackgroundColor');
assert(isequal(size(lightBackground), [1 3]) && isequal(size(darkBackground), [1 3]));
assert(~isequal(lightBackground, darkBackground));
assert(isequal(get(tabGrid, 'BackgroundColor'), [0.25 0.5 0.75]));
drawnow nocallbacks;
panelGridPosition = get(grid, 'Position');
tabGridPosition = get(tabGrid, 'Position');
assert(panelGridPosition(3) > 0 && panelGridPosition(4) > 44 && panelGridPosition(4) < 2048);
assert(tabGridPosition(3) > 0 && tabGridPosition(4) > 0);
assert(isInScrollView(grid, first) && ~isInScrollView(grid, last));
disp('selected-grid-before-scroll');
if selectedGridBrowser
    assert(strcmp(input('Selected Grid before scroll: ', 's'), 'resume'));
end

% scroll acknowledges the new paint itself. These reads use that frame,
% with no intervening drawnow, timer or synthetic geometry.
scroll(grid, 'bottom');
assert(~isInScrollView(grid, first) && isInScrollView(grid, last));
disp('selected-grid-after-scroll');
if selectedGridBrowser
    assert(strcmp(input('Selected Grid after scroll: ', 's'), 'resume'));
end
scroll(grid, first);
assert(isInScrollView(grid, first) && ~isInScrollView(grid, last));
assert(isequal(get(grid, 'Parent'), panel) && isvalid(tabGrid));
disp('selected-grid-viewport-ok');
