% Public app control constructors on the native window host. The calling
% test sets holdSeconds to keep the window open for a screenshot.
fig = uifigure('Name', 'App controls', 'Position', [20 30 640 480]);
lbl = uilabel(fig, 'Text', 'Gain', 'Position', [20 420 120 22], 'Tag', 'gainLabel');
lbl.FontWeight = 'bold';
edt = uieditfield(fig, 'numeric', 'Value', 42, 'Position', [150 420 100 22]);
txt = uieditfield(fig, 'Value', 'notes', 'Position', [270 420 120 22]);
btn = uibutton(fig, 'Text', 'Run', 'Position', [20 380 100 26]);
sbtn = uibutton(fig, 'state', 'Text', 'Hold', 'Position', [130 380 100 26]);
cbx = uicheckbox(fig, 'Text', 'Show grid', 'Value', true, 'Position', [250 380 120 22]);
p = uipanel(fig, 'Title', 'Inputs', 'Position', [400 300 220 150]);
inner = uilabel(p, 'Text', 'Inside panel', 'Position', [10 10 150 22]);
bg = uibuttongroup(fig, 'Title', 'Mode', 'Position', [400 140 220 140]);
uibutton(bg, 'Text', 'In group', 'Position', [10 10 120 24]);
tg = uitabgroup(fig, 'Position', [20 20 360 340]);
t1 = uitab(tg, 'Title', 'Data');
t2 = uitab(tg, 'Title', 'Plot');
t3 = uitab(tg, 'Title', categorical({'High'; 'Low'}));
assert(strcmp(t3.Title, 'High'));
g = uigridlayout(t1, [2 2], 'RowHeight', {30, '1x'});
uilabel(g, 'Text', 'Grid cell');
uibutton(g, 'Text', 'Grid button');
m = uimenu(fig, 'Text', 'File');
uimenu(m, 'Text', 'Export');
cm = uicontextmenu(fig);
uimenu(cm, 'Text', 'Reset');
btn.ContextMenu = cm;
assert(strcmp(class(lbl), 'matlab.ui.control.Label'));
assert(strcmp(class(edt), 'matlab.ui.control.NumericEditField') && edt.Value == 42);
assert(strcmp(class(txt), 'matlab.ui.control.EditField') && strcmp(txt.Value, 'notes'));
assert(strcmp(class(btn), 'matlab.ui.control.Button'));
assert(strcmp(class(sbtn), 'matlab.ui.control.StateButton') && sbtn.Value == false);
assert(strcmp(class(cbx), 'matlab.ui.control.CheckBox') && cbx.Value == true);
assert(strcmp(class(p), 'matlab.ui.container.Panel') && isequal(inner.Parent, p));
assert(strcmp(class(bg), 'matlab.ui.container.ButtonGroup'));
assert(strcmp(class(tg), 'matlab.ui.container.TabGroup') && isequal(tg.SelectedTab, t1));
assert(strcmp(class(g), 'matlab.ui.container.GridLayout'));
assert(strcmp(class(m), 'matlab.ui.container.Menu'));
assert(strcmp(class(cm), 'matlab.ui.container.ContextMenu') && isequal(btn.ContextMenu, cm));
assert(isequal(findobj(fig, 'Tag', 'gainLabel'), lbl));
drawnow;
disp('app-controls-native-created');
f2 = figure('Name', 'Classic controls', 'Position', [700 30 380 260]);
c1 = uicontrol(f2, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 180 100 26]);
c2 = uicontrol(f2, 'Style', 'checkbox', 'String', 'Enabled', 'Value', 1, 'Position', [20 140 120 22]);
c3 = uicontrol(f2, 'Style', 'edit', 'String', 'value', 'Position', [20 100 120 22]);
c4 = uicontrol(f2, 'Style', 'text', 'String', 'Classic text', 'Position', [20 60 120 22]);
c5 = uicontrol(f2, 'Style', 'togglebutton', 'String', 'Toggle', 'Position', [150 180 100 26]);
assert(strcmp(class(c1), 'matlab.ui.control.UIControl') && strcmp(c1.Style, 'pushbutton'));
assert(strcmp(c2.Style, 'checkbox') && c2.Value == 1);
c6 = uicontrol(f2, 'Style', 'radiobutton', 'String', 'Standalone', 'Value', 1, 'Position', [150 140 120 22]);
bg2 = uibuttongroup(f2, 'Title', 'Mode', 'Units', 'pixels', 'Position', [150 10 200 110]);
r1 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Fast', 'Position', [10 50 120 22]);
r2 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Accurate', 'Position', [10 20 120 22]);
assert(r1.Value == 1 && r2.Value == 0);
bg2.SelectedObject = r2;
assert(r1.Value == 0 && r2.Value == 1 && c6.Value == 1);
drawnow;
disp('app-controls-native-classic');
% Classic slider, list box and pop-up menu (R2026a uicontrol styles).
f3 = figure('Name', 'Classic choices', 'Position', [700 300 380 260]);
s1 = uicontrol(f3, 'Style', 'slider', 'Min', 0, 'Max', 10, 'Value', 4, 'Position', [20 220 200 20]);
s2 = uicontrol(f3, 'Style', 'slider', 'Value', 0.7, 'Position', [340 20 20 200]);
lb = uicontrol(f3, 'Style', 'listbox', 'String', {'Red', 'Green', 'Blue', 'Cyan', 'Magenta', 'Yellow', 'Black'}, ...
    'Max', 2, 'Value', [2 4], 'Position', [20 20 140 120]);
pm = uicontrol(f3, 'Style', 'popupmenu', 'String', 'sin|cos|tan', 'Value', 2, 'Position', [180 150 120 24]);
uicontrol(f3, 'Style', 'popupmenu', 'String', {'Off'}, 'Enable', 'off', 'Position', [180 110 120 24]);
assert(strcmp(s1.Style, 'slider') && s1.Value == 4 && isequal(s1.SliderStep, [0.01 0.1]));
assert(isequal(lb.Value, [2 4]) && lb.ListboxTop == 1 && pm.Value == 2 && s2.Max == 1);
lb.ListboxTop = 2;
drawnow;
disp('app-controls-native-choices');
% uicontrol properties without a Style of their own (R2026a UIControl
% properties): CData, ForegroundColor, Selected, Units, FontUnits, Extent.
f4 = figure('Name', 'Classic properties', 'Position', [700 20 380 220]);
[cx, cy] = meshgrid(linspace(0, 1, 48), linspace(0, 1, 32));
art = uicontrol(f4, 'String', 'CData', 'CData', cat(3, cx, cy, 1 - cx), 'Position', [20 120 120 80]);
red = uicontrol(f4, 'String', 'Red text', 'ForegroundColor', [0.8 0.1 0.1], 'Position', [160 160 120 30]);
pick = uicontrol(f4, 'String', 'Selected', 'Selected', 'on', 'Position', [160 110 120 30]);
wide = uicontrol(f4, 'Style', 'text', 'Units', 'normalized', 'Position', [0.05 0.05 0.9 0.15], ...
    'String', 'Normalized text, 12 pixels', 'FontUnits', 'pixels', 'FontSize', 12, 'TooltipString', 'Units: normalized');
wide.ButtonDownFcn = @(src, event) disp('down');
red.KeyPressFcn = @(src, event) disp(event.Key);
assert(strcmp(wide.Units, 'normalized') && wide.FontSize == 12 && strcmp(wide.TooltipString, 'Units: normalized'));
e = red.Extent;
assert(e(1) == 0 && e(2) == 0 && e(3) > 20 && e(4) > 10 && isempty(art.Children) && isequal(size(art.CData), [32 48 3]));
assert(pick.Selected && pick.SelectionHighlight && pick.HitTest && strcmp(pick.BusyAction, 'queue'));
drawnow;
disp('app-controls-native-classic-properties');
% A uipanel in an ordinary figure, a control moved into it, and controls
% whose Style changed after creation (R2026a UIControl Style, uipanel).
f5 = figure('Name', 'Classic panel', 'Position', [700 260 380 220]);
pn = uipanel(f5, 'Title', 'Options', 'Units', 'pixels', 'Position', [10 10 200 200]);
mv = uicontrol(f5, 'String', 'Moved in', 'Position', [20 20 120 26]);
mv.Parent = pn;
assert(isequal(mv.Parent, pn));
sw = uicontrol(pn, 'String', 'Red|Green|Blue', 'Callback', 'disp(1)', 'Position', [20 120 150 24]);
sw.Style = 'popupmenu';
sw.Value = 2;
assert(strcmp(sw.Style, 'popupmenu') && strcmp(sw.Callback, 'disp(1)'));
cb = uicontrol(f5, 'String', 'Now a checkbox', 'Position', [220 150 150 24]);
cb.Style = 'checkbox';
cb.Value = 1;
sl = uicontrol(f5, 'Style', 'text', 'String', 'slider', 'Position', [220 100 150 20]);
sl.Style = 'slider';
sl.Value = 0.3;
ed = uicontrol(f5, 'String', 'Edit me', 'Position', [220 50 150 24]);
ed.Style = 'edit';
assert(strcmp(ed.String, 'Edit me') && sl.Value == 0.3 && cb.Value == 1);
drawnow;
disp('app-controls-native-classic-panel');
% uibutton Icon and IconAlignment (R2026a Button properties): predefined
% icons, a truecolor array, an image file and an icon-only grayscale array.
bf = uifigure('Name', 'Button icons', 'Position', [20 300 640 350]);
[gx, gy] = meshgrid(linspace(0, 1, 24));
img = cat(3, gx, gy, 0.6 * ones(24));
imwrite(img, 'appui-icon.png');
aligns = {'left', 'right', 'top', 'bottom', 'center', 'leftmargin', 'rightmargin'};
icons = {'info', 'success', img, 'appui-icon.png', 'warning', 'question', 'error'};
for k = 1:7
    x = 20 + 155 * mod(k - 1, 4);
    y = 230 - 90 * floor((k - 1) / 4);
    b = uibutton(bf, 'Text', aligns{k}, 'Icon', icons{k}, 'IconAlignment', aligns{k}, 'Position', [x y 145 70]);
    assert(strcmp(b.IconAlignment, aligns{k}));
    if k == 4
        assert(strcmp(b.Icon, 'appui-icon.png'));
    end
end
gray = uibutton(bf, 'Text', '', 'Icon', repmat(linspace(0, 1, 16), 16, 1), 'Position', [485 140 145 70]);
assert(isequal(size(gray.Icon), [16 16]) && strcmp(gray.IconAlignment, 'left'));
% SVG Icon files, drawn by the same raster path, and an image array larger
% than the renderer bound (scaled down to fit).
fid = fopen('appui-check.svg', 'w');
fprintf(fid, '%s', '<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32"><circle cx="16" cy="16" r="14" fill="#16a34a"/><path d="M9 16.5l4.5 4.5 9.5-10" stroke="#ffffff" stroke-width="3" fill="none" stroke-linecap="round" stroke-linejoin="round"/></svg>');
fclose(fid);
fid = fopen('appui-text.svg', 'w');
fprintf(fid, '%s', '<svg xmlns="http://www.w3.org/2000/svg" width="48" height="28"><rect x="1" y="1" width="46" height="26" rx="6" fill="#2563eb"/><text x="24" y="19" text-anchor="middle" font-family="sans-serif" font-size="13" font-weight="600" fill="#ffffff">SVG</text></svg>');
fclose(fid);
svgCheck = uibutton(bf, 'Text', 'svg', 'Icon', 'appui-check.svg', 'Position', [20 50 145 70]);
assert(strcmp(svgCheck.Icon, 'appui-check.svg'));
uibutton(bf, 'Text', 'svg text', 'Icon', 'appui-text.svg', 'IconAlignment', 'top', 'Position', [175 50 145 70]);
[lx, ly] = meshgrid(linspace(0, 1, 400), linspace(0, 1, 300));
large = cat(3, lx, 1 - ly, 0.5 * ones(300, 400));
big = uibutton(bf, 'Text', 'large', 'Icon', large, 'Position', [330 50 145 70]);
assert(isequal(size(big.Icon), [300 400 3]));
failed = false;
try
    uibutton(bf, 'Icon', 'none');
catch
    failed = true;
end
assert(failed);
drawnow;
disp('app-controls-native-icons');
% The default look in both Figure themes: filled, outline, pressed and
% disabled buttons; text, placeholder and disabled edit fields; check boxes
% and a tab strip.
themes = {'light', 'dark'};
for k = 1:2
    sf = uifigure('Name', ['Style ' themes{k}], 'Position', [20 + 470 * (k - 1), 560, 460, 200], 'Theme', themes{k});
    uibutton(sf, 'Text', 'Run', 'Position', [20 150 80 30]);
    uibutton(sf, 'state', 'Text', 'Hold', 'Position', [110 150 80 30]);
    uibutton(sf, 'state', 'Text', 'Held', 'Value', true, 'Position', [200 150 80 30]);
    uibutton(sf, 'Text', 'Disabled', 'Enable', 'off', 'Position', [290 150 100 30]);
    uieditfield(sf, 'Value', 'notes', 'Position', [20 110 130 30]);
    uieditfield(sf, 'Placeholder', 'Search', 'Position', [160 110 130 30]);
    uieditfield(sf, 'Value', 'locked', 'Enable', 'off', 'Position', [300 110 130 30]);
    uicheckbox(sf, 'Text', 'Show grid', 'Value', true, 'Position', [20 75 120 22]);
    uicheckbox(sf, 'Text', 'Locked', 'Enable', 'off', 'Position', [150 75 120 22]);
    stg = uitabgroup(sf, 'Position', [20 10 420 56]);
    uitab(stg, 'Title', 'Data');
    uitab(stg, 'Title', 'Plot');
    uitab(stg, 'Title', 'Limits');
end
drawnow;
disp('app-controls-native-style');
form = uifigure('Name', 'Sensor setup', 'Position', [700 330 420 300]);
fm = uimenu(form, 'Text', 'File');
uimenu(fm, 'Text', 'Open...');
uimenu(fm, 'Text', 'Save');
hm = uimenu(form, 'Text', 'Help');
uimenu(hm, 'Text', 'About');
fg = uigridlayout(form, [5 2], 'RowHeight', {22, 22, 22, 22, '1x'}, 'ColumnWidth', {110, '1x'});
uilabel(fg, 'Text', 'Sensor name');
nameField = uieditfield(fg, 'Value', 'Accelerometer A');
uilabel(fg, 'Text', 'Sample rate (Hz)');
rateField = uieditfield(fg, 'numeric', 'Value', 1000);
uilabel(fg, 'Text', 'Filtering');
filterBox = uicheckbox(fg, 'Text', 'Low-pass at 100 Hz', 'Value', true);
uilabel(fg, 'Text', '');
applyButton = uibutton(fg, 'Text', 'Apply');
assert(isequal(nameField.Parent, fg) && rateField.Value == 1000 && filterBox.Value);
assert(strcmp(applyButton.Text, 'Apply'));
drawnow;
disp('app-controls-native-form');
if holdSeconds > 0
    pause(holdSeconds);
end
tg.SelectedTab = t2;
delete(lbl);
assert(~isvalid(lbl) && isempty(findobj(fig, 'Tag', 'gainLabel')));
open(cm, 150, 360);
figure(f2);
plot(1:10, (1:10).^2);
drawnow;
disp('app-controls-native-updated');
if holdSeconds > 0
    pause(holdSeconds);
end
close(f2);
close(form);
close(fig);
disp('app-controls-native-ok');
