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
bg2 = uibuttongroup(f2, 'Title', 'Mode', 'Position', [150 10 200 110]);
r1 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Fast', 'Position', [10 50 120 22]);
r2 = uicontrol(bg2, 'Style', 'radiobutton', 'String', 'Accurate', 'Position', [10 20 120 22]);
assert(r1.Value == 1 && r2.Value == 0);
bg2.SelectedObject = r2;
assert(r1.Value == 0 && r2.Value == 1 && c6.Value == 1);
drawnow;
disp('app-controls-native-classic');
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
