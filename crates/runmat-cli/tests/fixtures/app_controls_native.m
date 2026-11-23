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
f2 = figure('Name', 'Classic controls', 'Position', [700 30 360 240]);
c1 = uicontrol(f2, 'Style', 'pushbutton', 'String', 'Plot', 'Position', [20 180 100 26]);
c2 = uicontrol(f2, 'Style', 'checkbox', 'String', 'Enabled', 'Value', 1, 'Position', [20 140 120 22]);
c3 = uicontrol(f2, 'Style', 'edit', 'String', 'value', 'Position', [20 100 120 22]);
c4 = uicontrol(f2, 'Style', 'text', 'String', 'Classic text', 'Position', [20 60 120 22]);
c5 = uicontrol(f2, 'Style', 'togglebutton', 'String', 'Toggle', 'Position', [150 180 100 26]);
assert(strcmp(class(c1), 'matlab.ui.control.UIControl') && strcmp(c1.Style, 'pushbutton'));
assert(strcmp(c2.Style, 'checkbox') && c2.Value == 1);
drawnow;
disp('app-controls-native-classic');
if holdSeconds > 0
    pause(holdSeconds);
end
tg.SelectedTab = t2;
delete(lbl);
assert(~isvalid(lbl) && isempty(findobj(fig, 'Tag', 'gainLabel')));
drawnow;
disp('app-controls-native-updated');
if holdSeconds > 0
    pause(holdSeconds);
end
close(f2);
close(fig);
disp('app-controls-native-ok');
