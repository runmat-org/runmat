function menu_context_r2026a_probe(logPath)
% Save the event data from actual R2026a UI input to a new JSON-lines file.
% Pass an output path in a disposable qualification directory.
% Right-click the push button, the table body and header, the blank panel,
% and the plotted Line. Select the displayed item each time. Then focus the
% button by clicking it and use Shift+F10; select the displayed item again.
% Finally press each Open button and select the displayed item.

assert(strcmp(version('-release'), '2026a'), 'Use MATLAB R2026a');
assert(~isfile(logPath), 'Choose a fresh report path');

fig = uifigure('Name', 'R2026a ContextMenu event probe', ...
    'Position', [120 110 690 460]);
panel = uipanel(fig, 'Title', 'Panel', 'Position', [35 35 265 135]);
button = uibutton(panel, 'Text', 'Right-click or Shift+F10', ...
    'Position', [24 42 190 32]);
tabular = uitable(fig, 'Data', [11 12; 21 22; 31 32], ...
    'ColumnName', {'First', 'Second'}, 'Position', [35 212 265 198]);
ax = uiaxes(fig, 'Position', [346 67 300 330]);
trace = plot(ax, [1 2 3], [2 4 3], 'LineWidth', 4);
title(ax, 'Right-click directly on the Line');

assigned = install(button, 'nested-button');
install(tabular, 'table');
install(panel, 'blank-panel');
install(trace, 'line-in-uiaxes');
unassigned = install([], 'unassigned');
uibutton(panel, 'Text', 'Open assigned', 'Position', [10 8 108 24], ...
    'ButtonPushedFcn', @(~, ~) openRecorded(assigned, true));
uibutton(panel, 'Text', 'Open unassigned', 'Position', [125 8 125 24], ...
    'ButtonPushedFcn', @(~, ~) openRecorded(unassigned, false));
append(struct('operation', 'begin', 'release', version('-release'), ...
    'host', computer, 'rootUnits', get(groot, 'Units'), ...
    'monitorPositions', get(groot, 'MonitorPositions'), ...
    'screenPixelsPerInch', get(groot, 'ScreenPixelsPerInch')));

    function cm = install(target, label)
        cm = uicontextmenu(fig);
        item = uimenu(cm, 'Text', ['Record ' label]);
        cm.ContextMenuOpeningFcn = @(src, evt) record('opening', label, target, cm, item, src, evt);
        item.MenuSelectedFcn = @(src, evt) record('selection', label, target, cm, item, src, evt);
        if ~isempty(target), target.ContextMenu = cm; end
    end

    function openRecorded(menu, hasAttachment)
        append(struct('operation', 'explicit-open', 'attached', hasAttachment));
        if hasAttachment
            open(menu, 315, 125);
        else
            open(menu, [315 125]);
        end
    end

    function record(kind, label, target, cm, item, source, event)
        fields = struct('operation', kind, 'label', label, ...
            'sourceClass', class(source), 'sourceIsContextMenu', isequal(source, cm), ...
            'sourceIsMenuItem', isequal(source, item), ...
            'eventClass', class(event), 'eventSize', size(event), ...
            'figurePosition', fig.Position, 'figureUnits', fig.Units, ...
            'rootUnits', get(groot, 'Units'), 'monitorPositions', get(groot, 'MonitorPositions'), ...
            'pointerLocationAtCallback', get(groot, 'PointerLocation'));
        if isobject(event) && isscalar(event)
            fields.eventProperties = properties(event);
            if isprop(event, 'Source')
                fields.eventSourceClass = class(event.Source);
                fields.eventSourceIsCallbackSource = isequal(event.Source, source);
                fields.eventSourceIsContextMenu = isequal(event.Source, cm);
                fields.eventSourceIsMenuItem = isequal(event.Source, item);
            end
            if isprop(event, 'EventName'), fields.eventName = event.EventName; end
            if isprop(event, 'ContextObject')
                fields.contextClass = class(event.ContextObject);
                fields.contextObjectMatchesClickedControl = isequal(event.ContextObject, target);
            end
            if isprop(event, 'InteractionInformation') && isobject(event.InteractionInformation)
                info = event.InteractionInformation;
                fields.interactionClass = class(info);
                fields.interactionProperties = properties(info);
                numericFields = {'Location', 'ScreenLocation', 'DisplayRow', ...
                    'DisplayColumn', 'Row', 'Column', 'RowHeader', 'ColumnHeader'};
                for k = 1:numel(numericFields)
                    field = numericFields{k};
                    if isprop(info, field), fields.(field) = info.(field); end
                end
            end
        end
        if isobject(target) && isprop(target, 'Position')
            fields.targetPosition = target.Position;
            if isprop(target, 'Units'), fields.targetUnits = target.Units; end
        end
        append(fields);
    end

    function append(fields)
        fid = fopen(logPath, 'a');
        assert(fid ~= -1, 'Cannot write the requested report file');
        cleanup = onCleanup(@() fclose(fid)); %#ok<NASGU>
        fprintf(fid, '%s\n', jsonencode(fields));
    end
end
