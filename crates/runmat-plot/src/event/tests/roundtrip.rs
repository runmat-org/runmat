//! Figure scene round trips: lines, patches, meshes, surfaces and scatter plots.

use super::*;

#[test]
fn app_table_scene_roundtrip_preserves_bounded_literal_display() {
    use crate::plots::figure::{
        FigureKind, UiTableCellStyle, UiTableFontAngle, UiTableFontWeight,
        UiTableHorizontalClipping, UiTableIcon, UiTableIconAlignment, UiTablePresentation,
        UiTablePreviewText, UiTableRasterIcon, UiTableStyleLayer, UiTableStyleTarget,
        UiTableTextAlignment,
    };

    let figure = Figure::new_with_kind(FigureKind::Ui);
    let before = figure.retained_snapshot_bytes().unwrap();
    let literal = format!("<fixed text> {} 18446744073709551615", "x".repeat(270));
    let preview = UiTablePresentation::from_cell_previews(
        7,
        [20.0, 20.0, 400.0, 180.0],
        100_000,
        1,
        vec!["Amount".into()],
        vec![vec![UiTablePreviewText::from_literal(&literal)]],
    )
    .unwrap();
    let insertion = figure.prepare_ui_table_insertion(preview.clone()).unwrap();
    let budget = insertion.retained_snapshot_bytes();
    assert!(figure.ui_tables().is_empty());
    let mut figure = figure.clone_with_ui_table_projection(insertion);
    assert!(figure.retained_snapshot_bytes().unwrap() <= budget);
    assert!(figure.insert_ui_table(preview.clone()).is_err());
    assert!(figure.retained_snapshot_bytes().unwrap() > before);
    let legacy_scene = FigureScene::capture(&figure);
    assert_eq!(
        legacy_scene.schema_version,
        FigureScene::UI_TABLE_SCHEMA_VERSION
    );
    assert_eq!(
        legacy_scene.into_figure().unwrap().ui_tables()[0]
            .cell_style(0, 0)
            .font_weight,
        None
    );
    let table_style = UiTableStyleLayer {
        target: UiTableStyleTarget::Table,
        style: UiTableCellStyle {
            background: Some([0.1, 0.2, 0.3]),
            foreground: Some([1.0, 1.0, 1.0]),
            alignment: None,
            font_weight: Some(UiTableFontWeight::Bold),
            font_angle: None,
            horizontal_clipping: None,
            font_name: None,
            icon: None,
            icon_alignment: None,
            interpreter: None,
        },
    };
    let mut cell_style = UiTableStyleLayer {
        target: UiTableStyleTarget::Cell { row: 0, column: 0 },
        style: UiTableCellStyle {
            background: None,
            foreground: Some([0.9, 0.8, 0.7]),
            alignment: Some(UiTableTextAlignment::Right),
            font_weight: None,
            font_angle: None,
            horizontal_clipping: None,
            font_name: None,
            icon: None,
            icon_alignment: None,
            interpreter: Some(crate::plots::text_markup::TextInterpreter::Latex),
        },
    };
    figure
        .replace_ui_table_styles(7, vec![table_style.clone(), cell_style.clone()])
        .unwrap();
    let weight_only = FigureScene::capture(&figure);
    assert_eq!(
        weight_only.schema_version,
        FigureScene::UI_TABLE_FONT_WEIGHT_SCHEMA_VERSION
    );
    let mut downgraded = weight_only.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table font weight"));
    assert!(weight_only.into_figure().is_ok());
    cell_style.style.font_angle = Some(UiTableFontAngle::Italic);
    figure
        .replace_ui_table_styles(7, vec![table_style.clone(), cell_style.clone()])
        .unwrap();
    let angle_scene = FigureScene::capture(&figure);
    assert_eq!(
        angle_scene.schema_version,
        FigureScene::UI_TABLE_FONT_ANGLE_SCHEMA_VERSION
    );
    let mut downgraded = angle_scene.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_FONT_WEIGHT_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table font angle"));
    assert!(angle_scene.into_figure().is_ok());
    cell_style.style.horizontal_clipping = Some(UiTableHorizontalClipping::Left);
    figure
        .replace_ui_table_styles(7, vec![table_style.clone(), cell_style.clone()])
        .unwrap();
    let clipped = FigureScene::capture(&figure);
    assert_eq!(
        clipped.schema_version,
        FigureScene::UI_TABLE_HORIZONTAL_CLIPPING_SCHEMA_VERSION
    );
    let mut downgraded = clipped.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_FONT_ANGLE_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table horizontal clipping"));
    assert!(clipped.into_figure().is_ok());
    cell_style.style.font_name = Some("Requested family".into());
    figure
        .replace_ui_table_styles(7, vec![table_style.clone(), cell_style.clone()])
        .unwrap();
    let named = FigureScene::capture(&figure);
    assert_eq!(
        named.schema_version,
        FigureScene::UI_TABLE_FONT_NAME_SCHEMA_VERSION
    );
    let mut downgraded = named.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_HORIZONTAL_CLIPPING_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table font family"));
    assert!(named.into_figure().is_ok());
    cell_style.style.icon = Some(UiTableIcon::Warning);
    cell_style.style.icon_alignment = Some(UiTableIconAlignment::RightMargin);
    figure
        .replace_ui_table_styles(7, vec![table_style.clone(), cell_style.clone()])
        .unwrap();
    let expected = UiTableCellStyle {
        background: table_style.style.background,
        font_weight: table_style.style.font_weight,
        ..cell_style.style
    };
    let before_refusal = figure.ui_tables()[0].clone();
    let outside = UiTableStyleLayer {
        target: UiTableStyleTarget::Row { row: 3 },
        style: table_style.style,
    };
    assert!(figure.replace_ui_table_styles(7, vec![outside]).is_err());
    let invalid_font = UiTableStyleLayer {
        target: UiTableStyleTarget::Table,
        style: UiTableCellStyle {
            font_name: Some(
                "x".repeat(UiTablePresentation::MAX_FONT_NAME_BYTES + 1)
                    .into(),
            ),
            ..Default::default()
        },
    };
    assert!(figure
        .replace_ui_table_styles(7, vec![invalid_font])
        .is_err());
    assert_eq!(figure.ui_tables()[0], before_refusal);
    assert_eq!(figure.ui_tables()[0].cell_style(0, 0), expected);
    let scene = FigureScene::capture(&figure);
    assert_eq!(
        scene.schema_version,
        FigureScene::UI_TABLE_ICON_SCHEMA_VERSION
    );
    let mut downgraded = scene.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_FONT_NAME_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table icons"));
    let content = serde_json::to_vec(&scene).unwrap();
    let reopened: FigureScene = serde_json::from_slice(&content).unwrap();
    let mut reopened = reopened.into_figure().unwrap();
    assert_eq!(reopened.ui_tables(), &[before_refusal]);
    assert_eq!(reopened.ui_tables()[0].cell_style(0, 0), expected);
    assert!(reopened.ui_tables()[0]
        .cell_text_tail(0, 0)
        .unwrap()
        .ends_with("18446744073709551615"));
    let image = std::sync::Arc::new(
        UiTableRasterIcon::from_rgba8(1, 1, Box::new([23, 42, 103, 255])).unwrap(),
    );
    assert!(UiTableRasterIcon::from_rgba8(129, 1, Box::new([])).is_err());
    assert!(UiTableRasterIcon::from_rgba8(1, 1, Box::new([23, 42, 103])).is_err());
    let raster_layer = UiTableStyleLayer {
        target: UiTableStyleTarget::Cell { row: 0, column: 0 },
        style: UiTableCellStyle {
            icon: Some(UiTableIcon::Raster(image.clone())),
            ..Default::default()
        },
    };
    reopened
        .replace_ui_table_styles(7, vec![raster_layer.clone()])
        .unwrap();
    let raster = FigureScene::capture(&reopened);
    assert_eq!(
        raster.schema_version,
        FigureScene::UI_TABLE_RASTER_ICON_SCHEMA_VERSION
    );
    let table_bytes = serde_json::to_vec(&raster.ui_tables).unwrap().len();
    let policy = |max_scene_bytes| SceneExportPolicy { max_scene_bytes };
    assert!(futures::executor::block_on(FigureScene::capture_for_export(
        &reopened,
        policy(table_bytes)
    ))
    .is_ok());
    assert_eq!(
        futures::executor::block_on(FigureScene::capture_for_export(
            &reopened,
            policy(table_bytes - 1)
        ))
        .unwrap_err()
        .kind,
        SceneExportErrorKind::BudgetExceeded
    );
    let mut app = reopened.clone();
    use crate::plots::app_control::{AppControlFrame, AppControlKind};
    let label = AppControlFrame::defaults(7, AppControlKind::Label);
    app.replace_app_control_frames(vec![label.clone()]).unwrap();
    let mixed = FigureScene::capture(&app);
    assert_eq!(
        mixed.schema_version,
        FigureScene::MIXED_APP_COMPONENT_SCHEMA_VERSION
    );
    let control_bytes = serde_json::to_vec(&mixed.app_controls).unwrap().len();
    let mixed_cap = table_bytes + control_bytes;
    let exported =
        futures::executor::block_on(FigureScene::capture_for_export(&app, policy(mixed_cap)))
            .unwrap();
    let replayed: FigureScene =
        serde_json::from_slice(&serde_json::to_vec(&exported).unwrap()).unwrap();
    let restored = replayed.into_figure().unwrap();
    assert_eq!(restored.ui_tables(), reopened.ui_tables());
    assert_eq!(restored.app_control_frames(), std::slice::from_ref(&label));
    assert_eq!(
        futures::executor::block_on(FigureScene::capture_for_export(&app, policy(mixed_cap - 1)))
            .unwrap_err()
            .kind,
        SceneExportErrorKind::BudgetExceeded
    );
    let mut invalid = mixed.clone();
    invalid.geometry_orientation_triad = false;
    assert!(invalid.into_figure().is_err());
    let mut styled_label = label.clone();
    styled_label.label_text_style.font_name = Some("Fixture Mono".into());
    let before = app.retained_snapshot_bytes().unwrap();
    app.replace_app_control_frames(vec![styled_label.clone()])
        .unwrap();
    assert!(app.retained_snapshot_bytes().unwrap() >= before + "Fixture Mono".len());
    let named_font = FigureScene::capture(&app);
    assert_eq!(
        named_font.schema_version,
        FigureScene::APP_LABEL_FONT_NAME_SCHEMA_VERSION
    );
    let from_wire: FigureScene =
        serde_json::from_slice(&serde_json::to_vec(&named_font).unwrap()).unwrap();
    assert_eq!(
        from_wire.into_figure().unwrap().app_control_frames(),
        &[styled_label]
    );
    let mut downgraded_font = named_font;
    downgraded_font.schema_version = FigureScene::MIXED_APP_COMPONENT_SCHEMA_VERSION;
    assert!(downgraded_font
        .into_figure()
        .unwrap_err()
        .contains("app label font names"));
    let mut oversized_controls = mixed.clone();
    oversized_controls.app_controls.resize(
        crate::plots::app_control::MAX_APP_CONTROLS_PER_FIGURE + 1,
        label,
    );
    assert!(serde_json::from_slice::<FigureScene>(
        &serde_json::to_vec(&oversized_controls).unwrap()
    )
    .is_err());
    let mut downgraded_mixed = mixed;
    downgraded_mixed.schema_version = FigureScene::UI_TABLE_RASTER_ICON_SCHEMA_VERSION;
    assert!(downgraded_mixed
        .into_figure()
        .unwrap_err()
        .contains("mixed app controls and tables"));
    let mut downgraded = raster.clone();
    downgraded.schema_version = FigureScene::UI_TABLE_ICON_SCHEMA_VERSION;
    assert!(downgraded
        .into_figure()
        .unwrap_err()
        .contains("app table raster icons"));
    let mut replay: FigureScene =
        serde_json::from_slice(&serde_json::to_vec(&raster).unwrap()).unwrap();
    let mut replayed = replay.clone().into_figure().unwrap();
    assert_eq!(
        replayed.ui_tables()[0].cell_style(0, 0).icon,
        Some(UiTableIcon::Raster(image))
    );
    let mut excessive_styles = serde_json::to_value(&raster).unwrap();
    excessive_styles["uiTables"][0]["styles"] = serde_json::to_value(vec![
        raster_layer;
        UiTablePresentation::MAX_STYLE_LAYERS
            + 1
    ])
    .unwrap();
    assert!(
        serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&excessive_styles).unwrap())
            .is_err()
    );
    let oversized = serde_json::json!({
        "width": 1,
        "height": 1,
        "rgba": vec![0_u8; UiTableRasterIcon::MAX_RGBA_BYTES + 1]
    });
    assert!(
        serde_json::from_slice::<UiTableRasterIcon>(&serde_json::to_vec(&oversized).unwrap())
            .is_err()
    );
    let table = replay.ui_tables[0].clone();
    replay
        .ui_tables
        .resize(UiTablePresentation::MAX_COMPONENTS + 1, table);
    assert!(serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&replay).unwrap()).is_err());
    replayed.replace_ui_table_styles(7, vec![]).unwrap();
    assert_eq!(replayed.ui_tables(), std::slice::from_ref(&preview));
    reopened.replace_ui_table_styles(7, vec![]).unwrap();
    assert_eq!(reopened.ui_tables(), std::slice::from_ref(&preview));

    use crate::plots::app_grid::GridCell;
    use crate::plots::figure::UiTableGridPlacement;
    use runmat_value::GraphicsGridChild;
    let mut grid = AppControlFrame::defaults(0, AppControlKind::GridLayout);
    grid.grid_child_order
        .push(GraphicsGridChild::UiTable(preview.id()));
    let mut table = preview;
    table.place_in_grid(UiTableGridPlacement {
        parent_slot: 0,
        cell: GridCell {
            row: [1, 2],
            column: [2, 2],
        },
    });
    let figure = Figure::new_with_kind(FigureKind::Ui);
    let edit = figure
        .prepare_grid_ui_table_insertion(table.clone(), vec![grid])
        .unwrap();
    let figure = figure.clone_with_ui_table_projection(edit);
    let mut scene = FigureScene::capture(&figure);
    assert_eq!(
        scene.schema_version,
        FigureScene::GRID_CHILD_STACKING_SCHEMA_VERSION
    );
    let wire = serde_json::to_vec(&scene).unwrap();
    let restored = serde_json::from_slice::<FigureScene>(&wire)
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(restored.ui_tables(), &[table]);
    assert_eq!(restored.app_control_frames(), figure.app_control_frames());
    scene.schema_version = FigureScene::MIXED_APP_COMPONENT_SCHEMA_VERSION;
    assert!(scene.into_figure().is_err());

    let mut figure = figure;
    let axes = figure.add_ui_axes();
    let placement = crate::plots::app_grid::AppGridPlacement {
        parent_slot: 0,
        cell: GridCell {
            row: [1, 2],
            column: [1, 1],
        },
    };
    figure.place_ui_axes_in_app_grid(axes, placement).unwrap();
    let mut scene = FigureScene::capture(&figure);
    assert_eq!(
        scene.schema_version,
        FigureScene::GRID_UI_AXES_SCHEMA_VERSION
    );
    let wire = serde_json::to_vec(&scene).unwrap();
    let restored = serde_json::from_slice::<FigureScene>(&wire)
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(restored.axes_app_grid_placement(axes), Some(placement));
    scene.schema_version = FigureScene::GRID_CHILD_STACKING_SCHEMA_VERSION;
    assert!(scene.into_figure().is_err());
}

#[test]
fn app_controls_roundtrip_without_a_runtime_receiver() {
    use crate::plots::app_control::{
        AppControlFrame, AppControlKind, AppFontWeight, AppVerticalAlignment, TabLocation,
    };
    use crate::plots::app_grid::{GridCell, GridTrack};
    use crate::plots::figure::FigureKind;

    let mut figure = Figure::new_with_kind(FigureKind::Ui);
    let before = figure.retained_snapshot_bytes().unwrap();
    let label = AppControlFrame::defaults(0, AppControlKind::Label);
    let panel = AppControlFrame::defaults(2, AppControlKind::Panel);
    let mut button = AppControlFrame::defaults(1, AppControlKind::StateButton { value: true });
    button.parent_slot = Some(panel.slot);
    let group = AppControlFrame::defaults(
        3,
        AppControlKind::TabGroup {
            location: TabLocation::Right,
            selected_slot: Some(4),
        },
    );
    let mut tab = AppControlFrame::defaults(4, AppControlKind::Tab);
    tab.parent_slot = Some(group.slot);
    let mut grid = AppControlFrame::defaults(5, AppControlKind::GridLayout);
    grid.grid.as_mut().unwrap().rows[0] = GridTrack::Fit;
    let mut placed = AppControlFrame::defaults(6, AppControlKind::Label);
    placed.parent_slot = Some(grid.slot);
    assert!(figure
        .replace_app_control_frames(vec![grid.clone(), placed.clone()])
        .is_err());
    placed.grid_cell = Some(GridCell {
        row: [1, 2],
        column: [2, 2],
    });
    assert!(figure
        .replace_app_control_frames(vec![label.clone(), label.clone()])
        .is_err());
    assert!(figure.app_control_frames().is_empty());
    assert!(figure
        .replace_app_control_frames(vec![button.clone()])
        .is_err());
    assert!(figure
        .replace_app_control_frames(vec![button.clone(), panel.clone()])
        .is_err());
    let mut leaf_as_parent = button.clone();
    leaf_as_parent.parent_slot = Some(label.slot);
    assert!(figure
        .replace_app_control_frames(vec![label.clone(), leaf_as_parent])
        .is_err());
    assert!(figure
        .replace_app_control_frames(vec![group.clone()])
        .is_err());
    let mut wrong_tab = tab.clone();
    wrong_tab.parent_slot = Some(panel.slot);
    assert!(figure
        .replace_app_control_frames(vec![panel.clone(), wrong_tab])
        .is_err());
    figure
        .replace_app_control_frames(vec![
            label.clone(),
            panel.clone(),
            button.clone(),
            group.clone(),
            tab.clone(),
            grid.clone(),
            placed.clone(),
        ])
        .unwrap();
    assert!(figure.retained_snapshot_bytes().unwrap() > before);
    let saved = FigureScene::capture(&figure);
    assert_eq!(
        saved.schema_version,
        FigureScene::APP_CONTROL_SCHEMA_VERSION
    );
    assert!(!serde_json::to_string(&saved)
        .unwrap()
        .contains("\"scrollable\""));
    let mut scrollable = saved.clone();
    scrollable
        .app_controls
        .iter_mut()
        .find(|control| control.slot == grid.slot)
        .unwrap()
        .grid
        .as_mut()
        .unwrap()
        .scrollable = true;
    assert!(scrollable
        .clone()
        .into_figure()
        .unwrap_err()
        .contains("schema version 25"));
    scrollable.schema_version = FigureScene::SCROLLABLE_GRID_SCHEMA_VERSION;
    let scrollable =
        serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&scrollable).unwrap())
            .unwrap()
            .into_figure()
            .unwrap();
    let recaptured = FigureScene::capture(&scrollable);
    assert_eq!(
        recaptured.schema_version,
        FigureScene::SCROLLABLE_GRID_SCHEMA_VERSION
    );
    assert!(
        recaptured
            .app_controls
            .iter()
            .find(|control| control.slot == grid.slot)
            .unwrap()
            .grid
            .as_ref()
            .unwrap()
            .scrollable
    );
    let legacy_wire = serde_json::to_vec(&saved).unwrap();
    assert!(!std::str::from_utf8(&legacy_wire)
        .unwrap()
        .contains("gridBackgroundFromTheme"));
    let legacy = serde_json::from_slice::<FigureScene>(&legacy_wire)
        .unwrap()
        .into_figure()
        .unwrap();
    let legacy_grid = legacy
        .app_control_frames()
        .iter()
        .find(|control| control.slot == grid.slot)
        .unwrap();
    assert_eq!(legacy_grid.grid_background(|| [255, 0, 0]), None);

    let mut themed = recaptured;
    let grid_index = themed
        .app_controls
        .iter()
        .position(|control| control.slot == grid.slot)
        .unwrap();
    themed.app_controls[grid_index].grid_background_from_theme = true;
    assert!(themed
        .clone()
        .into_figure()
        .unwrap_err()
        .contains("schema version 26"));
    themed.schema_version = FigureScene::THEMED_GRID_SCHEMA_VERSION;
    let mut ambiguous = themed.clone();
    ambiguous.app_controls[grid_index].background_color = Some([0.0; 3]);
    assert!(ambiguous.into_figure().is_err());
    let restored_theme =
        serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&themed).unwrap())
            .unwrap()
            .into_figure()
            .unwrap();
    let saved_theme = FigureScene::capture(&restored_theme);
    assert_eq!(
        saved_theme.schema_version,
        FigureScene::THEMED_GRID_SCHEMA_VERSION
    );
    let restored_grid = &saved_theme.app_controls[grid_index];
    assert_eq!(restored_grid.slot, grid.slot);
    assert_eq!(
        restored_grid.grid_background(|| [255, 0, 0]),
        Some([1.0, 0.0, 0.0])
    );
    assert_eq!(
        restored_grid.grid_background(|| [0, 0, 255]),
        Some([0.0, 0.0, 1.0])
    );
    let mut styled = saved.clone();
    styled.app_controls[0].label_text_style.vertical_alignment = AppVerticalAlignment::Top;
    styled.app_controls[0].label_text_style.italic = true;
    let err = styled.clone().into_figure().unwrap_err();
    assert!(err.contains("schema version 10"));
    styled.schema_version = FigureScene::APP_LABEL_TEXT_STYLE_SCHEMA_VERSION;
    let expected_style = styled.app_controls[0].label_text_style.clone();
    let styled = styled.into_figure().unwrap();
    let saved_style = FigureScene::capture(&styled);
    assert_eq!(
        saved_style.schema_version,
        FigureScene::APP_LABEL_TEXT_STYLE_SCHEMA_VERSION
    );
    let restored_style =
        serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&saved_style).unwrap())
            .unwrap()
            .into_figure()
            .unwrap();
    assert_eq!(
        restored_style.app_control_frames()[0].label_text_style,
        expected_style
    );
    let mut bold = saved_style;
    bold.app_controls[0].label_text_style.font_weight = AppFontWeight::Bold;
    assert!(bold
        .clone()
        .into_figure()
        .unwrap_err()
        .contains("schema version 11"));
    bold.schema_version = FigureScene::APP_LABEL_FONT_WEIGHT_SCHEMA_VERSION;
    let bold = bold.into_figure().unwrap();
    let bold = FigureScene::capture(&bold);
    assert_eq!(
        bold.schema_version,
        FigureScene::APP_LABEL_FONT_WEIGHT_SCHEMA_VERSION
    );
    let restored_bold = serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&bold).unwrap())
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(
        restored_bold.app_control_frames()[0]
            .label_text_style
            .font_weight,
        AppFontWeight::Bold
    );
    let mut with_tooltip = bold;
    with_tooltip.app_controls[0].tooltip = "First line\nSecond line".into();
    assert!(with_tooltip
        .clone()
        .into_figure()
        .unwrap_err()
        .contains("schema version 12"));
    with_tooltip.schema_version = FigureScene::APP_LABEL_TOOLTIP_SCHEMA_VERSION;
    let with_tooltip = FigureScene::capture(&with_tooltip.into_figure().unwrap());
    assert_eq!(
        with_tooltip.schema_version,
        FigureScene::APP_LABEL_TOOLTIP_SCHEMA_VERSION
    );
    let restored_tooltip =
        serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&with_tooltip).unwrap())
            .unwrap()
            .into_figure()
            .unwrap();
    assert_eq!(
        restored_tooltip.app_control_frames()[0].tooltip,
        "First line\nSecond line"
    );
    let restored = serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&saved).unwrap())
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(
        restored.app_control_frames(),
        &[label, panel, button, group, tab, grid, placed]
    );

    let check_box = AppControlFrame::defaults(0, AppControlKind::CheckBox { value: true });
    figure
        .replace_app_control_frames(vec![check_box.clone()])
        .unwrap();
    let mut scene = FigureScene::capture(&figure);
    assert_eq!(
        scene.schema_version,
        FigureScene::APP_CHECK_BOX_SCHEMA_VERSION
    );
    let restored = serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&scene).unwrap())
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(restored.app_control_frames(), &[check_box]);
    scene.schema_version = FigureScene::APP_LABEL_FONT_NAME_SCHEMA_VERSION;
    assert!(scene.into_figure().unwrap_err().contains("app check boxes"));

    let mut ordinary = Figure::new();
    let button_group = AppControlFrame::defaults(0, AppControlKind::ButtonGroup);
    let mut check_box = AppControlFrame::defaults(1, AppControlKind::CheckBox { value: true });
    check_box.parent_slot = Some(0);
    let mut grouped_label = AppControlFrame::defaults(2, AppControlKind::Label);
    grouped_label.parent_slot = Some(0);
    assert!(ordinary
        .replace_app_control_frames(vec![
            button_group.clone(),
            AppControlFrame {
                kind: AppControlKind::Panel,
                ..check_box.clone()
            },
        ])
        .is_err());
    ordinary
        .replace_app_control_frames(vec![
            button_group.clone(),
            check_box.clone(),
            grouped_label.clone(),
        ])
        .unwrap();
    let mut scene = FigureScene::capture(&ordinary);
    assert_eq!(
        scene.schema_version,
        FigureScene::APP_EXTENDED_PARENT_SCHEMA_VERSION
    );
    let restored = serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&scene).unwrap())
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(restored.kind(), FigureKind::Plot);
    assert!(restored.axes_is_live(0));
    assert_eq!(
        restored.app_control_frames(),
        &[button_group.clone(), check_box, grouped_label]
    );
    scene.schema_version = FigureScene::APP_CHECK_BOX_SCHEMA_VERSION;
    assert!(scene.into_figure().unwrap_err().contains("button group"));

    let mut styled = AppControlFrame::defaults(1, AppControlKind::StateButton { value: true });
    styled.parent_slot = Some(0);
    styled.text = "State\nButton".into();
    styled.tooltip = "Shows state".into();
    styled.label_text_style.vertical_alignment = AppVerticalAlignment::Bottom;
    ordinary
        .replace_app_control_frames(vec![button_group.clone(), styled.clone()])
        .unwrap();
    let mut scene = FigureScene::capture(&ordinary);
    assert_eq!(
        scene.schema_version,
        FigureScene::APP_BUTTON_PRESENTATION_SCHEMA_VERSION
    );
    let restored = serde_json::from_slice::<FigureScene>(&serde_json::to_vec(&scene).unwrap())
        .unwrap()
        .into_figure()
        .unwrap();
    assert_eq!(restored.app_control_frames(), &[button_group, styled]);
    scene.schema_version = FigureScene::APP_EXTENDED_PARENT_SCHEMA_VERSION;
    assert!(scene
        .into_figure()
        .unwrap_err()
        .contains("button presentation"));
}

#[test]
fn figure_scene_roundtrip_reconstructs_supported_plots() {
    use crate::plots::figure::{AxesPresentation, FigureKind};
    let legacy_scene = serde_json::to_value(FigureScene::capture(&Figure::new())).unwrap();
    assert!(legacy_scene["metadata"].get("kind").is_none());
    let legacy: FigureScene = serde_json::from_value(legacy_scene).unwrap();
    let legacy = legacy.into_figure().unwrap();
    assert_eq!(legacy.kind(), FigureKind::Plot);
    assert_eq!(
        legacy.axes_metadata(0).unwrap().presentation,
        AxesPresentation::Plot
    );

    let mut figure = Figure::new_with_kind(FigureKind::Ui);
    let app_axes = figure.add_ui_axes();
    assert_eq!(app_axes, 0);
    figure.reset_axes_properties(app_axes);
    assert_eq!(figure.add_ui_axes(), 1);
    figure.retire_axes(1);
    figure.set_subplot_grid(1, 2);
    figure.set_axes_title(app_axes, "Replay");
    figure.set_name("Roundtrip");
    figure.set_visible(false);
    figure.set_position([100.0, 100.0, 1000.0, 700.0]);
    figure.theme_mode = crate::styling::FigureThemeMode::Dark;
    let mut line = LinePlot::new(vec![0.0, 1.0], vec![1.0, 2.0]).unwrap();
    line.label = Some("line".to_string());
    figure.add_line_plot_on_axes(line, 0);
    let mut scatter = ScatterPlot::new(vec![0.0, 1.0, 2.0], vec![2.0, 3.0, 4.0]).unwrap();
    scatter.label = Some("scatter".to_string());
    figure.add_scatter_plot_on_axes(scatter, 1);

    let scene = FigureScene::capture(&figure);
    let scene: FigureScene = serde_json::from_slice(&serde_json::to_vec(&scene).unwrap()).unwrap();
    let rebuilt = scene.into_figure().expect("scene restore should succeed");
    assert_eq!(rebuilt.kind(), FigureKind::Ui);
    assert_eq!(rebuilt.axes_grid(), (1, 2));
    let app_axes = rebuilt.axes_metadata(app_axes).unwrap();
    assert_eq!(app_axes.presentation, AxesPresentation::Ui);
    assert_eq!(
        app_axes.next_plot,
        Some(crate::plots::figure::AxesNextPlot::Replace)
    );
    assert_eq!(app_axes.position, [10.0, 10.0, 400.0, 300.0]);
    assert_eq!(app_axes.units, "pixels");
    assert_eq!(
        rebuilt.axes_metadata(1).unwrap().presentation,
        AxesPresentation::Plot
    );
    assert_eq!(rebuilt.plots().count(), 2);
    assert_eq!(rebuilt.title.as_deref(), Some("Replay"));
    assert_eq!(rebuilt.name.as_deref(), Some("Roundtrip"));
    assert!(!rebuilt.number_title);
    assert!(!rebuilt.visible);
    assert_eq!(rebuilt.position, [100.0, 100.0, 1000.0, 700.0]);
    assert_eq!(rebuilt.theme_mode, crate::styling::FigureThemeMode::Dark);
}

#[test]
fn figure_scene_roundtrip_reconstructs_patch() {
    let mut figure = Figure::new();
    let mut patch = PatchPlot::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![vec![0, 1, 2]],
    )
    .unwrap();
    patch.set_label(Some("tri".into()));
    patch.set_force_3d(true);
    figure.add_patch_plot(patch);

    let scene = FigureScene::capture(&figure);
    assert_eq!(scene.schema_version, FigureScene::SCHEMA_VERSION);
    assert!(matches!(scene.plots.first(), Some(ScenePlot::Patch { .. })));
    let rebuilt = scene.into_figure().expect("patch scene restore");
    let Some(PlotElement::Patch(patch)) = rebuilt.plots().next() else {
        panic!("expected patch plot");
    };
    assert_eq!(patch.faces(), &[vec![0, 1, 2]]);
    assert_eq!(patch.label(), Some("tri"));
    assert!(patch.force_3d());
}

#[test]
fn figure_scene_rejects_invalid_schema_versions() {
    let mut scene = FigureScene::capture(&Figure::new());
    scene.schema_version = 0;
    let err = scene.clone().into_figure().expect_err("schema 0 must fail");
    assert!(err.contains("unsupported figure scene schema version 0"));

    scene.schema_version = FigureScene::SCHEMA_VERSION + 1;
    let err = scene.into_figure().expect_err("future schema must fail");
    assert!(err.contains(&format!(
        "unsupported figure scene schema version {}",
        FigureScene::SCHEMA_VERSION + 1
    )));
}

#[test]
fn figure_scene_rejects_invalid_position_metadata() {
    let mut scene = FigureScene::capture(&Figure::new());
    scene.metadata.position = Some([0.0, 0.0, 0.0, 400.0]);
    let err = scene
        .clone()
        .into_figure()
        .expect_err("zero-width position must fail");
    assert!(err.contains("Position width and height must be positive"));

    scene.metadata.position = Some([0.0, f64::NAN, 300.0, 400.0]);
    let err = scene
        .into_figure()
        .expect_err("non-finite position must fail");
    assert!(err.contains("Position values must be finite"));
}

#[test]
fn figure_scene_rejects_patch_in_older_schema() {
    let mut figure = Figure::new();
    figure.add_patch_plot(
        PatchPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![vec![0, 1, 2]],
        )
        .unwrap(),
    );

    let mut scene = FigureScene::capture(&figure);
    assert!(matches!(scene.plots.first(), Some(ScenePlot::Patch { .. })));
    scene.schema_version = 1;

    let err = scene
        .into_figure()
        .expect_err("older patch schema must fail");
    assert!(err.contains("patch plots require figure scene schema version 2"));
}

#[test]
fn figure_scene_roundtrip_preserves_mesh_plot() {
    let mut figure = Figure::new();
    let mut mesh = MeshPlot::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    mesh.set_mesh_id(Some("mesh_1".to_string()));
    mesh.set_label(Some("mesh tri".to_string()));
    mesh.set_face_alpha(0.7);
    mesh.set_edge_width(0.25);
    mesh.set_edge_mode(MeshEdgeMode::Feature);
    mesh.set_feature_edge_groups(Some(vec![3]))
        .expect("feature group should be accepted");
    mesh.set_vertex_colors(Some(vec![
        Vec4::new(0.3, 0.4, 0.5, 1.0),
        Vec4::new(0.3, 0.4, 0.5, 1.0),
        Vec4::new(0.3, 0.4, 0.5, 1.0),
    ]))
    .expect("vertex colors should be accepted");
    mesh.set_triangle_colors(Some(vec![Vec4::new(0.3, 0.4, 0.5, 1.0)]))
        .expect("triangle color should be accepted");
    mesh.set_regions(vec![MeshRegion::new(
        "region_default",
        Some("Default Region".to_string()),
        Some("mesh_default".to_string()),
        vec![MeshTriangleRange::new(0, 1)],
    )]);
    mesh.set_highlighted_region_id(Some("region_default".to_string()));
    figure.add_mesh_plot(mesh);

    let scene = FigureScene::capture(&figure);
    assert_eq!(scene.schema_version, FigureScene::SCHEMA_VERSION);
    assert!(matches!(scene.plots.first(), Some(ScenePlot::Mesh { .. })));
    let rebuilt = scene.into_figure().expect("mesh scene restore");
    let Some(PlotElement::Mesh(mesh)) = rebuilt.plots().next() else {
        panic!("expected mesh plot");
    };
    assert_eq!(mesh.mesh_id(), Some("mesh_1"));
    assert_eq!(mesh.triangles(), &[[0, 1, 2]]);
    assert_eq!(mesh.label(), Some("mesh tri"));
    assert!((mesh.face_alpha() - 0.7).abs() < f32::EPSILON);
    assert!((mesh.edge_width() - 0.25).abs() < f32::EPSILON);
    assert_eq!(mesh.edge_mode(), MeshEdgeMode::Feature);
    assert_eq!(mesh.feature_edge_groups().unwrap(), &[3]);
    assert_eq!(
        mesh.vertex_colors()
            .and_then(|colors| colors.first().copied()),
        Some(Vec4::new(0.3, 0.4, 0.5, 1.0))
    );
    assert_eq!(
        mesh.triangle_colors()
            .and_then(|colors| colors.first().copied()),
        Some(Vec4::new(0.3, 0.4, 0.5, 1.0))
    );
    assert_eq!(mesh.regions().len(), 1);
    assert_eq!(mesh.regions()[0].region_id, "region_default");
    assert_eq!(mesh.highlighted_region_id(), Some("region_default"));
}

#[test]
fn figure_scene_roundtrip_preserves_mesh_fea_overlays() {
    let mut figure = Figure::new();
    let mut mesh = MeshPlot::new(
        vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        vec![[0, 1, 2]],
    )
    .unwrap();
    mesh.set_scalar_field(Some(MeshScalarField {
        field_id: "fea.structural.von_mises".to_string(),
        label: Some("Von Mises".to_string()),
        location: MeshFieldLocation::Vertex,
        values: vec![0.0, 0.5, 1.0],
        color_limits: Some([0.0, 1.0]),
        colormap: "viridis".to_string(),
        alpha: 0.8,
    }))
    .unwrap();
    mesh.set_vector_field(Some(MeshVectorField {
        field_id: "fea.em.flux_density".to_string(),
        label: Some("Flux density".to_string()),
        location: MeshFieldLocation::Triangle,
        vectors: vec![Vec3::new(0.0, 0.0, 1.0)],
        scale: 0.25,
        stride: 1,
        color: Vec4::new(0.9, 0.7, 0.2, 1.0),
    }))
    .unwrap();
    mesh.set_deformation(Some(MeshDeformation {
        field_id: "fea.structural.displacement".to_string(),
        label: Some("Displacement".to_string()),
        displacements: vec![Vec3::ZERO, Vec3::Z, Vec3::ZERO],
        scale: 0.5,
    }))
    .unwrap();
    figure.add_mesh_plot(mesh);

    let rebuilt = FigureScene::capture(&figure)
        .into_figure()
        .expect("mesh scene restore");
    let Some(PlotElement::Mesh(mesh)) = rebuilt.plots().next() else {
        panic!("expected mesh plot");
    };
    assert_eq!(
        mesh.scalar_field().map(|field| field.field_id.as_str()),
        Some("fea.structural.von_mises")
    );
    assert_eq!(
        mesh.vector_field().map(|field| field.field_id.as_str()),
        Some("fea.em.flux_density")
    );
    assert_eq!(
        mesh.deformation().map(|field| field.field_id.as_str()),
        Some("fea.structural.displacement")
    );
}

#[test]
fn figure_scene_rejects_mesh_in_older_schema() {
    let mut figure = Figure::new();
    figure.add_mesh_plot(
        MeshPlot::new(
            vec![
                Vec3::new(0.0, 0.0, 0.0),
                Vec3::new(1.0, 0.0, 0.0),
                Vec3::new(0.0, 1.0, 0.0),
            ],
            vec![[0, 1, 2]],
        )
        .unwrap(),
    );

    let mut scene = FigureScene::capture(&figure);
    assert!(matches!(scene.plots.first(), Some(ScenePlot::Mesh { .. })));
    scene.schema_version = 2;

    let err = scene
        .into_figure()
        .expect_err("older mesh schema must fail");
    assert!(err.contains("mesh plots require figure scene schema version 3"));
}

#[test]
fn line_markers_survive_figure_scene_roundtrip() {
    let mut figure = Figure::new();
    let mut line = LinePlot::new(vec![0.0, 1.0, 2.0], vec![1.0, 3.0, 2.0]).unwrap();
    line.set_line_style(crate::plots::line::LineStyle::None);
    line.set_marker(Some(crate::plots::line::LineMarkerAppearance {
        kind: MarkerStyle::Square,
        size: 7.0,
        edge_color: Vec4::new(0.1, 0.2, 0.3, 1.0),
        face_color: Vec4::new(0.4, 0.5, 0.6, 1.0),
        filled: true,
    }));
    figure.add_line_plot(line);

    let scene = FigureScene::capture(&figure);
    let json = serde_json::to_string(&scene).unwrap();
    let rebuilt: FigureScene = serde_json::from_str(&json).unwrap();
    let rebuilt = rebuilt.into_figure().expect("figure");
    let PlotElement::Line(line) = rebuilt.plots().next().unwrap() else {
        panic!("expected line")
    };
    let marker = line.marker.as_ref().expect("marker kept");
    assert_eq!(marker.kind, MarkerStyle::Square);
    assert_eq!(marker.size, 7.0);
    assert!(marker.filled);
    assert_eq!(marker.face_color, Vec4::new(0.4, 0.5, 0.6, 1.0));
}

#[test]
fn hidden_lines_stay_out_of_the_legend_after_scene_roundtrip() {
    let mut figure = Figure::new();
    figure.add_line_plot(
        LinePlot::new(vec![0.0, 1.0], vec![0.0, 1.0])
            .unwrap()
            .with_label("shown"),
    );
    let mut hidden = LinePlot::new(vec![0.0, 1.0], vec![1.0, 0.0])
        .unwrap()
        .with_label("[1 0]");
    hidden.handle_visibility = "off".to_string();
    figure.add_line_plot(hidden);

    let json = serde_json::to_string(&FigureScene::capture(&figure)).unwrap();
    let rebuilt: FigureScene = serde_json::from_str(&json).unwrap();
    let labels: Vec<String> = rebuilt
        .into_figure()
        .expect("figure")
        .legend_entries()
        .into_iter()
        .map(|e| e.label)
        .collect();
    assert_eq!(labels, vec!["shown".to_string()]);
}

#[test]
fn figure_scene_rejects_unknown_reference_line_orientation() {
    let mut scene = FigureScene::capture(&Figure::new());
    scene.plots.push(ScenePlot::ReferenceLine {
        region: None,
        orientation: "VERTICAL".into(),
        value: 2.0,
        color_rgba: [0.1, 0.2, 0.3, 1.0],
        line_width: 1.0,
        line_style: "Solid".into(),
        label: None,
        display_name: None,
        label_orientation: "horizontal".into(),
        axes_index: 0,
        visible: true,
        color_auto: false,
    });

    let rebuilt = scene.clone().into_figure().expect("valid orientation");
    let PlotElement::ReferenceLine(line) = rebuilt.plots().next().unwrap() else {
        panic!("expected reference line")
    };
    assert!(matches!(
        line.orientation,
        ReferenceLineOrientation::Vertical
    ));

    let ScenePlot::ReferenceLine { orientation, .. } = &mut scene.plots[0] else {
        panic!("expected reference line scene plot")
    };
    *orientation = "diagonal".into();

    let err = scene
        .into_figure()
        .expect_err("unknown orientation must fail");
    assert!(err.contains("unknown reference line orientation 'diagonal'"));
}

#[test]
fn figure_scene_roundtrip_reconstructs_surface_and_scatter3() {
    let mut figure = Figure::new().with_title("Replay3D").with_subplot_grid(1, 2);
    let mut surface = SurfacePlot::new(
        vec![0.0, 1.0],
        vec![0.0, 1.0],
        vec![vec![0.0, 1.0], vec![1.0, 2.0]],
    )
    .expect("surface data should be valid");
    surface.label = Some("surface".to_string());
    figure.add_surface_plot_on_axes(surface, 0);

    let mut scatter3 = Scatter3Plot::new(vec![
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 2.0, 3.0),
        Vec3::new(2.0, 3.0, 4.0),
    ])
    .expect("scatter3 data should be valid");
    scatter3.label = Some("scatter3".to_string());
    figure.add_scatter3_plot_on_axes(scatter3, 1);

    let scene = FigureScene::capture(&figure);
    let rebuilt = scene.into_figure().expect("scene restore should succeed");
    assert_eq!(rebuilt.axes_grid(), (1, 2));
    assert_eq!(rebuilt.plots().count(), 2);
    assert_eq!(rebuilt.title.as_deref(), Some("Replay3D"));
    assert!(matches!(
        rebuilt.plots().next(),
        Some(PlotElement::Surface(_))
    ));
    assert!(matches!(
        rebuilt.plots().nth(1),
        Some(PlotElement::Scatter3(_))
    ));
}

#[test]
fn scatter3_scene_roundtrip_preserves_wide_integer_source_storage() {
    let wide = 9_007_199_254_740_993_u64;
    let shape = vec![1, 2];
    let scatter3 = Scatter3Plot::from_numeric_data(
        NumericPlotData::new(NumericStorage::U64(vec![1, wide]), shape.clone()).unwrap(),
        NumericPlotData::new(NumericStorage::I16(vec![-2, 3]), shape.clone()).unwrap(),
        NumericPlotData::new(NumericStorage::F32(vec![4.0, 5.0]), shape).unwrap(),
    )
    .unwrap();
    let mut figure = Figure::new();
    figure.add_scatter3_plot(scatter3);

    let json = serde_json::to_string(&FigureScene::capture(&figure)).unwrap();
    assert!(json.contains(&wide.to_string()));
    let rebuilt = serde_json::from_str::<FigureScene>(&json)
        .unwrap()
        .into_figure()
        .unwrap();
    let Some(PlotElement::Scatter3(scatter3)) = rebuilt.plots().next() else {
        panic!("expected scatter3")
    };
    let (x, y, z) = scatter3.source_data().expect("typed source data");
    assert_eq!(x.storage(), &NumericStorage::U64(vec![1, wide]));
    assert_eq!(y.storage(), &NumericStorage::I16(vec![-2, 3]));
    assert_eq!(z.storage(), &NumericStorage::F32(vec![4.0, 5.0]));
}

#[test]
fn figure_scene_roundtrip_preserves_line3_plot() {
    let mut figure = Figure::new();
    let line3 = Line3Plot::new(vec![0.0, 1.0], vec![1.0, 2.0], vec![2.0, 3.0])
        .unwrap()
        .with_label("Trajectory");
    figure.add_line3_plot(line3);

    let rebuilt = FigureScene::capture(&figure)
        .into_figure()
        .expect("scene restore should succeed");

    let PlotElement::Line3(line3) = rebuilt.plots().next().unwrap() else {
        panic!("expected line3")
    };
    let (x, _, z) = line3.host_xyz_f64().unwrap().unwrap();
    assert_eq!(x, vec![0.0, 1.0]);
    assert_eq!(z, vec![2.0, 3.0]);
    assert_eq!(line3.label.as_deref(), Some("Trajectory"));
}

#[test]
fn figure_scene_json_roundtrip_preserves_wide_integer_line_sources() {
    let wide = 9_007_199_254_740_993_u64;
    let x = NumericPlotData::new(NumericStorage::U64(vec![wide, wide + 1]), vec![1, 2]).unwrap();
    let y = NumericPlotData::new(NumericStorage::I64(vec![-(wide as i64), 7]), vec![1, 2]).unwrap();
    let mut figure = Figure::new();
    figure.add_line_plot(LinePlot::from_numeric_data(x, y).unwrap());

    let json = serde_json::to_string(&FigureScene::capture(&figure)).unwrap();
    let rebuilt = serde_json::from_str::<FigureScene>(&json)
        .unwrap()
        .into_figure()
        .unwrap();
    let PlotElement::Line(line) = rebuilt.plots().next().unwrap() else {
        panic!("expected line")
    };
    let (x, y) = line.source_data();
    assert_eq!(
        x.unwrap().storage(),
        &NumericStorage::U64(vec![wide, wide + 1])
    );
    assert_eq!(
        y.unwrap().storage(),
        &NumericStorage::I64(vec![-(wide as i64), 7])
    );
}

#[test]
fn figure_scene_json_roundtrip_preserves_nonfinite_native_float_sources() {
    let double_bits = [
        0x3ff8_0000_0000_0000,
        0x8000_0000_0000_0000,
        0x7ff0_0000_0000_0000,
        0xfff0_0000_0000_0000,
        0x7ff8_0000_0000_0042,
    ];
    let single_bits = [
        0x3fc0_0000,
        0x8000_0000,
        0x7f80_0000,
        0xff80_0000,
        0x7fc0_0042,
    ];
    let x = NumericPlotData::new(
        NumericStorage::F64(double_bits.map(f64::from_bits).to_vec()),
        vec![1, double_bits.len()],
    )
    .unwrap();
    let y = NumericPlotData::new(
        NumericStorage::F32(single_bits.map(f32::from_bits).to_vec()),
        vec![1, single_bits.len()],
    )
    .unwrap();
    let mut figure = Figure::new();
    figure.add_line_plot(LinePlot::from_numeric_data(x, y).unwrap());

    let scene = FigureScene::capture(&figure);
    assert_eq!(scene.schema_version, FigureScene::SCHEMA_VERSION);
    let encoded = serde_json::to_string(&scene).unwrap();
    assert!(encoded.contains(r#""f64_bits":"7ff8000000000042""#));
    assert!(encoded.contains(r#""f32_bits":"7fc00042""#));
    let rebuilt = serde_json::from_str::<FigureScene>(&encoded)
        .unwrap()
        .into_figure()
        .unwrap();
    let Some(PlotElement::Line(line)) = rebuilt.plots().next() else {
        panic!("expected line")
    };
    let (x, y) = line.source_data();
    let Some(NumericStorage::F64(x_values)) = x.map(NumericPlotData::storage) else {
        panic!("expected native double source")
    };
    let Some(NumericStorage::F32(y_values)) = y.map(NumericPlotData::storage) else {
        panic!("expected native single source")
    };
    assert_eq!(x.unwrap().shape(), &[1, double_bits.len()]);
    assert_eq!(y.unwrap().shape(), &[1, single_bits.len()]);
    assert_eq!(
        x_values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        double_bits
    );
    assert_eq!(
        y_values
            .iter()
            .map(|value| value.to_bits())
            .collect::<Vec<_>>(),
        single_bits
    );
    // Canonical bit tags stay strict. Legacy null-gap admission has its
    // own test; null is not a malformed tag under that import contract.
    assert!(serde_json::from_str::<SceneNumericStorage>(
        r#"{"dtype":"f64","values":[{"f64_bits":"not-bits"}]}"#
    )
    .is_err());

    let mut legacy_figure = Figure::new()
        .with_title("Legacy title")
        .with_labels("Time", "Value")
        .with_legend(true);
    legacy_figure.add_line_plot(
        LinePlot::from_numeric_data(
            NumericPlotData::new(NumericStorage::F64(vec![1.0, -0.0]), vec![1, 2]).unwrap(),
            NumericPlotData::new(NumericStorage::F32(vec![2.0, 3.0]), vec![1, 2]).unwrap(),
        )
        .unwrap(),
    );
    let mut legacy = FigureScene::capture(&legacy_figure);
    legacy.schema_version = 1;
    legacy.metadata.axes_metadata = None;
    let finite_legacy = serde_json::to_string(&legacy).unwrap();
    let rebuilt = serde_json::from_str::<FigureScene>(&finite_legacy)
        .unwrap()
        .into_figure()
        .expect("finite legacy scene remains readable");
    assert!(rebuilt.legend_enabled);
    assert!(rebuilt.axes_metadata(0).unwrap().legend_enabled);
    assert_eq!(rebuilt.title.as_deref(), Some("Legacy title"));
    assert_eq!(rebuilt.x_label.as_deref(), Some("Time"));
    assert_eq!(rebuilt.y_label.as_deref(), Some("Value"));
}

#[test]
fn figure_scene_json_roundtrip_preserves_wide_integer_stairs_and_stem_sources() {
    let wide = 9_007_199_254_740_993_u64;
    let source = || {
        (
            NumericPlotData::new(NumericStorage::U64(vec![wide, wide + 1]), vec![1, 2]).unwrap(),
            NumericPlotData::new(NumericStorage::I16(vec![-2, 3]), vec![1, 2]).unwrap(),
        )
    };
    let (stairs_x, stairs_y) = source();
    let (stem_x, stem_y) = source();
    let mut figure = Figure::new();
    figure.add_stairs_plot(StairsPlot::new_with_source(stairs_x, stairs_y).unwrap());
    figure.add_stem_plot(StemPlot::new_with_source(stem_x, stem_y).unwrap());

    let json = serde_json::to_string(&FigureScene::capture(&figure)).unwrap();
    assert!(json.contains(&wide.to_string()));
    let rebuilt = serde_json::from_str::<FigureScene>(&json)
        .unwrap()
        .into_figure()
        .unwrap();
    let plots = rebuilt.plots().collect::<Vec<_>>();
    let PlotElement::Stairs(stairs) = plots[0] else {
        panic!("expected stairs")
    };
    let PlotElement::Stem(stem) = plots[1] else {
        panic!("expected stem")
    };
    assert_eq!(
        stairs.x_source.as_ref().unwrap().storage(),
        &NumericStorage::U64(vec![wide, wide + 1])
    );
    assert_eq!(
        stairs.y_source.as_ref().unwrap().storage(),
        &NumericStorage::I16(vec![-2, 3])
    );
    assert_eq!(
        stem.x_source.as_ref().unwrap().storage(),
        &NumericStorage::U64(vec![wide, wide + 1])
    );
    assert_eq!(
        stem.y_source.as_ref().unwrap().storage(),
        &NumericStorage::I16(vec![-2, 3])
    );
}

#[test]
fn figure_scene_json_roundtrip_preserves_wide_integer_quiver_sources() {
    let wide = 9_007_199_254_740_993_u64;
    let i16_data =
        |values: Vec<i16>| NumericPlotData::new(NumericStorage::I16(values), vec![1, 2]).unwrap();
    let u = NumericPlotData::new(NumericStorage::U64(vec![wide, wide + 2]), vec![1, 2]).unwrap();
    let quiver = QuiverPlot::from_numeric_data(
        i16_data(vec![0, 1]),
        i16_data(vec![2, 3]),
        u,
        i16_data(vec![4, 5]),
    )
    .unwrap();
    let mut figure = Figure::new();
    figure.add_quiver_plot(quiver);

    let json = serde_json::to_string(&FigureScene::capture(&figure)).unwrap();
    let rebuilt = serde_json::from_str::<FigureScene>(&json)
        .unwrap()
        .into_figure()
        .unwrap();
    let PlotElement::Quiver(quiver) = rebuilt.plots().next().unwrap() else {
        panic!("expected quiver")
    };
    let (_, _, _, u, _, _) = quiver.source_data().expect("quiver source data");
    assert_eq!(u.storage(), &NumericStorage::U64(vec![wide, wide + 2]));
}
