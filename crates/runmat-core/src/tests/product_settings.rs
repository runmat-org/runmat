//! Product settings under `matlab.*` (R2026a reference pages
//! matlab.commandwindow-settings, matlab.general-settings,
//! matlab.fonts-settings and matlab.editor-settings): the factory base layer,
//! `format` in both directions, `save` defaults and `rng default`.

use super::*;
use runmat_runtime::context::IsolatedMemoryPreferenceService;
use std::rc::Rc;

fn session_with(personal: Rc<IsolatedMemoryPreferenceService>) -> RunMatSession {
    let mut session = RunMatSession::with_options(false, false).expect("session init");
    session.set_compat_mode(crate::CompatMode::RunMat);
    session.install_application_settings(personal).unwrap();
    session
}

fn run(session: &mut RunMatSession, text: &str) {
    let outcome = block_on(session.execute_request(crate::abi::ExecutionRequest::for_source(
        crate::abi::SourceInput::Text {
            name: "<product settings>".into(),
            text: text.into(),
        },
        crate::CompatMode::RunMat,
        crate::abi::HostExecutionPolicy::default(),
        session.workspace_handle(),
    )))
    .result
    .unwrap_or_else(|error| panic!("request failed: {text}\n{error:?}"));
    assert!(
        outcome
            .diagnostics
            .iter()
            .all(|diagnostic| diagnostic.severity != crate::abi::DiagnosticSeverity::Error),
        "{text}\n{:?}",
        outcome.diagnostics
    );
}

#[test]
fn factory_layer_publishes_the_four_documented_groups() {
    let mut session = session_with(Rc::new(IsolatedMemoryPreferenceService::new()));
    run(
        &mut session,
        r#"
            s = settings();
            names = fieldnames(s);
            assert(isequal(names(1), {'matlab'}));
            assert(isequal(fieldnames(s.matlab), {'fonts'; 'general'; 'commandwindow'; 'editor'}));
            assert(isequal(fieldnames(s.matlab.commandwindow), {'NumericFormat'; 'DisplayLineSpacing'; 'UseEightyColumnDisplayWidth'}));
            nf = s.matlab.commandwindow.NumericFormat;
            assert(hasFactoryValue(nf));
            assert(isequal(nf.FactoryValue, 'short'));
            assert(isequal(nf.ActiveValue, 'short'));
            assert(hasActiveValue(nf));
            assert(~hasPersonalValue(nf));
            assert(isequal(s.matlab.general.matfile.SaveFormat.FactoryValue, "v7"));
            assert(s.matlab.general.matfile.EnableCompression.FactoryValue);
            assert(isequal(s.matlab.general.randomnumbers.DefaultAlgorithm.FactoryValue, "twister"));
            assert(s.matlab.general.randomnumbers.DefaultSeed.FactoryValue == 0);
            assert(s.matlab.general.windows.AutoCollapse.FactoryValue);
            assert(isequal(s.matlab.fonts.editor.title.Color.FactoryValue, [213 80 0 1]));
            assert(isequal(s.matlab.fonts.editor.heading2.Size.FactoryValue, '17px'));
            assert(s.matlab.fonts.codefont.Size.FactoryValue == 10);
            assert(s.matlab.editor.language.matlab.comments.MaxWidth.FactoryValue == 75);
            assert(isequal(s.matlab.editor.export.pagesetup.latex.Margins.FactoryValue, [134 125 134 120]));
            assert(~hasFactoryValue(s.matlab.editor.OtherEditor));
            assert(~hasActiveValue(s.matlab.editor.export.pdf.FigureFormat));
            shown = evalc('s.matlab.editor.language.matlab.comments.MaxWidth');
            assert(contains(shown, "Setting 'matlab.editor.language.matlab.comments.MaxWidth' with properties:"));
            assert(contains(shown, "FactoryValue: 75"));
            % Editor and font settings validate their documented values.
            s.matlab.editor.language.matlab.comments.MaxWidth.TemporaryValue = 80;
            assert(s.matlab.editor.language.matlab.comments.MaxWidth.ActiveValue == 80);
            s.matlab.fonts.editor.code.Style.TemporaryValue = ["bold","italic"];
            s.matlab.fonts.editor.code.Size.TemporaryValue = '26px';
            s.matlab.fonts.editor.code.Color.TemporaryValue = [255 100 0 .5];
            s.matlab.fonts.codefont.Style.TemporaryValue = 1;
            s.matlab.editor.DefaultLineEnding.TemporaryValue = 'LF';
            s.matlab.editor.export.pagesetup.Margins.TemporaryValue = [10 20 30 40];
            bad = {@() setTemp(s.matlab.editor.tab.TabSize, 0), ...
                @() setTemp(s.matlab.fonts.editor.code.Size, '200px'), ...
                @() setTemp(s.matlab.fonts.editor.code.Color, [0 0 0 2]), ...
                @() setTemp(s.matlab.fonts.codefont.Style, 4), ...
                @() setTemp(s.matlab.commandwindow.NumericFormat, 'longest'), ...
                @() setTemp(s.matlab.general.randomnumbers.DefaultSeed, 2^32), ...
                @() setTemp(s.matlab.general.matfile.SaveFormat, "v8"), ...
                @() setTemp(s.matlab.editor.export.pagesetup.Margins, [1 2 3])};
            for k = 1:numel(bad)
                failed = false;
                try
                    attempt = bad{k};
                    attempt();
                catch err
                    failed = true;
                    assert(strcmp(err.identifier, 'RunMat:settings:InvalidValue'), err.identifier);
                end
                assert(failed, sprintf('case %d accepted', k));
            end
            % Product groups are not user-extensible.
            failed = false;
            try
                addSetting(s.matlab.editor, 'Mine');
            catch
                failed = true;
            end
            assert(failed);
            failed = false;
            try
                removeGroup(s.matlab, 'editor');
            catch
                failed = true;
            end
            assert(failed);
            function setTemp(setting, value)
                setting.TemporaryValue = value;
            end
        "#,
    );
}

#[test]
fn personal_values_persist_and_clear_back_to_factory() {
    let personal = Rc::new(IsolatedMemoryPreferenceService::new());
    let mut first = session_with(personal.clone());
    run(
        &mut first,
        r#"
            s = settings();
            x = s.matlab.editor.ReopenFilesOnRestart;
            x.PersonalValue = 0;
            assert(hasPersonalValue(x));
            assert(isequal(x.ActiveValue, 0));
            s.matlab.general.randomnumbers.DefaultSeed.PersonalValue = 3;
        "#,
    );
    let mut second = session_with(personal);
    run(
        &mut second,
        r#"
            s = settings();
            x = s.matlab.editor.ReopenFilesOnRestart;
            assert(isequal(x.PersonalValue, 0));
            clearPersonalValue(x);
            assert(~hasPersonalValue(x));
            assert(isequal(x.ActiveValue, true));
            % Session start selected DefaultSeed 3 with the twister generator.
            a = rand(1, 3);
            rng(3, 'twister');
            assert(isequal(a, rand(1, 3)));
            rng(0, 'twister');
            rng default;
            assert(isequal(a, rand(1, 3)));
            clearPersonalValue(s.matlab.general.randomnumbers.DefaultSeed);
            rng default;
            b = rand(1, 3);
            rng(0, 'twister');
            assert(isequal(b, rand(1, 3)));
            s.matlab.general.randomnumbers.DefaultAlgorithm.TemporaryValue = "philox";
            failed = false;
            try
                rng default;
            catch err
                failed = true;
                assert(contains(err.message, 'philox'));
            end
            assert(failed);
        "#,
    );
}

#[test]
fn format_and_command_window_settings_follow_each_other() {
    let personal = Rc::new(IsolatedMemoryPreferenceService::new());
    let mut session = session_with(personal.clone());
    run(
        &mut session,
        r#"
            s = settings();
            cw = s.matlab.commandwindow;
            format long
            assert(isequal(cw.NumericFormat.TemporaryValue, 'long'));
            assert(isequal(cw.NumericFormat.ActiveValue, 'long'));
            format loose
            assert(isequal(cw.DisplayLineSpacing.ActiveValue, 'loose'));
            format
            assert(~hasTemporaryValue(cw.NumericFormat));
            assert(~hasTemporaryValue(cw.DisplayLineSpacing));
            assert(isequal(cw.NumericFormat.ActiveValue, 'short'));
            cw.NumericFormat.TemporaryValue = 'shortE';
            shown = evalc('disp(pi)');
            assert(contains(shown, 'e+00'), shown);
            clearTemporaryValue(cw.NumericFormat);
            shown = evalc('disp(pi)');
            assert(contains(shown, '3.1416') && ~contains(shown, 'e+00'), shown);
            cw.NumericFormat.PersonalValue = 'long';
            shown = evalc('disp(pi)');
            assert(contains(shown, '3.14159265358979'), shown);
        "#,
    );
    // A new session starts with the stored personal NumericFormat.
    let mut next = session_with(personal);
    run(
        &mut next,
        r#"
            shown = evalc('disp(pi)');
            assert(contains(shown, '3.14159265358979'), shown);
            format short
            shown = evalc('disp(pi)');
            assert(contains(shown, '3.1416') && ~contains(shown, '3.14159'), shown);
        "#,
    );
}

#[test]
fn save_uses_matfile_settings_and_version_options() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path().to_str().unwrap().replace('\'', "''");
    let mut session = session_with(Rc::new(IsolatedMemoryPreferenceService::new()));
    run(
        &mut session,
        &format!(
            r#"
            dir = '{dir}';
            x = repmat(1:8, 50, 1);
            save(fullfile(dir, 'factory.mat'), 'x');
            save(fullfile(dir, 'v6.mat'), 'x', '-v6');
            save(fullfile(dir, 'plain.mat'), 'x', '-v7', '-nocompression');
            s = settings();
            s.matlab.general.matfile.EnableCompression.TemporaryValue = false;
            save(fullfile(dir, 'setting_plain.mat'), 'x');
            s.matlab.general.matfile.EnableCompression.TemporaryValue = true;
            s.matlab.general.matfile.SaveFormat.TemporaryValue = "v6";
            save(fullfile(dir, 'setting_v6.mat'), 'x');
            s.matlab.general.matfile.SaveFormat.TemporaryValue = "v7.3";
            failed = false;
            try
                save(fullfile(dir, 'v73.mat'), 'x');
            catch
                failed = true;
            end
            assert(failed);
            for name = ["factory", "v6", "plain", "setting_plain", "setting_v6"]
                loaded = load(fullfile(dir, name + ".mat"));
                assert(isequal(loaded.x, x), name);
            end
            "#
        ),
    );
    let size = |name: &str| std::fs::metadata(temp.path().join(name)).unwrap().len();
    let compressed_tag = |name: &str| {
        let bytes = std::fs::read(temp.path().join(name)).unwrap();
        u32::from_le_bytes(bytes[128..132].try_into().unwrap()) == 15
    };
    assert!(compressed_tag("factory.mat"));
    assert!(size("factory.mat") < size("v6.mat"));
    for plain in ["v6.mat", "plain.mat", "setting_plain.mat", "setting_v6.mat"] {
        assert!(!compressed_tag(plain), "{plain}");
    }
}
