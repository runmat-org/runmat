use std::rc::Rc;

use runmat_runtime::context::{RuntimePreferenceService, RuntimeUserPathService};

use super::RunMatSession;

impl RunMatSession {
    /// Replace the host-supplied application settings authority before first
    /// source resolution. Both preference and user-path ports receive the
    /// same owner; no project filesystem or implicit session fallback is used.
    pub fn install_application_settings<T>(&mut self, service: Rc<T>) -> anyhow::Result<()>
    where
        T: RuntimePreferenceService + RuntimeUserPathService + 'static,
    {
        if self.user_path_hydrated || self.is_executing {
            anyhow::bail!("application settings must be installed before first execution");
        }
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_preferences(service.clone())
            .with_user_path(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
        Ok(())
    }

    /// Select the installation-scoped settings document that holds
    /// `InstallationValue` layers. Hosts install it before first execution;
    /// without one, installation values are absent and cannot be written.
    pub fn install_installation_settings(
        &mut self,
        service: Rc<dyn RuntimePreferenceService>,
    ) -> anyhow::Result<()> {
        if self.user_path_hydrated || self.is_executing {
            anyhow::bail!("installation settings must be installed before first execution");
        }
        let ports = self
            .runtime_context
            .service_ports()
            .clone()
            .with_installation_settings(service);
        self.runtime_context = self.runtime_context.clone().with_service_ports(ports);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use runmat_runtime::context::IsolatedMemoryPreferenceService;

    fn execute(session: &mut RunMatSession, source: &str) {
        let request = crate::abi::ExecutionRequest::for_source(
            crate::abi::SourceInput::Text {
                name: "<application-settings-test>".into(),
                text: source.into(),
            },
            session.compat_mode(),
            crate::abi::HostExecutionPolicy::default(),
            session.workspace_handle(),
        );
        let outcome = futures::executor::block_on(session.execute_request(request))
            .result
            .expect("public engine execution");
        assert!(
            outcome
                .diagnostics
                .iter()
                .all(|diagnostic| diagnostic.severity != crate::abi::DiagnosticSeverity::Error),
            "unexpected runtime diagnostics: {:?}",
            outcome.diagnostics
        );
    }

    #[test]
    fn settings_echo_disp_and_fieldnames_list_the_live_hierarchy() {
        let mut session = RunMatSession::with_options(false, false).expect("session");
        session.set_compat_mode(runmat_parser::CompatMode::RunMat);
        session
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .unwrap();
        execute(
            &mut session,
            r#"
                s = settings();
                g = addGroup(s, 'tool');
                x = addSetting(g, 'MaxWidth', 'PersonalValue', 75);
                x.TemporaryValue = 80;
                shown = evalc('s.tool.MaxWidth');
                assert(contains(shown, "Setting 'tool.MaxWidth' with properties:"));
                assert(contains(shown, "          ActiveValue: 80"));
                assert(contains(shown, "        PersonalValue: 75"));
                assert(contains(shown, "    InstallationValue: <no value>"));
                listed = evalc('disp(s)');
                assert(contains(listed, "    tool: [1×1 SettingsGroup]"));
                names = fieldnames(g);
                assert(isequal(names, {'MaxWidth'}));
            "#,
        );
    }

    #[test]
    fn installation_layer_follows_reference_precedence_and_lifetime() {
        let installation = Rc::new(IsolatedMemoryPreferenceService::new());
        let mut session = RunMatSession::with_options(false, false).expect("session");
        session.set_compat_mode(runmat_parser::CompatMode::RunMat);
        session
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .unwrap();
        session
            .install_installation_settings(installation.clone())
            .unwrap();
        // R2026a clearInstallationValue / hasInstallationValue / Setting
        // references: temporary, then personal, then installation, then factory.
        execute(
            &mut session,
            r#"
                s = settings();
                g = addGroup(s, 'editorlike');
                x = addSetting(g, 'MaxWidth');
                assert(~hasInstallationValue(x));
                assert(~hasActiveValue(x));
                x.InstallationValue = 80;
                assert(hasInstallationValue(x));
                assert(hasActiveValue(x));
                assert(x.InstallationValue == 80);
                assert(x.ActiveValue == 80);
                x.PersonalValue = 70;
                assert(x.ActiveValue == 70);
                x.TemporaryValue = 60;
                assert(x.ActiveValue == 60);
                shown = evalc('s.editorlike.MaxWidth');
                assert(contains(shown, "    InstallationValue: 80"));
                assert(contains(shown, "         FactoryValue: <no value>"));
                clearTemporaryValue(x);
                clearPersonalValue(x);
                assert(x.ActiveValue == 80);
                x.InstallationValue = 81;
                assert(x.ActiveValue == 81);
                clearInstallationValue(x);
                assert(~hasInstallationValue(x));
                assert(~hasActiveValue(x));
                caught = false;
                try
                    clearInstallationValue(x);
                catch
                    caught = true;
                end
                assert(caught);
                x.InstallationValue = 90;
                ro = addSetting(g, 'Fixed', 'PersonalValue', 1, 'ReadOnly', true);
                ro.InstallationValue = 2;
                assert(ro.InstallationValue == 2);
                assert(ro.ActiveValue == 1);
            "#,
        );
        drop(session);

        // Installation values persist in the installation document, which a
        // later session with a different personal document still sees.
        let mut later = RunMatSession::with_options(false, false).expect("later session");
        later.set_compat_mode(runmat_parser::CompatMode::RunMat);
        later
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .unwrap();
        later.install_installation_settings(installation).unwrap();
        execute(
            &mut later,
            r#"
                s = settings();
                g = addGroup(s, 'editorlike');
                x = addSetting(g, 'MaxWidth');
                assert(x.InstallationValue == 90);
                assert(x.ActiveValue == 90);
            "#,
        );
    }

    #[test]
    fn settings_reject_root_settings_and_list_children_in_creation_order() {
        let mut session = RunMatSession::with_options(false, false).expect("session");
        session.set_compat_mode(runmat_parser::CompatMode::RunMat);
        session
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .unwrap();
        execute(
            &mut session,
            r#"
                s = settings();
                caught = false;
                try
                    addSetting(s, 'Loose');
                catch err
                    caught = contains(err.message, 'root settings group');
                end
                assert(caught);
                addGroup(s, 'mysettings');
                addGroup(s, 'mytest');
                addGroup(s, 'alpha');
                names = fieldnames(s);
                assert(isequal(names, {'matlab'; 'mysettings'; 'mytest'; 'alpha'}));
                shown = evalc('s');
                order = strfind(shown, 'mysettings') < strfind(shown, 'alpha');
                assert(order);
            "#,
        );
    }

    #[test]
    fn isolated_authority_serves_both_ports_across_real_sessions_and_hydration() {
        let _serial = runmat_filesystem::provider_override_lock();
        let root = "/settings-example";
        let _provider = runmat_filesystem::replace_provider(std::sync::Arc::new(
            runmat_filesystem::MemoryFsProvider::with_current_dir(root),
        ));
        runmat_filesystem::set_current_dir(root).expect("select fixture current directory");
        let shared = Rc::new(IsolatedMemoryPreferenceService::new());
        let validator_file = format!("{root}/checkSettingLimit.m");
        let write_validator = |body: &str| {
            futures::executor::block_on(runmat_filesystem::write_async(
                &validator_file,
                body.as_bytes(),
            ))
            .expect("write selected validator source");
        };
        write_validator("function checkSettingLimit(x)\nassert(x < 10);\nend\n");

        let mut first = RunMatSession::with_options(false, false).expect("first session");
        first.set_compat_mode(runmat_parser::CompatMode::RunMat);
        assert!(!first.user_path_hydrated);
        first.install_application_settings(shared.clone()).unwrap();
        assert!(first
            .runtime_context
            .service_ports()
            .preferences()
            .is_some());
        assert!(first.runtime_context.service_ports().user_path().is_some());
        execute(
            &mut first,
            "setpref('Example', 'Value', 7); userpath('relative/MiXeD');",
        );
        assert!(first.user_path_hydrated);
        assert!(first
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .is_err());
        execute(
            &mut first,
            "assert(getpref('Example', 'Value') == 7); assert(strcmp(userpath(), 'relative/MiXeD'));",
        );
        execute(
            &mut first,
            "s = settings(); g = addGroup(s, 'reopen'); x = addSetting(g, 'Limit', 'ValidationFcn', @checkSettingLimit, 'PersonalValue', 7); assert(x.ActiveValue == 7);",
        );
        drop(first);

        // The reopened engine must select and compile the current validator file.
        write_validator(
            "function checkSettingLimit(x)\nif x < 10\nerror('RunMat:SettingFixture:TooSmall', 'Limit must be at least 10');\nend\nend\n",
        );

        let mut later = RunMatSession::with_options(false, false).expect("later session");
        later.set_compat_mode(runmat_parser::CompatMode::RunMat);
        later.install_application_settings(shared).unwrap();
        assert!(!later.user_path_hydrated);
        execute(
            &mut later,
            "assert(getpref('Example', 'Value') == 7); assert(strcmp(userpath(), 'relative/MiXeD'));",
        );
        execute(
            &mut later,
            r#"
                s = settings(); x = s.reopen.Limit;
                assert(x.ActiveValue == 7);
                caught = false;
                try
                    x.PersonalValue = 5;
                catch err
                    caught = strcmp(err.identifier, 'RunMat:SettingFixture:TooSmall');
                end
                assert(caught);
                assert(x.ActiveValue == 7);
                x.PersonalValue = 17;
                assert(x.ActiveValue == 17);
            "#,
        );
        assert!(later.user_path_hydrated);
        let expected = std::path::Path::new(root).join("relative/MiXeD");
        assert!(later
            .runtime_context
            .search_path()
            .unwrap()
            .current_string()
            .starts_with(expected.to_str().unwrap()));
        drop(later);

        let mut independent =
            RunMatSession::with_options(false, false).expect("independent session");
        independent.set_compat_mode(runmat_parser::CompatMode::RunMat);
        independent
            .install_application_settings(Rc::new(IsolatedMemoryPreferenceService::new()))
            .unwrap();
        execute(
            &mut independent,
            "assert(ispref('Example', 'Value') == 0); assert(strcmp(userpath(), 'relative/MiXeD') == 0);",
        );
        assert!(independent.user_path_hydrated);
    }
}
