use super::*;

#[test]
fn pool_ranges_leave_one_worker_for_the_job() {
    let mut settings = BatchJobSettings::default();
    assert_eq!(settings.pool_range(Some(8)).unwrap(), None);
    settings.set_pool(&Value::Num(3.0)).unwrap();
    assert!(settings.is_explicit());
    assert_eq!(settings.pool_range(Some(4)).unwrap(), Some([3, 3]));
    assert_eq!(
        settings.pool_range(Some(3)).unwrap_err().identifier(),
        Some("RunMat:batch:InsufficientWorkers")
    );
    let range = Value::Tensor(runmat_value::Tensor::new(vec![2.0, 40.0], vec![1, 2]).unwrap());
    settings.set_pool(&range).unwrap();
    assert_eq!(settings.pool_range(Some(8)).unwrap(), Some([2, 7]));
    for invalid in [Value::Num(-1.0), Value::Num(0.5), Value::Num(2001.0)] {
        assert_eq!(
            settings.set_pool(&invalid).unwrap_err().identifier(),
            Some("RunMat:batch:InvalidPool")
        );
    }
    settings.set_pool(&Value::Num(0.0)).unwrap();
    assert_eq!(settings.pool_range(Some(1)).unwrap(), None);
    // `[0 max]` with no spare worker runs the job without a pool.
    settings
        .set_pool(&Value::Tensor(
            runmat_value::Tensor::new(vec![0.0, 2.0], vec![1, 2]).unwrap(),
        ))
        .unwrap();
    assert_eq!(settings.pool_range(Some(1)).unwrap(), None);
    assert_eq!(settings.pool_range(Some(4)).unwrap(), Some([1, 2]));
}

#[test]
fn job_environment_holds_named_variables_and_the_job_path() {
    let captured = runmat_execution::EnvironmentSnapshot::new(vec![
        ("HOME".into(), "/home/u".into()),
        ("RUNMAT_PATH".into(), "/client/a".into()),
    ])
    .unwrap();
    let settings = ResolvedBatchJobSettings {
        current_folder: "/work".into(),
        environment: vec![("JOBVAR".into(), "1".into()), ("HOME".into(), "/h".into())],
        job_path: "/extra".into(),
        capture_diary: true,
        pool: None,
        task_hooks: Vec::new(),
    };
    let value = |env: &runmat_execution::EnvironmentSnapshot, name: &str| {
        env.entries()
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.clone())
    };
    let env = settings.environment_for(&captured).unwrap();
    assert_eq!(value(&env, "RUNMAT_PATH").as_deref(), Some("/extra"));
    assert_eq!(value(&env, "JOBVAR").as_deref(), Some("1"));
    assert_eq!(value(&env, "HOME").as_deref(), Some("/h"));
    let env = ResolvedBatchJobSettings {
        job_path: String::new(),
        ..settings.clone()
    }
    .environment_for(&captured)
    .unwrap();
    assert_eq!(value(&env, "RUNMAT_PATH"), None);
    assert_eq!(settings.console_for(None), Some(DIARY_LIMITS));
    let host = runmat_execution::console::ConsoleLimits {
        max_records: 7,
        max_text_bytes: 70,
    };
    assert_eq!(settings.console_for(Some(host)), Some(host));
    let no_diary = ResolvedBatchJobSettings {
        capture_diary: false,
        ..settings.clone()
    };
    assert_eq!(no_diary.console_for(Some(host)), None);
}

#[test]
fn virtual_rooted_client_folders_name_absolute_host_folders() {
    // A memory or pinned-input client's folder is spelled `/` or
    // `/project` on every host; the local worker needs an absolute folder.
    for virtual_folder in ["/", "/project", "/project/sub"] {
        let host = host_job_folder(Path::new(virtual_folder)).unwrap();
        assert!(host.is_absolute(), "{virtual_folder} -> {}", host.display());
        if cfg!(windows) {
            // The current drive's root, then the same components.
            let mut components = host.components();
            assert!(matches!(
                components.next(),
                Some(std::path::Component::Prefix(_))
            ));
            assert_eq!(
                components.as_path(),
                Path::new(&virtual_folder.replace('/', "\\"))
            );
        } else {
            assert_eq!(host, Path::new(virtual_folder));
        }
    }
    #[cfg(windows)]
    {
        let host = host_job_folder(Path::new(r"\project")).unwrap();
        assert!(host.is_absolute() && host.ends_with("project"));
        for absolute in [r"C:\work", r"\\server\share\work"] {
            assert_eq!(
                host_job_folder(Path::new(absolute)).unwrap(),
                Path::new(absolute)
            );
        }
    }
    let relative = host_job_folder(Path::new("work")).unwrap();
    assert_eq!(relative, Path::new("work"));
}

#[test]
fn option_values_are_validated() {
    let mut settings = BatchJobSettings::default();
    assert!(settings.set_current_folder(&Value::Num(1.0)).is_err());
    assert!(settings.set_current_folder(&Value::from("/tmp")).is_ok());
    assert!(settings
        .set_environment_variables(&Value::from("A=B"))
        .is_err());
    assert!(settings
        .set_environment_variables(&Value::from("HOME"))
        .is_ok());
    assert!(settings.set_auto_add_client_path(&Value::Num(2.0)).is_err());
    assert!(settings
        .set_auto_add_client_path(&Value::Bool(false))
        .is_ok());
    assert!(!settings.auto_add_client_path);
}
