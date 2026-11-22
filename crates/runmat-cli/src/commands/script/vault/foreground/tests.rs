use super::*;
use clap::Parser;
use runmat_runtime::{console::ConsoleStream, context::ScriptSecretValue};
use std::cell::{Cell, RefCell};
use std::path::PathBuf;

const NAME: &str = "Fixture/Key";
const SYNTHETIC: &str = "memory-fixture-text-never-printed";
const ORDINARY: &str = "ordinary CLI output";
const TERMINAL: HostRoute = HostRoute {
    direct_terminal: true,
    diagnostic_environment: false,
};

#[derive(Default)]
struct MemoryVault(RefCell<Vec<ScriptVaultQuery>>);

impl RuntimeScriptSecretVault for MemoryVault {
    fn query(
        &self,
        name: ScriptSecretName,
        query: ScriptVaultQuery,
        _: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ScriptVaultReply, ScriptVaultError>> {
        assert!(
            name.as_str() == NAME,
            "an unchecked alias reached the provider"
        );
        self.0.borrow_mut().push(query);
        Box::pin(async move {
            match query {
                ScriptVaultQuery::Probe => Ok(ScriptVaultReply::Found),
                ScriptVaultQuery::Read => {
                    ScriptSecretValue::new(SYNTHETIC.to_owned()).map(ScriptVaultReply::Value)
                }
            }
        })
    }
}

fn invocation(file: PathBuf, cli: &Cli) -> ScriptInvocation {
    ScriptInvocation {
        script: file,
        args: cli.script_args.clone(),
        function: cli.script_function.clone(),
        emit_bytecode_path: cli.emit_bytecode.clone(),
        json: cli.script_json,
        secret_names: cli.script_secret_names.clone(),
        vault_keychain: cli.script_vault_keychain.clone(),
        fea_root: crate::cli::FeaRootArgs::default(),
        execution: cli.execution.clone(),
    }
}

#[test]
fn vault_route_rejects_nonforeground_outputs_and_remote_options() {
    let config = RunMatRuntimeConfig::default();
    for extra in [
        vec!["--json"],
        vec!["--cluster", "worker"],
        vec!["--workers", "4"],
        vec!["--artifacts-dir", "out"],
        vec!["--debug"],
        vec!["--emit-bytecode", "out"],
    ] {
        let cli = Cli::try_parse_from(
            ["runmat", "local.m", "--allow-secret", NAME]
                .into_iter()
                .chain(extra),
        )
        .unwrap();
        assert!(
            validate_route(&invocation("local.m".into(), &cli), &cli, &config, TERMINAL,).is_err()
        );
    }
    let cli = Cli::try_parse_from(["runmat", "local.m", "--allow-secret", NAME]).unwrap();
    assert!(validate_route(&invocation("-".into(), &cli), &cli, &config, TERMINAL,).is_err());
    let local = invocation("local.m".into(), &cli);
    assert!(validate_route(
        &local,
        &cli,
        &config,
        HostRoute {
            direct_terminal: false,
            ..TERMINAL
        },
    )
    .is_err());
    assert!(validate_route(
        &local,
        &cli,
        &config,
        HostRoute {
            diagnostic_environment: true,
            ..TERMINAL
        },
    )
    .is_err());
    let subcommand = Cli::try_parse_from([
        "runmat",
        "run",
        "local.m",
        "--allow-secret",
        NAME,
        "--allow-secret",
        "Other",
        "--keychain",
        "/selected",
    ])
    .unwrap();
    assert!(matches!(subcommand.command,
        Some(crate::cli::Commands::Run { ref secret_names, vault_keychain: Some(ref path), .. })
        if secret_names == &[NAME.to_owned(), "Other".to_owned()]
            && path == std::path::Path::new("/selected")));
    let shortcut = Cli::try_parse_from([
        "runmat",
        "local.m",
        "--allow-secret",
        NAME,
        "--keychain",
        "/selected",
    ])
    .unwrap();
    assert_eq!(
        invocation("local.m".into(), &shortcut)
            .vault_keychain
            .as_deref(),
        Some(std::path::Path::new("/selected"))
    );
    assert!(Cli::try_parse_from(["runmat", "local.m", "--keychain", "/selected"]).is_err());
    assert!(Cli::try_parse_from(["runmat", "run", "local.m", "--keychain", "/selected"]).is_err());
}

#[test]
fn native_vault_import_requires_an_explicit_value_pipe_and_no_value_argument() {
    let invocation = [
        "runmat",
        "script-vault-add",
        NAME,
        "--keychain",
        "/private/tmp/runmat-script-vault-11111111-1111-1111-1111-111111111111.keychain-db",
    ];
    assert!(Cli::try_parse_from(invocation).is_err());
    let cli = Cli::try_parse_from(invocation.into_iter().chain(["--stdin"])).unwrap();
    assert!(
        cli.has_script_vault_opt_in(),
        "bypass ordinary host startup"
    );
    assert!(matches!(
        cli.command,
        Some(crate::cli::Commands::ScriptVaultAdd { stdin: true, .. })
    ));
    assert!(Cli::try_parse_from(
        invocation
            .into_iter()
            .chain(["--stdin", "synthetic-argument-that-must-be-rejected",])
    )
    .is_err());
}

#[test]
fn injected_native_vault_requests_only_approved_names_and_emits_console_only() {
    let _filesystem = runmat_filesystem::provider_override_lock();
    runmat_gc::gc_test_context(|| {
        let driver = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        driver.block_on(async {
            let folder = tempfile::TempDir::new().unwrap();
            let file = folder.path().join("script.m");
            let source = format!(
                "getSecret('{NAME}')\n\
                 try\n\
                     getSecret('fixture/key');\n\
                     error('lookup should be denied');\n\
                 catch problem\n\
                     if ~strcmp(problem.identifier, 'RunMat:getSecret:Denied')\n\
                         error('unexpected lookup error');\n\
                     end\n\
                 end\n\
                 value = getSecret('{NAME}');\n\
                 if strlength(value) ~= {}\n\
                     error('the fixture was not supplied');\n\
                 end\n\
                 column = '{NAME}';\n\
                 nestedLength = strlength(getSecret(column.'));\n\
                 if nestedLength ~= {}\n\
                     error('the nested fixture was not supplied');\n\
                 end\n\
                 fprintf('{ORDINARY}\\n');\n",
                SYNTHETIC.len(),
                SYNTHETIC.len(),
            );
            std::fs::write(&file, &source).unwrap();
            let cli =
                Cli::try_parse_from(["runmat", file.to_str().unwrap(), "--allow-secret", NAME])
                    .unwrap();
            let config = RunMatRuntimeConfig::default();
            let without = execute_with_provider(
                invocation(file.clone(), &cli),
                &cli,
                &config,
                TERMINAL,
                native_vault_opener,
            )
            .await;
            let missing = "Select the dedicated script vault with --keychain PATH";
            assert!(matches!(without, Err(ref error)
                if error.to_string() == missing));
            let backend = Rc::new(MemoryVault::default());
            let opens = Rc::new(Cell::new(0));
            let select = |_: Option<PathBuf>| -> Result<VaultOpener> {
                let backend = Rc::clone(&backend);
                let opens = Rc::clone(&opens);
                Ok(Box::new(move |token| -> RuntimeServiceFuture<_> {
                    assert!(!token.is_cancelled());
                    opens.set(opens.get() + 1);
                    Box::pin(async move { Ok(backend as Rc<dyn RuntimeScriptSecretVault>) })
                }))
            };
            std::fs::write(&file, "ordinary = 1;").unwrap();
            let denied = execute_with_provider(
                invocation(file.clone(), &cli),
                &cli,
                &config,
                TERMINAL,
                select,
            )
            .await;
            assert!(denied.is_err());
            assert_eq!(opens.get(), 0);
            std::fs::write(&file, format!("result = strlength(getSecret('{NAME}'))\n")).unwrap();
            let unsuppressed = execute_with_provider(
                invocation(file.clone(), &cli),
                &cli,
                &config,
                TERMINAL,
                select,
            )
            .await;
            assert!(unsuppressed.is_err());
            assert_eq!(
                opens.get(),
                0,
                "unproved output must fail before opening the vault"
            );
            std::fs::write(&file, &source).unwrap();
            let streams =
                execute_with_provider(invocation(file, &cli), &cli, &config, TERMINAL, select)
                    .await
                    .unwrap_or_else(|_| panic!("approved CLI fixture did not complete"));
            assert_eq!(opens.get(), 1);
            // No assertion formats the stream data, even on regression.
            assert!(
                streams.len() == 2
                    && streams
                        .iter()
                        .zip(["************", ORDINARY])
                        .all(|(entry, expected)| {
                            entry.stream == ConsoleStream::Stdout
                                && entry.text.strip_suffix('\n') == Some(expected)
                        }),
                "the CLI must return only the fixed mask and explicit ordinary output",
            );
            assert_eq!(
                *backend.0.borrow(),
                [
                    ScriptVaultQuery::Probe,
                    ScriptVaultQuery::Read,
                    ScriptVaultQuery::Read
                ]
            );
        });
    });
}
