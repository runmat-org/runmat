use anyhow::Result;
use runmat_config::runtime::RunMatRuntimeConfig;

use crate::cli::{Cli, Commands};
use crate::commands::session::future::boxed_command;
use crate::commands::{
    accel, batch, benchmark, buildtool, check, compile, config, fea, gc, job, mesh, mex,
    native_interface, outside_code, package, repl, script, test, version,
};
use crate::remote;

pub async fn dispatch(cli: &Cli, config: &RunMatRuntimeConfig) -> Result<()> {
    boxed_command(|| {
        dispatch_with_graphics(cli, config, &runmat_core::SessionGraphicsHost::Unavailable)
    })
    .await
}

pub(crate) async fn dispatch_with_graphics(
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
) -> Result<()> {
    if let Some(statement) = &cli.batch_statement {
        return boxed_command(|| script::execute_batch_statement(statement, cli, config, graphics))
            .await;
    }
    let command = cli.command.clone();
    let mut script_path = cli.script.clone();
    let mut emit_bytecode = cli.emit_bytecode.clone();
    if command.is_some()
        && (cli.execution != crate::cli::ExecutionTargetArgs::default()
            || cli.script_json
            || cli.script_allow_outside_code.is_some()
            || cli.script_function.is_some()
            || !cli.script_args.is_empty())
    {
        anyhow::bail!(
            "place execution options after the subcommand, or use the filename shorthand"
        );
    }
    if command.is_none() && script_path.is_none() {
        if let Some(path) = emit_bytecode.clone() {
            let is_matlab = path
                .extension()
                .and_then(|ext| ext.to_str())
                .map(|ext| ext.eq_ignore_ascii_case("m"))
                .unwrap_or(false);
            if is_matlab || path.exists() {
                script_path = Some(path);
                emit_bytecode = Some(std::path::PathBuf::from("-"));
            }
        }
    }

    if command.is_none()
        && script_path.is_none()
        && !matches!(cli.execution.resolve()?, crate::cli::ExecutionTarget::Local)
    {
        anyhow::bail!("remote execution requires a project-owned source file");
    }

    // A command's asynchronous state belongs to that command, not every caller's
    // session-stack frame. Keep polling/drop on this lane; no task is spawned.
    match (command, script_path) {
        (Some(command), None) => {
            boxed_command(|| execute_command(command, cli, config, graphics)).await
        }
        (None, Some(script_path)) => {
            let allowed = cli.script_allow_outside_code.as_deref();
            require_study(allowed, &script_path)?;
            let command = boxed_command(|| {
                script::execute_script_with_graphics(
                    script::ScriptInvocation {
                        script: script_path,
                        args: cli.script_args.clone(),
                        function: cli.script_function.clone(),
                        emit_bytecode_path: emit_bytecode,
                        json: cli.script_json,
                        fea_root: crate::cli::FeaRootArgs::default(),
                        time_limit: None,
                        execution: cli.execution.clone(),
                    },
                    cli,
                    config,
                    graphics,
                )
            });
            outside_code::with_permission_in(allowed, command).await
        }
        (None, None) if !atty::is(atty::Stream::Stdin) => {
            boxed_command(|| {
                script::execute_stdin_script_with_graphics(emit_bytecode, cli, config, graphics)
            })
            .await
        }
        (None, None) => {
            boxed_command(|| repl::execute_repl_with_graphics(config, cli, graphics)).await
        }
        (Some(_), Some(_)) => {
            log::error!("Cannot specify both command and script file");
            std::process::exit(1);
        }
    }
}

/// `--allow-programs` is for a study. A `.m` script that a person runs isn't limited.
fn require_study(allowed: Option<&std::path::Path>, file: &std::path::Path) -> Result<()> {
    if allowed.is_some() && !crate::commands::fea::source::is_fea_source_path(file) {
        anyhow::bail!(
            "{} applies to .fea files; a .m script can always run other programs",
            outside_code::OPTION
        );
    }
    Ok(())
}

async fn execute_command(
    command: Commands,
    cli: &Cli,
    config: &RunMatRuntimeConfig,
    graphics: &runmat_core::SessionGraphicsHost,
) -> Result<()> {
    // Bound this dispatcher independently of the largest unrelated subcommand.
    match command {
        Commands::Repl { verbose } => {
            let mut repl_config = config.clone();
            repl_config.runtime.verbose = verbose || config.runtime.verbose;
            boxed_command(|| repl::execute_repl_with_graphics(&repl_config, cli, graphics)).await
        }
        Commands::Run {
            file,
            root,
            execution,
            function,
            time_limit,
            json,
            allow_outside_code,
            args,
        } => {
            require_study(allow_outside_code.as_deref(), &file)?;
            let command = boxed_command(|| {
                script::execute_script_with_graphics(
                    script::ScriptInvocation {
                        script: file,
                        args,
                        function,
                        emit_bytecode_path: cli.emit_bytecode.clone(),
                        json,
                        fea_root: root,
                        time_limit,
                        execution,
                    },
                    cli,
                    config,
                    graphics,
                )
            });
            outside_code::with_permission_in(allow_outside_code.as_deref(), command).await
        }
        Commands::Mesh {
            source,
            execution,
            time_limit,
            source_units,
            output,
            evidence,
            target_size,
            deviation,
            element_order,
            max_elements,
            seed,
            shared_interfaces,
            force,
            json,
        } => {
            boxed_command(|| {
                mesh::execute_with_target(
                    mesh::MeshCommand {
                        source,
                        source_units,
                        output,
                        evidence,
                        target_size_m: target_size,
                        maximum_deviation_m: deviation,
                        element_order,
                        maximum_elements: max_elements,
                        deterministic_seed: seed,
                        shared_interfaces,
                        force,
                        json,
                    },
                    time_limit,
                    execution,
                    cli,
                    config,
                )
            })
            .await
        }
        Commands::Aot {
            command: crate::cli::AotCommand::Install { from },
        } => crate::commands::aot::install(from, cli.offline || cli.frozen).await,
        Commands::Models { command } => {
            crate::commands::models::run(command, cli.offline || cli.frozen).await
        }
        Commands::Compile {
            file,
            output,
            optimization,
            install_aot_runtime,
            policy,
            explain_link,
            link_plan_json,
            linker,
            selected_pack_manifest,
            selected_components,
            selected_host_admission,
            keep_temps,
            force,
        } => {
            boxed_command(|| {
                compile::execute(
                    compile::CompileRequest {
                        file,
                        output,
                        optimization,
                        install_aot_runtime,
                        policy,
                        explain_link,
                        link_plan_json,
                        linker,
                        selected_pack_manifest,
                        selected_components,
                        selected_host_admission,
                        keep_temps,
                        force,
                    },
                    cli,
                    config,
                )
            })
            .await
        }
        Commands::Mex(args) => mex::execute(args),
        Commands::Mexcuda(args) => mex::execute_cuda(args),
        Commands::NativeInterface { command } => native_interface::execute(command),
        Commands::Check {
            file,
            root,
            json,
            verbose,
            deny,
            search_paths,
            no_simulate,
            interference,
            design_root,
            allow_outside_code,
        } => {
            boxed_command(|| {
                check::execute_check(
                    file,
                    cli,
                    config,
                    check::CheckRequest {
                        root,
                        json,
                        verbose,
                        deny,
                        search_paths,
                        no_simulate,
                        interference,
                        design_root,
                        allow_outside_code,
                    },
                )
            })
            .await
        }
        Commands::Design { mut args } => {
            let allowed = outside_code::take_option(&mut args)?;
            let code = outside_code::with_permission(allowed.as_deref(), || {
                runmat_design_tools::cli::Io::std(|io| runmat_design_tools::cli::design(&args, io))
            })?;
            if code == std::process::ExitCode::SUCCESS {
                Ok(())
            } else {
                Err(crate::AlreadyReportedCliError.into())
            }
        }
        Commands::Fmt { args } => {
            let code =
                runmat_design_tools::cli::Io::std(|io| runmat_design_tools::cli::fmt(&args, io));
            if code == std::process::ExitCode::SUCCESS {
                Ok(())
            } else {
                Err(crate::AlreadyReportedCliError.into())
            }
        }
        Commands::Plan { file, root, json } => {
            boxed_command(|| fea::plan(file, root, json, cli, config)).await
        }
        Commands::Snapshot {
            file,
            study,
            step,
            case,
            views,
            out,
            allow_outside_code,
            presentation,
        } => {
            let command = boxed_command(|| {
                fea::snapshot(
                    fea::SnapshotRequest {
                        file,
                        study,
                        step,
                        case,
                        views,
                        out,
                        presentation,
                    },
                    cli,
                    config,
                )
            });
            outside_code::with_permission_in(allow_outside_code.as_deref(), command).await
        }
        Commands::RenderSnapshot {
            snapshot,
            out,
            views,
            presentation,
        } => boxed_command(|| fea::render_snapshot(snapshot, out, views, presentation)).await,
        Commands::VerifySnapshot { snapshot, out } => fea::verify_snapshot(snapshot, out),
        Commands::Reassess {
            file,
            study,
            original_definition,
            result_manifest,
            json,
        } => {
            boxed_command(|| {
                fea::reassess(
                    file,
                    study,
                    original_definition,
                    result_manifest,
                    json,
                    cli,
                    config,
                )
            })
            .await
        }
        Commands::Version { detailed } => {
            version::show_version(detailed);
            Ok(())
        }
        Commands::Info { json } => boxed_command(|| version::show_system_info(config, json)).await,
        Commands::AccelInfo { json, reset } => {
            boxed_command(|| accel::show_accel_info(json, reset)).await
        }
        #[cfg(feature = "wgpu")]
        Commands::AccelCalibrate {
            input,
            refresh,
            dry_run,
            json,
        } => boxed_command(|| accel::execute_accel_calibrate(input, refresh, dry_run, json)).await,
        Commands::Gc { gc_command } => boxed_command(|| gc::execute_gc_command(gc_command)).await,
        Commands::Benchmark {
            file,
            iterations,
            jit,
            warmup,
            report,
        } => {
            boxed_command(|| {
                benchmark::execute_benchmark(file, iterations, jit, warmup, report, cli, config)
            })
            .await
        }
        Commands::Config { config_command } => {
            boxed_command(|| config::execute_config_command(config_command, config)).await
        }
        Commands::Login {
            server,
            api_key,
            email,
            credential_store,
            org,
            project,
        } => {
            boxed_command(|| {
                remote::execute_login_command(
                    server,
                    api_key,
                    email,
                    credential_store,
                    org,
                    project,
                )
            })
            .await
        }
        Commands::Org { org_command } => {
            boxed_command(|| remote::execute_org_command(org_command)).await
        }
        Commands::Project { project_command } => {
            boxed_command(|| remote::execute_project_command(project_command)).await
        }
        Commands::Fs { fs_command } => {
            boxed_command(|| remote::execute_fs_command(fs_command)).await
        }
        Commands::Package { package_command } => {
            boxed_command(|| package::execute(package_command, cli)).await
        }
        Commands::Test(args) => boxed_command(|| test::execute(*args, cli, config)).await,
        Commands::BuildTool {
            list,
            build_file,
            matlab_project_file,
            skip,
            continue_on_failure,
            verbosity,
            parallel,
            task_names,
        } => {
            use runmat_core::build_tool::BuildToolAction;
            if parallel {
                // `buildtool -parallel` runs through the language command,
                // which owns the parallel pool and worker task actions.
                let statement = parallel_buildtool_statement(
                    &task_names,
                    build_file.as_deref(),
                    &skip,
                    continue_on_failure,
                    verbosity,
                );
                return boxed_command(|| {
                    script::execute_batch_statement(&statement, cli, config, graphics)
                })
                .await;
            }
            let action = if let Some(scope) = list {
                if scope == "all" {
                    BuildToolAction::ListAll
                } else {
                    BuildToolAction::List
                }
            } else {
                BuildToolAction::run_with_failure_policy(task_names, skip, continue_on_failure)
            };
            boxed_command(|| {
                buildtool::execute(
                    build_file.as_deref(),
                    matlab_project_file.as_deref(),
                    action,
                    verbosity.unwrap_or_default(),
                    cli,
                    config,
                )
            })
            .await
        }
        Commands::Batch { batch_command } => boxed_command(|| batch::execute(batch_command)).await,
        Commands::Cluster { cluster_command } => {
            boxed_command(|| remote::execute_cluster_command(cluster_command)).await
        }
        Commands::Node(args) => boxed_command(|| remote::execute_node_command(args)).await,
        Commands::Job { job_command } => boxed_command(|| job::execute(job_command)).await,
        Commands::RecoveryKey { command } => boxed_command(|| job::execute_recovery(command)).await,
        Commands::Remote { remote_command } => {
            boxed_command(|| remote::execute_remote_command(remote_command, cli, config)).await
        }
    }
}

#[cfg(test)]
#[path = "dispatch/future_size_tests.rs"]
mod future_size_tests;

/// The language `buildtool` command equivalent to `runmat buildtool
/// --parallel ...`: task names and options in command syntax, each argument
/// quoted as a character vector.
fn parallel_buildtool_statement(
    task_names: &[String],
    build_file: Option<&std::path::Path>,
    skip: &[String],
    continue_on_failure: bool,
    verbosity: Option<runmat_types::verbosity::Verbosity>,
) -> String {
    let quote = |text: &str| format!("'{}'", text.replace('\'', "''"));
    let mut words = vec!["buildtool".to_owned()];
    words.extend(task_names.iter().map(|name| quote(name)));
    words.push("-parallel".to_owned());
    if let Some(path) = build_file {
        words.push("-buildFile".to_owned());
        words.push(quote(&path.to_string_lossy()));
    }
    for task in skip {
        words.push("-skip".to_owned());
        words.push(quote(task));
    }
    if continue_on_failure {
        words.push("-continueOnFailure".to_owned());
    }
    if let Some(level) = verbosity {
        words.push("-verbosity".to_owned());
        words.push(level.name().to_owned());
    }
    words.join(" ")
}
