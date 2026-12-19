use anyhow::{Context, Result};
use env_logger::Env;
use log::{debug, info, warn};
use runmat_accelerate::AccelerateInitOptions;
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
use runmat_config::runtime::PlotMode;
use runmat_config::runtime::{
    self as config, ConfigLoadOptions, ConfigLoader, ConfigSource, FeaArtifactStoreMode,
    ResolvedRuntimeConfig, RunMatRuntimeConfig,
};

use crate::app::dispatch;
use crate::cli::{Cli, CliOverrideSources, Commands, GcPreset, LogLevel, OptLevel};
use crate::logging::format_log_record;
use crate::telemetry;

pub async fn run_cli(cli: Cli, sources: CliOverrideSources) -> Result<()> {
    run_cli_inner(
        cli,
        sources,
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        None,
    )
    .await
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
pub async fn run_cli_with_graphics_owner(
    cli: Cli,
    sources: CliOverrideSources,
    owner: super::native_graphics::NativeGraphicsRequestPort,
) -> Result<()> {
    run_cli_inner(cli, sources, Some(owner)).await
}

async fn run_cli_inner(
    cli: Cli,
    sources: CliOverrideSources,
    #[cfg(all(feature = "gui", not(target_arch = "wasm32")))] graphics_owner: Option<
        super::native_graphics::NativeGraphicsRequestPort,
    >,
) -> Result<()> {
    crate::presentation::initialize(cli.color, crate::presentation::cli_output_mode(&cli));
    if cli.batch_statement.is_some() {
        if cli.command.is_some() {
            anyhow::bail!(
                "--batch runs a local statement and cannot be combined with a subcommand"
            );
        }
        if !matches!(cli.execution.resolve()?, crate::cli::ExecutionTarget::Local) {
            anyhow::bail!("--batch runs a local statement; use a project-owned source file for remote execution");
        }
    }
    if cli.generate_config {
        let sample_config = ConfigLoader::generate_sample_config();
        println!("{sample_config}");
        return Ok(());
    }

    let mut resolved = load_configuration(&cli)?;
    apply_cli_overrides(&mut resolved.config, &cli, &sources);
    mark_cli_sources(&mut resolved, &cli, &sources);
    let config = resolved.config;

    // Configuration inspection/editing must not initialize execution, GPU or
    // collectors. The values and sources here include explicit CLI overrides.
    if let Some(Commands::Config { config_command }) = &cli.command {
        if matches!(
            config_command,
            crate::cli::ConfigCommand::Show {
                provenance: true,
                ..
            }
        ) {
            let canonical: serde_json::Value =
                serde_json::from_str(&ConfigLoader::render_runtime_config(
                    &config,
                    std::path::Path::new("resolved.json"),
                )?)?;
            println!(
                "{}",
                serde_json::to_string_pretty(
                    &serde_json::json!({"config":canonical,"sources":resolved.sources})
                )?
            );
            return Ok(());
        }
        return crate::commands::config::execute_config_command(config_command.clone(), &config)
            .await;
    }

    let log_level = if config.logging.debug || cli.debug {
        log::LevelFilter::Debug
    } else {
        match config.logging.level {
            config::LogLevel::Error => log::LevelFilter::Error,
            config::LogLevel::Warn => log::LevelFilter::Warn,
            config::LogLevel::Info => log::LevelFilter::Info,
            config::LogLevel::Debug => log::LevelFilter::Debug,
            config::LogLevel::Trace => log::LevelFilter::Trace,
        }
    };

    // An explicit `RUST_LOG` selects what the terminal shows (for example `RUST_LOG=info` for
    // per-stage meshing progress); otherwise the configured level applies. `--debug` and a
    // configured debug flag still raise everything to debug.
    let mut terminal_builder =
        env_logger::Builder::from_env(Env::default().default_filter_or("info"));
    if std::env::var_os("RUST_LOG").is_none() || config.logging.debug || cli.debug {
        terminal_builder.filter_level(log_level);
    }
    // Debug builds of WGPU request validation even on systems without
    // the optional Vulkan SDK. Keep other driver diagnostics and overrides.
    let quiet_probe = cfg!(target_os = "linux")
        && log_level == log::LevelFilter::Warn
        && std::env::var_os("RUST_LOG").is_none()
        && std::env::var_os("WGPU_BACKEND").is_none()
        && std::env::var_os("DISPLAY").is_none()
        && std::env::var_os("WAYLAND_DISPLAY").is_none()
        && std::env::var_os("WAYLAND_SOCKET").is_none();
    let terminal_logger = terminal_builder.format(move |buf,record| {
        if quiet_probe && record.target()=="wgpu_hal::vulkan::instance" && record.level()==log::Level::Warn
            && record.args().to_string()=="InstanceFlags::VALIDATION requested, but unable to find layer: VK_LAYER_KHRONOS_validation" {
            return Ok(());
        }
        format_log_record(buf,record)
    }).build();
    let logging = crate::observability::init_with_terminal(&config.logging, terminal_logger)
        .map_err(|error| anyhow::anyhow!("failed to initialize CLI logging: {error}"))?;

    // Local meshing and solving run offline: the runtime admits local FEA roots
    // itself, with no sign-in, organization or RunMat Server request.
    if super::fea_admission::local_organization_ignored(&cli) {
        eprintln!(
            "warning: --org is not needed for local runs; local simulation runs offline and needs no organization"
        );
    }

    let result = async move {
        telemetry::init(&config.telemetry);
        info!("RunMat v{} starting", env!("CARGO_PKG_VERSION"));
        debug!("Configuration loaded: {config:?}");

        let compilation_only = matches!(
            cli.command,
            Some(
                Commands::Compile { .. }
                    | Commands::Aot { .. }
                    | Commands::Models { .. }
                    | Commands::Mesh { .. }
                    | Commands::NativeInterface { .. }
            )
        );
        #[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
        if super::native_graphics::applies(&cli)
            && select_native_graphics(
                &config, display_available(), gui_disabled_by_environment(), graphics_owner.is_some(),
            )?
        {
            let owner = graphics_owner.as_ref().context(
                "interactive CLI execution requires its OS-main graphics owner; use headless mode when embedding",
            )?;
            // Host creation finishes before any session work. When Auto cannot
            // open a window, fall through to the headless route below exactly
            // as if native graphics had never been selected.
            match super::native_graphics::start(&config, owner)? {
                Ok(host) => return super::native_graphics::run(cli, config, host),
                Err(reason) => {
                    eprintln!("{}", native_host_unavailable(&config, reason)?);
                }
            }
        }

        // No native host was selected. Keep Runtime on that same static route;
        // Auto here would reopen the legacy worker-thread window fallback.
        initialize_execution_lane(&config, compilation_only, false)?;

        let _meshing_execution_provider =
            runmat_runtime::meshing::replace_meshing_execution_provider(Some(
                crate::commands::mesh::meshing_execution_provider(),
            ))
            .map_err(|error| {
                anyhow::anyhow!("failed to install native meshing execution: {error}")
            })?;

        dispatch::dispatch(&cli, &config).await
    }
    .await;
    crate::observability::complete_command(result, logging)
}

pub(super) fn initialize_execution_lane(
    config: &RunMatRuntimeConfig,
    compilation_only: bool,
    native_graphics: bool,
) -> Result<()> {
    configure_gc_from_config(config)?;
    if !compilation_only {
        let accel_options: AccelerateInitOptions = (&config.accelerate).into();
        runmat_accelerate::initialize_acceleration_provider_with(&accel_options);
        configure_plotting_from_config(config, native_graphics);
        configure_analysis_from_config(config)?;
        report_plot_context_status(config);
    }
    Ok(())
}

/// Load configuration from files and environment
fn load_configuration(cli: &Cli) -> Result<ResolvedRuntimeConfig> {
    ConfigLoader::load_with_options(&ConfigLoadOptions {
        explicit_file: cli.config.clone(),
        ..ConfigLoadOptions::native()
    })
}

fn mark_cli_sources(resolved: &mut ResolvedRuntimeConfig, cli: &Cli, sources: &CliOverrideSources) {
    for (field, provided, argument) in [
        ("jit.enabled", cli.no_jit, "--no-jit"),
        ("jit.threshold", sources.jit_threshold, "--jit-threshold"),
        (
            "jit.optimization_level",
            sources.jit_opt_level,
            "--jit-opt-level",
        ),
        (
            "callstack_limit",
            sources.callstack_limit,
            "--callstack-limit",
        ),
        (
            "error_namespace",
            cli.error_namespace.is_some(),
            "--error-namespace",
        ),
        ("verbose", sources.verbose, "--verbose"),
        ("gc.preset", cli.gc_preset.is_some(), "--gc-preset"),
        (
            "gc.young_size_mb",
            cli.gc_young_size.is_some(),
            "--gc-young-size",
        ),
        ("gc.threads", cli.gc_threads.is_some(), "--gc-threads"),
        ("gc.collect_stats", sources.gc_stats, "--gc-stats"),
        ("plotting.mode", cli.plot_mode.is_some(), "--plot-mode"),
        (
            "plotting.force_headless",
            cli.plot_headless,
            "--plot-headless",
        ),
        (
            "plotting.backend",
            cli.plot_backend.is_some(),
            "--plot-backend",
        ),
        (
            "plotting.scatter_target_points",
            cli.plot_scatter_target.is_some(),
            "--plot-scatter-target",
        ),
        (
            "plotting.surface_vertex_budget",
            cli.plot_surface_vertex_budget.is_some(),
            "--plot-surface-vertex-budget",
        ),
        ("logging.debug", sources.debug, "--debug"),
        ("logging.level", sources.log_level, "--log-level"),
    ] {
        if provided {
            resolved.sources.insert(
                format!("runtime.{field}"),
                ConfigSource::CommandLine {
                    argument: argument.into(),
                },
            );
        }
    }
}

/// Apply CLI argument overrides to configuration
fn apply_cli_overrides(config: &mut RunMatRuntimeConfig, cli: &Cli, sources: &CliOverrideSources) {
    if cli.no_telemetry {
        config.telemetry.enabled = false;
    }
    if cli.no_jit {
        config.jit.enabled = false;
    }
    if sources.jit_threshold {
        config.jit.threshold = cli.jit_threshold;
    }
    if sources.jit_opt_level {
        config.jit.optimization_level = match cli.jit_opt_level {
            OptLevel::None => config::JitOptLevel::None,
            OptLevel::Size => config::JitOptLevel::Size,
            OptLevel::Speed => config::JitOptLevel::Speed,
            OptLevel::Aggressive => config::JitOptLevel::Aggressive,
        };
    }

    if sources.callstack_limit {
        config.runtime.callstack_limit = cli.callstack_limit;
    }
    if let Some(error_namespace) = &cli.error_namespace {
        config.runtime.error_namespace = error_namespace.clone();
    }
    if sources.verbose {
        config.runtime.verbose = cli.verbose;
    }
    if config.runtime.error_namespace.trim().is_empty() {
        config.runtime.error_namespace =
            config::error_namespace_for_language_compat(config.language.compat).to_string();
    }

    if let Some(preset) = &cli.gc_preset {
        config.gc.preset = Some(match preset {
            GcPreset::LowLatency => config::GcPreset::LowLatency,
            GcPreset::HighThroughput => config::GcPreset::HighThroughput,
            GcPreset::LowMemory => config::GcPreset::LowMemory,
            GcPreset::Debug => config::GcPreset::Debug,
        });
    }
    if let Some(young_size) = cli.gc_young_size {
        config.gc.young_size_mb = Some(young_size);
    }
    if let Some(threads) = cli.gc_threads {
        config.gc.threads = Some(threads);
    }
    if sources.gc_stats {
        config.gc.collect_stats = cli.gc_stats;
    }

    if let Some(plot_mode) = &cli.plot_mode {
        config.plotting.mode = *plot_mode;
    }
    if cli.plot_headless {
        config.plotting.force_headless = true;
    }
    if let Some(backend) = &cli.plot_backend {
        config.plotting.backend = *backend;
    }
    if let Some(target) = cli.plot_scatter_target {
        config.plotting.scatter_target_points = Some(target);
    }
    if let Some(budget) = cli.plot_surface_vertex_budget {
        config.plotting.surface_vertex_budget = Some(budget);
    }

    if sources.debug {
        config.logging.debug = cli.debug;
    }
    if sources.log_level {
        config.logging.level = match cli.log_level {
            LogLevel::Error => config::LogLevel::Error,
            LogLevel::Warn => config::LogLevel::Warn,
            LogLevel::Info => config::LogLevel::Info,
            LogLevel::Debug => config::LogLevel::Debug,
            LogLevel::Trace => config::LogLevel::Trace,
        };
    }
}

/// Configure GC from the loaded configuration
fn configure_gc_from_config(config: &RunMatRuntimeConfig) -> Result<()> {
    let mut gc_config = if let Some(preset) = config.gc.preset {
        gc_config_from_preset(preset)
    } else {
        runmat_gc::GcConfig::default()
    };

    if let Some(young_size) = config.gc.young_size_mb {
        gc_config.young_generation_size = young_size * 1024 * 1024;
    }

    if let Some(threads) = config.gc.threads {
        gc_config.max_gc_threads = threads;
    }

    gc_config.collect_statistics = config.gc.collect_stats;
    gc_config.verbose_logging = config.logging.debug || config.runtime.verbose;

    info!(
        "Configuring GC with preset: {:?}",
        config
            .gc
            .preset
            .map(|p| format!("{p:?}"))
            .unwrap_or_else(|| "default".to_string())
    );
    debug!(
        "GC Configuration: young_gen={}MB, threads={}, stats={}",
        gc_config.young_generation_size / 1024 / 1024,
        gc_config.max_gc_threads,
        gc_config.collect_statistics
    );

    runmat_gc::gc_configure(gc_config).context("Failed to configure garbage collector")?;
    Ok(())
}

fn gc_config_from_preset(preset: config::GcPreset) -> runmat_gc::GcConfig {
    match preset {
        config::GcPreset::LowLatency => runmat_gc::GcConfig::low_latency(),
        config::GcPreset::HighThroughput => runmat_gc::GcConfig::high_throughput(),
        config::GcPreset::LowMemory => runmat_gc::GcConfig::low_memory(),
        config::GcPreset::Debug => runmat_gc::GcConfig::debug(),
    }
}

fn configure_plotting_from_config(config: &RunMatRuntimeConfig, native_graphics: bool) {
    use runmat_runtime::builtins::plotting::{
        set_runtime_plotting_mode, set_scatter_target_points, set_scene_export_budget_bytes,
        set_surface_vertex_budget, RuntimePlottingMode,
    };

    let runtime_mode = if native_graphics {
        RuntimePlottingMode::Interactive
    } else {
        RuntimePlottingMode::Static
    };
    set_runtime_plotting_mode(runtime_mode);

    if let Some(points) = config.plotting.scatter_target_points {
        set_scatter_target_points(points);
    }
    if let Some(budget) = config.plotting.surface_vertex_budget {
        set_surface_vertex_budget(budget);
    }
    if let Some(export) = config.plotting.export.as_ref() {
        set_scene_export_budget_bytes(export.scene_budget_bytes);
    }
}

fn configure_analysis_from_config(config: &RunMatRuntimeConfig) -> Result<()> {
    use runmat_runtime::analysis::{self, storage};

    let artifact_root = config
        .fea
        .artifact_root
        .clone()
        .unwrap_or_else(analysis::default_fea_artifact_root);
    let artifact_store = match config.fea.artifact_store {
        Some(FeaArtifactStoreMode::InMemory) => storage::AnalysisArtifactStoreConfig::InMemory,
        Some(FeaArtifactStoreMode::Filesystem) | None => {
            storage::AnalysisArtifactStoreConfig::Filesystem {
                root: artifact_root.clone(),
            }
        }
    };
    storage::configure_artifact_store(artifact_store)
        .map_err(|err| anyhow::anyhow!("Failed to configure FEA artifact store: {err}"))?;
    storage::configure_artifact_retention(storage::AnalysisArtifactRetentionConfig {
        max_runs: config.fea.artifact_max_runs,
        max_runs_per_kind: config.fea.artifact_max_runs_per_kind,
    })
    .map_err(|err| anyhow::anyhow!("Failed to configure FEA artifact retention: {err}"))?;
    analysis::configure_fea_runtime(analysis::FeaRuntimeConfig {
        artifact_root: Some(artifact_root.clone()),
        study_artifact_root: config
            .fea
            .study_artifact_root
            .clone()
            .or_else(|| Some(artifact_root.join("studies"))),
        // No cap: each publication stages within its run's admitted memory.
        publication_staging_cap_bytes: None,
    })
    .map_err(|err| anyhow::anyhow!("Failed to configure FEA runtime: {err}"))?;
    // Result reads before the first run stage within this machine's memory (the runtime's
    // default); each run installs its own pool.
    Ok(())
}

fn report_plot_context_status(config: &RunMatRuntimeConfig) {
    if let Err(err) = runmat_runtime::builtins::plotting::context::ensure_context_from_provider() {
        if config.accelerate.enabled {
            warn!("Shared plotting context unavailable: {err}");
        } else {
            debug!("Plotting context unavailable (GPU disabled): {err}");
        }
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn gui_disabled_by_environment() -> bool {
    super::host_environment::InteractiveHostEnvironment::current()
        .auto_graphics_disabled(display_advertised)
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn display_advertised() -> bool {
    display_advertised_from(|name| std::env::var(name).ok())
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn display_advertised_from(mut lookup: impl FnMut(&str) -> Option<String>) -> bool {
    // Match pinned Winit's nonempty UTF-8 environment selection. A socket is
    // only a candidate here; Winit/Wayland owns its validation and connection.
    ["DISPLAY", "WAYLAND_DISPLAY", "WAYLAND_SOCKET"]
        .iter()
        .any(|name| lookup(name).is_some_and(|value| !value.is_empty()))
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn display_available() -> bool {
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        display_advertised()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        true
    }
}

#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn select_native_graphics(
    config: &RunMatRuntimeConfig,
    display: bool,
    disabled: bool,
    has_owner: bool,
) -> Result<bool> {
    if config.plotting.force_headless {
        return Ok(false);
    }
    match config.plotting.mode {
        PlotMode::Headless => Ok(false),
        PlotMode::Auto => Ok(display && !disabled && has_owner),
        PlotMode::Gui if !display => anyhow::bail!("GUI plotting requires DISPLAY, WAYLAND_DISPLAY or WAYLAND_SOCKET; select headless mode without a display"),
        PlotMode::Gui if !has_owner => anyhow::bail!("interactive CLI execution requires its OS-main graphics owner; use headless mode when embedding"),
        PlotMode::Gui => Ok(true),
    }
}

/// Policy for a selected native host that could not be created. Auto falls
/// back to headless and returns the one-line stderr diagnostic; an explicit
/// GUI request fails closed with the host-creation error.
#[cfg(all(feature = "gui", not(target_arch = "wasm32")))]
fn native_host_unavailable(config: &RunMatRuntimeConfig, reason: String) -> Result<String> {
    match config.plotting.mode {
        PlotMode::Gui => Err(super::native_graphics::host_creation_error(reason)),
        PlotMode::Auto | PlotMode::Headless => Ok(format!(
            "RunMat: native graphics unavailable ({reason}); running headless. \
             Pass --plot-mode headless (or set plotting.mode = \"headless\" in the config) \
             to skip this check, or --plot-mode gui to require a window."
        )),
    }
}

#[cfg(all(test, feature = "gui", not(target_arch = "wasm32")))]
mod graphics_policy_tests {
    use super::*;

    #[test]
    fn auto_uses_display_and_environment_without_a_stdout_tty_requirement() {
        let mut config = RunMatRuntimeConfig::default();
        config.plotting.mode = PlotMode::Auto;
        assert!(select_native_graphics(&config, true, false, true).unwrap());
        assert!(!select_native_graphics(&config, false, false, true).unwrap());
        assert!(!select_native_graphics(&config, true, true, true).unwrap());
        // Public run_cli embeddings have no native host unless they supply it.
        assert!(!select_native_graphics(&config, true, false, false).unwrap());
        config.plotting.mode = PlotMode::Gui;
        assert!(select_native_graphics(&config, true, true, true).unwrap());
        assert!(select_native_graphics(&config, false, false, true).is_err());
        assert!(select_native_graphics(&config, true, false, false).is_err());
        config.plotting.force_headless = true;
        assert!(!select_native_graphics(&config, true, false, true).unwrap());
        config.plotting.force_headless = false;
        config.plotting.mode = PlotMode::Headless;
        assert!(!select_native_graphics(&config, true, false, true).unwrap());
    }

    #[test]
    fn auto_falls_back_to_headless_when_the_native_host_cannot_be_created() {
        let mut config = RunMatRuntimeConfig::default();
        config.plotting.mode = PlotMode::Auto;
        let notice = native_host_unavailable(&config, "native window creation failed".into())
            .expect("Auto must fall back to headless");
        assert!(notice.contains("native window creation failed"), "{notice}");
        assert!(notice.contains("running headless"), "{notice}");
        assert!(notice.contains("--plot-mode headless"), "{notice}");
        assert!(!notice.contains('\n'), "{notice}");
    }

    #[test]
    fn explicit_gui_fails_closed_when_the_native_host_cannot_be_created() {
        let mut config = RunMatRuntimeConfig::default();
        config.plotting.mode = PlotMode::Gui;
        let error =
            native_host_unavailable(&config, "native window creation failed".into()).unwrap_err();
        let rendered = format!("{error:#}");
        assert!(
            rendered.starts_with("failed to create native graphics host on the OS main thread: native window creation failed"),
            "{rendered}"
        );
    }

    #[test]
    fn display_candidates_match_winit_nonempty_values_including_inherited_socket() {
        assert!(!display_advertised_from(|_| None));
        assert!(!display_advertised_from(|_| Some(String::new())));
        for (variable, value) in [
            ("DISPLAY", ":0"),
            ("WAYLAND_DISPLAY", "wayland-0"),
            ("WAYLAND_SOCKET", "3"),
        ] {
            assert!(display_advertised_from(
                |name| (name == variable).then(|| value.into())
            ));
        }
        let ssh =
            super::super::host_environment::InteractiveHostEnvironment::from_presence(|name| {
                name == "SSH_TTY"
            });
        assert!(ssh.auto_graphics_disabled(|| false));
        assert!(!ssh.auto_graphics_disabled(|| true));
        assert!(!ssh.allows_external_web());
    }
}
