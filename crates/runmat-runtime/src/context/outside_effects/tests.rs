use super::*;

#[test]
fn builtins_that_reach_outside_are_named_by_what_they_do() {
    for (names, what) in [
        (&["system", "unix", "dos", "perl"][..], Outside::Program),
        (
            &[
                "pyrun",
                "pyrunfile",
                "javaObject",
                "javaMethod",
                "loadlibrary",
                "calllib",
                "mex",
            ],
            Outside::Code,
        ),
        (
            &["webread", "webwrite", "websave", "tcpclient", "sendmail"],
            Outside::Network,
        ),
        (&["demo"], Outside::WebPage),
        (&["clipboard"], Outside::Clipboard),
        (
            &["getSecret", "setSecret", "importSecrets"],
            Outside::Secret,
        ),
    ] {
        for name in names {
            assert_eq!(outside(name), Some(what), "{name}");
        }
    }
}

#[test]
fn math_plots_files_and_workers_stay_open() {
    for name in [
        "sin",
        "eig",
        "fft",
        "ode45",
        "eval",
        "feval",
        "cellfun",
        "plot",
        "surf",
        "figure",
        "disp",
        "fprintf",
        "readmatrix",
        "writematrix",
        "fopen",
        "save",
        "load",
        "delete",
        "mkdir",
        "parfeval",
        "batch",
        "timer",
        "onCleanup",
        "input",
    ] {
        assert_eq!(outside(name), None, "{name}");
    }
}

/// The catalog's category says what a builtin is for. One in a category that can reach outside
/// is open only from this list, so a new one is classified by hand.
#[test]
fn a_new_builtin_with_an_outside_purpose_has_to_be_classified() {
    let mut open: Vec<_> = runmat_builtins::builtin_catalog_entries()
        .iter()
        .filter(|entry| {
            [
                "io/http",
                "io/net",
                "io/repl_fs",
                "interop",
                "foreign",
                "parallel/cluster",
            ]
            .iter()
            .any(|category| entry.category.starts_with(category))
        })
        .map(|entry| entry.identity.name)
        .filter(|name| outside(name).is_none())
        .collect();
    open.sort_unstable();
    assert_eq!(
        open.join("\n"),
        include_str!("outside_purpose_open.txt").trim_end()
    );
}

/// The builtins the catalog itself marks as reaching outside. A new one is either added to
/// `outside_catalog_refused.txt` or, when its work is on files or RunMat's own objects, to
/// `WORKS_INSIDE`, with a check where it would reach outside.
#[test]
fn a_builtin_the_catalog_marks_has_to_be_classified() {
    let mut marked: Vec<_> = runmat_builtins::builtin_catalog_entries()
        .iter()
        .map(|entry| entry.identity.name)
        .filter(|name| outside_by_catalog(name).is_some())
        .collect();
    marked.sort_unstable();
    marked.dedup();
    for name in WORKS_INSIDE {
        assert!(marked.contains(name), "{name} isn't marked in the catalog");
        assert_eq!(outside(name), None, "{name}");
    }
    let refused: Vec<_> = marked
        .into_iter()
        .filter(|name| !WORKS_INSIDE.contains(name))
        .collect();
    assert_eq!(
        refused.join("\n"),
        include_str!("outside_catalog_refused.txt").trim_end()
    );
}

struct Unused;

impl crate::context::RuntimeHttpService for Unused {
    fn send(
        &self,
        _runtime: RuntimeContext,
        _request: crate::http::HttpRequest,
    ) -> crate::context::RuntimeServiceFuture<
        Result<crate::http::HttpResponse, crate::http::TransportError>,
    > {
        unreachable!("a refused run has no network service")
    }
}

impl crate::context::RuntimeForeignService for Unused {
    fn invoke(
        &self,
        _context: RuntimeContext,
        _call: crate::context::ForeignCall,
    ) -> crate::context::RuntimeServiceFuture<crate::context::ForeignCallCompletion> {
        unreachable!("a refused run has no outside code")
    }
}

/// The second check: the services themselves are absent, also from services installed during
/// the run and in a worker, and they are back in the next run.
#[test]
fn a_refused_run_has_no_outside_services() {
    let services = || {
        crate::context::RuntimeServicePorts::default()
            .with_http(std::rc::Rc::new(Unused))
            .with_foreign(std::rc::Rc::new(Unused))
    };
    let has = |context: &RuntimeContext| {
        let ports = context.service_ports();
        (ports.http().is_some(), ports.foreign().is_some())
    };
    let mut context = RuntimeContext::new(std::rc::Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(services());
    assert_eq!(has(&context), (true, true));

    context.set_outside_effects(OutsideEffects::Refused);
    assert_eq!(has(&context), (false, false));
    assert!(context.service_ports().require_http("read").is_err());
    assert!(context.service_ports().require_foreign("call").is_err());
    let left_behind = context.clone().with_service_ports(services());
    assert_eq!(has(&left_behind), (false, false));
    let worker = context.fork_parallel_lab(services()).unwrap();
    assert_eq!(worker.outside_effects(), OutsideEffects::Refused);
    assert_eq!(has(&worker), (false, false));

    context.set_outside_effects(OutsideEffects::Open);
    assert_eq!(has(&context), (true, true));
    assert_eq!(has(&left_behind), (false, false));
}

/// Two permissions: a project may let its design values run outside code, and a refused run
/// still starts none.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_refused_run_stays_refused_where_design_values_may_run_outside_code() {
    use crate::context::computation_only::{admit_foreign, OutsideCodeKind};
    let folder = tempfile::tempdir().unwrap();
    let access = crate::context::ProjectAccess {
        root: folder.path(),
        functions: None,
        outside_code: true,
        on_disk: Some(folder.path()),
        reads: None,
    };
    let files = futures::executor::block_on(crate::context::ComputationFiles::open(
        std::sync::Arc::new(runmat_filesystem::NativeFsProvider),
        access,
    ))
    .unwrap();
    let mut context = RuntimeContext::for_computation(
        std::rc::Rc::new(crate::execution::RuntimeExecutionService::new()),
        Default::default(),
        files,
    );
    let program = |context: &RuntimeContext| context.admit_interpreted_builtin("system");
    let python =
        |context: &RuntimeContext| admit_foreign(context, OutsideCodeKind::Python, "py.math.sqrt");
    program(&context).unwrap();
    python(&context).unwrap();
    context.set_outside_effects(OutsideEffects::Refused);
    for refusal in [program(&context), python(&context)] {
        assert_eq!(refusal.unwrap_err().identifier(), Some(REFUSED));
    }
}
