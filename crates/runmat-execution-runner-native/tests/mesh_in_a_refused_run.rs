//! A run that may not reach outside RunMat makes a mesh with RunMat's own mesher and its worker
//! processes. This program is the host and, started with a worker's mark, the worker.

use runmat_core::abi::{ExecutionRequest, HostExecutionPolicy, SourceInput};
use runmat_core::RunMatSession;
use runmat_execution_runner_native as native;
use runmat_process_host::HiddenMode;
use runmat_runtime::context::outside_effects::OutsideEffects;

#[path = "support/fea_admission.rs"]
mod fea_admission;
#[path = "support/native_host.rs"]
mod native_host;

fn main() {
    native_host::run(run);
}

fn run() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let mode = std::env::args_os().nth(1);
    let is = |hidden: HiddenMode| mode.as_deref() == Some(hidden.marker().as_ref());
    if is(HiddenMode::MeshingWorker) {
        let root = std::env::var_os(native::NATIVE_OBJECT_STORE_ROOT_ENV).unwrap();
        runtime
            .block_on(native::run_meshing_worker_stdio(
                std::sync::Arc::new(native::native_meshing_kernel_dispatcher()),
                std::path::Path::new(&root),
                native::NativeMeshingHostLimits::default(),
            ))
            .unwrap();
        return;
    }
    if is(HiddenMode::ExecutionWorker) {
        runtime.block_on(native::run_worker_stdio()).unwrap();
        return;
    }

    let folder = tempfile::tempdir().unwrap();
    std::env::set_var("RUNMAT_EXECUTION_STATE_DIR", folder.path().join("state"));
    let solid = folder.path().join("box.brep");
    let shape = runmat_builtins::fea_contract::example_fixtures::BOX_BREP;
    std::fs::write(&solid, shape).unwrap();
    let _mesher = runmat_runtime::meshing::replace_meshing_execution_provider(Some(
        native::native_meshing_execution_provider(),
    ))
    .unwrap();
    let _admission = fea_admission::context().enter();
    let text = format!(
        "part = geometry.load('{}', 'Units', 'm'); m = meshing.generate(part, 'TargetSize', 0.5, 'MaximumDeviation', 0.05, 'ElementOrder', 'tet4', 'Seed', 42); assert(m.element_count > 0);",
        solid.display()
    );
    let mut session = RunMatSession::new().unwrap();
    let request = ExecutionRequest::for_source(
        SourceInput::Text {
            name: "<mesh>".into(),
            text,
        },
        session.compat_mode(),
        HostExecutionPolicy::default(),
        session.workspace_handle(),
    )
    .with_outside_effects(OutsideEffects::Refused);
    let response = runtime.block_on(session.execute_request(request));
    response.result.unwrap().with_owned(|outcome| {
        assert!(!outcome.has_errors(), "{:?}", outcome.diagnostics);
    });
    println!("test a_mesh_is_made_in_a_refused_run ... ok");
}
