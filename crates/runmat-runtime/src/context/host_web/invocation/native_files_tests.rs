use super::*;
use crate::context::{ExternalWebTarget, RuntimeServiceFuture, RuntimeServicePorts};
use futures::executor::block_on;
use runmat_execution::CancellationToken;
use std::rc::Rc;

#[test]
fn external_html_files_use_the_local_session_port_and_the_original_filesystem() {
    use crate::context::RuntimeExternalWebService;
    use runmat_execution::CancellationSource;
    use runmat_filesystem::{NativeFsProvider, SandboxFsProvider};
    use std::{cell::RefCell, sync::Arc};

    struct FileLauncher {
        presented: RefCell<Vec<url::Url>>,
        token: CancellationToken,
    }
    impl RuntimeExternalWebService for FileLauncher {
        fn launch_external_web(
            &self,
            _: ExternalWebTarget,
            _: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            panic!("a local document must not use the external URL route")
        }

        fn supports_external_web_file(&self) -> bool {
            true
        }

        fn launch_external_web_file(
            &self,
            file: Rc<ExternalWebFile>,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
            assert!(cancellation.same_generation(&self.token));
            file.check_current().unwrap();
            self.presented.borrow_mut().push(file.url().clone());
            Box::pin(async { Ok(ExternalWebLaunch::Opened) })
        }
    }

    let _serial = runmat_filesystem::provider_override_lock();
    let _native = runmat_filesystem::replace_provider(Arc::new(NativeFsProvider));
    let cwd = runmat_filesystem::current_dir().unwrap();
    let directory = tempfile::tempdir_in(&cwd).unwrap();
    let folder = directory.path();
    let html = folder.join("heat map.HTML");
    let shell_file = folder.join("program.command");
    std::fs::write(&html, "<p>Temperature</p>").unwrap();
    std::fs::write(&shell_file, "not an HTML document").unwrap();
    let plain_url = url::Url::from_file_path(&html).unwrap();
    let mut file_url = plain_url.clone();
    file_url.set_query(Some("units=C"));
    file_url.set_fragment(Some("results"));

    let source = CancellationSource::new();
    let launcher = Rc::new(FileLauncher {
        presented: RefCell::new(Vec::new()),
        token: source.token(),
    });
    let runtime = RuntimeContext::with_cancellation(
        Rc::new(crate::execution::RuntimeExecutionService::new()),
        source.token(),
    )
    .with_service_ports(RuntimeServicePorts::default().with_external_web(launcher.clone()));
    let call = |context: &RuntimeContext, path: &str| {
        block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            context,
            "web",
            &[Value::string(path), character("-browser")],
            3,
        ))
    };

    {
        // The explicit file URL is rebuilt from the granted OS path,
        // retaining its query and fragment as navigation metadata.
        let result = call(&runtime, file_url.as_str()).unwrap();
        assert_eq!(result.as_slice()[0], Value::Num(0.0));
        let relative = html.strip_prefix(&cwd).unwrap().to_str().unwrap();
        assert_eq!(
            call(&runtime, relative).unwrap().as_slice()[0],
            Value::Num(0.0)
        );
        assert!(call(&runtime, shell_file.to_str().unwrap()).is_err());
        let worker = runtime.fork_selected_script_worker().unwrap();
        let denied = call(&worker, file_url.as_str());
        assert_eq!(
            denied.err().unwrap().identifier(),
            Some("RunMat:host:ExternalWebUnavailable")
        );
    }
    {
        // The same bytes exist on disk, but the selected sandbox cannot
        // export its document, and the adapter must not see it.
        let _sealed = runmat_filesystem::replace_provider(Arc::new(
            SandboxFsProvider::new(folder.to_path_buf()).unwrap(),
        ));
        assert!(call(&runtime, file_url.as_str()).is_err());
    }
    assert_eq!(&*launcher.presented.borrow(), &[file_url, plain_url]);
}
