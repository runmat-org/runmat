use super::*;
use crate::context::{
    ExternalWebFile, ExternalWebTarget, RuntimeExternalWebService, RuntimeServiceFuture,
    RuntimeServicePorts, SelectedWebDocumentLease, WebDocumentResourcePath,
};
use futures::executor::block_on;
use runmat_execution::CancellationToken;
use runmat_filesystem::NativeFsProvider;
use std::{cell::RefCell, rc::Rc, sync::Arc};

#[derive(Default)]
struct DocumentLauncher {
    documents: RefCell<Vec<Arc<SelectedWebDocumentLease>>>,
    files: RefCell<Vec<url::Url>>,
}

impl RuntimeExternalWebService for DocumentLauncher {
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
        _: CancellationToken,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        self.files.borrow_mut().push(file.url().clone());
        Box::pin(async { Ok(ExternalWebLaunch::Opened) })
    }

    fn supports_admitted_local_web_document(&self) -> bool {
        true
    }

    fn launch_admitted_local_web_document(
        &self,
        runtime: &RuntimeContext,
        document: Arc<SelectedWebDocumentLease>,
    ) -> RuntimeServiceFuture<Result<ExternalWebLaunch, RuntimeError>> {
        document.check_original_invocation(runtime).unwrap();
        self.documents.borrow_mut().push(document);
        Box::pin(async { Ok(ExternalWebLaunch::Opened) })
    }
}

fn key(name: &str) -> WebDocumentResourcePath {
    WebDocumentResourcePath::from_decoded(name).unwrap()
}

#[test]
fn passive_html_files_present_with_their_admitted_resources_and_scripts_hand_off_the_file() {
    let _serial = runmat_filesystem::provider_override_lock();
    let _native = runmat_filesystem::replace_provider(Arc::new(NativeFsProvider));
    let cwd = runmat_filesystem::current_dir().unwrap();
    let directory = tempfile::tempdir_in(&cwd).unwrap();
    let folder = directory.path();
    let report = folder.join("report.html");
    let scripted = folder.join("scripted.htm");
    std::fs::write(
        &report,
        "<link rel=\"stylesheet\" href=\"style.css\"><img src=\"plot.png\"><p>Load</p>",
    )
    .unwrap();
    std::fs::write(folder.join("style.css"), "p { color: blue }").unwrap();
    std::fs::write(folder.join("plot.png"), [0x89, b'P', b'N', b'G']).unwrap();
    std::fs::write(folder.join("unlisted.txt"), "not referenced").unwrap();
    std::fs::write(&scripted, "<script>alert(1)</script>").unwrap();

    let launcher = Rc::new(DocumentLauncher::default());
    let runtime = RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
        .with_service_ports(RuntimeServicePorts::default().with_external_web(launcher.clone()));
    let call = |path: &std::path::Path| {
        block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
            &runtime,
            "web",
            &[Value::string(path.to_str().unwrap()), character("-browser")],
            1,
        ))
    };

    assert_eq!(call(&report).unwrap().as_slice()[0], Value::Num(0.0));
    {
        let documents = launcher.documents.borrow();
        assert_eq!(documents.len(), 1);
        let document = &documents[0];
        assert_eq!(document.primary(), &key("report.html"));
        assert!(document.resource(&key("style.css")).unwrap().is_some());
        assert_eq!(
            document.resource(&key("plot.png")).unwrap(),
            Some(&[0x89, b'P', b'N', b'G'][..])
        );
        assert!(document.resource(&key("unlisted.txt")).unwrap().is_none());
    }
    assert!(launcher.files.borrow().is_empty());

    // Script content is outside the passive origin; the browser receives
    // the file itself through the selected file handoff.
    assert_eq!(call(&scripted).unwrap().as_slice()[0], Value::Num(0.0));
    assert_eq!(launcher.documents.borrow().len(), 1);
    assert_eq!(
        &*launcher.files.borrow(),
        &[url::Url::from_file_path(&scripted).unwrap()]
    );

    // A worker clone never inherits the session's document launcher.
    let worker = runtime.fork_selected_script_worker().unwrap();
    let denied = block_on(crate::call_builtin_sequence_async_with_outputs_in_context(
        &worker,
        "web",
        &[
            Value::string(report.to_str().unwrap()),
            character("-browser"),
        ],
        1,
    ));
    assert_eq!(
        denied.err().unwrap().identifier(),
        Some("RunMat:host:ExternalWebUnavailable")
    );
    assert_eq!(launcher.documents.borrow().len(), 1);
}
