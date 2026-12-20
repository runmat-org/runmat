use super::*;

#[test]
fn cumulative_download_cap_rejects_before_write() {
    assert_eq!(checked_downloaded_bytes(4, 3).unwrap(), 7);
    let error = checked_downloaded_bytes(MAX_COMPRESSED_ARCHIVE_BYTES, 1).unwrap_err();
    assert_eq!(error.identifier(), UNZIP_ERROR_HTTP.identifier);
    let overflow = checked_downloaded_bytes(u64::MAX, 1).unwrap_err();
    assert_eq!(overflow.identifier(), UNZIP_ERROR_HTTP.identifier);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn revoked_pending_remote_chunk_cannot_start_destination_effects() {
    use crate::context::{RuntimeHttpService, RuntimeServiceFuture, RuntimeServicePorts};
    use crate::http::{HttpBodyStream, HttpResponse, HttpResponseHead, TransportError};
    use std::cell::RefCell;
    use std::future::Future;
    use std::rc::Rc;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::task::{Context, Poll};

    struct Lease(Arc<AtomicBool>);
    impl crate::context::host_effect::HostEffectResourceLivenessLease for Lease {
        fn is_current(&self) -> bool {
            self.0.load(Ordering::SeqCst)
        }
    }
    struct Service(RefCell<Option<futures::channel::oneshot::Receiver<Vec<u8>>>>);
    impl RuntimeHttpService for Service {
        fn send(
            &self,
            _: crate::context::RuntimeContext,
            _: HttpRequest,
        ) -> RuntimeServiceFuture<Result<HttpResponse, TransportError>> {
            unreachable!("archive uses bounded streaming")
        }
        fn open_bounded(
            &self,
            _: crate::context::RuntimeContext,
            _: HttpRequest,
            _: u64,
        ) -> RuntimeServiceFuture<Result<HttpBodyStream, TransportError>> {
            let receiver = self.0.borrow_mut().take().expect("one body owner");
            Box::pin(async move {
                let stream =
                    futures::stream::once(
                        async move { Ok(receiver.await.expect("released body")) },
                    );
                Ok(HttpBodyStream::new(
                    HttpResponseHead {
                        headers: Vec::new(),
                        content_length: None,
                    },
                    Box::pin(stream),
                ))
            })
        }
    }

    let (release, receiver) = futures::channel::oneshot::channel();
    let service = Rc::new(Service(RefCell::new(Some(receiver))));
    let runtime = crate::context::RuntimeContext::new(Rc::new(
        crate::execution::RuntimeExecutionService::new(),
    ))
    .with_service_ports(RuntimeServicePorts::default().with_http(service));
    let provider = Arc::new(vfs::MemoryFsProvider::new());
    let live = Arc::new(AtomicBool::new(true));
    let lease: ArchiveResourceLease = Some(Arc::new(Lease(live.clone())));
    let url = Url::parse("https://example.invalid/archive.zip").unwrap();
    let mut call = Box::pin(extract_remote_archive(
        &url,
        Path::new("/output"),
        Some(&runtime),
        None,
        provider.clone(),
        &lease,
    ));
    let waker = futures::task::noop_waker();
    let mut context = Context::from_waker(&waker);
    assert!(matches!(call.as_mut().poll(&mut context), Poll::Pending));
    live.store(false, Ordering::SeqCst);
    release.send(Vec::new()).unwrap();
    let error = futures::executor::block_on(call).expect_err("revoked resumed body");
    assert_eq!(
        error.identifier(),
        Some("RunMat:Placement:StaleResourceAuthority")
    );
    let destination = futures::executor::block_on(vfs::FsProvider::symlink_metadata(
        provider.as_ref(),
        Path::new("/output"),
    ));
    assert!(
        destination.is_err(),
        "no destination mkdir after revoked chunk"
    );
}
