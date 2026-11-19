//! Shared remote transfer logic. Native and browser providers supply only
//! their own request and byte-stream mechanics.
use crate::{
    workspace::{streaming::*, WorkspacePublicationId, WorkspacePublicationOutcome},
    FileHandle,
};
use async_trait::async_trait;
use serde::{de::DeserializeOwned, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, ErrorKind};
use url::{Host, Url};

pub(super) const CONTENT_TYPE: &str = "application/cbor";
pub(super) const DOWNLOAD_BUFFER: usize = 256 * 1024;

#[async_trait(?Send)]
pub(super) trait RemoteWorkspaceTransport: Send + Sync {
    fn project_url(&self) -> &Url;
    fn preferred_upload_chunk(&self) -> usize;

    async fn control<I: Serialize, O: DeserializeOwned>(
        &self,
        route: &'static str,
        request: &I,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<O>;

    async fn download(&self, url: &Url, sink: &mut DownloadSink<'_>) -> io::Result<()>;

    async fn upload(
        &self,
        url: &Url,
        headers: &[WorkspaceContentUploadHeader],
        bytes: &[u8],
    ) -> io::Result<()>;
}

#[async_trait(?Send)]
impl<T: RemoteWorkspaceTransport> WorkspaceTransfer for T {
    async fn manifest(
        &self,
        request: &WorkspaceManifestRequest,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspaceManifestOutcome> {
        request.validate().map_err(invalid_input)?;
        let outcome = self
            .control("/collaboration/workspace/manifest", request, checkpoint)
            .await?;
        match &outcome {
            WorkspaceManifestOutcome::Page { page }
                if page.entries.len() > MAX_WORKSPACE_PAGE_ENTRIES
                    || request
                        .cursor
                        .as_ref()
                        .is_some_and(|cursor| cursor.revision != page.revision) =>
            {
                return Err(invalid_response(
                    "workspace manifest returned an invalid page",
                ));
            }
            WorkspaceManifestOutcome::MissingRoot { .. }
                if request.cursor.is_some() || request.selection.root == "/" =>
            {
                return Err(invalid_response(
                    "workspace manifest returned an invalid missing root",
                ));
            }
            _ => {}
        }
        Ok(outcome)
    }

    async fn read_file(
        &self,
        request: &WorkspaceContentReadRequest,
        expected: WorkspaceContentIdentity,
        destination: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<()> {
        request.validate().map_err(invalid_input)?;
        expected.validate().map_err(invalid_input)?;
        checkpoint()?;
        let grant: WorkspaceContentReadGrant = self
            .control("/collaboration/workspace/content/read", request, checkpoint)
            .await?;
        checkpoint()?;
        let mut sink = DownloadSink {
            expected: WorkspaceContentVerifier::new(expected),
            destination,
            checkpoint,
        };
        if let Some(url) = grant.download_url {
            let url = signed_url(self.project_url(), &url)?;
            self.download(&url, &mut sink).await?;
        } else if expected.size != 0 {
            return Err(invalid_response(
                "workspace download grant omitted nonempty content",
            ));
        }
        sink.finish().await
    }

    async fn stage_file(
        &self,
        expected: WorkspaceContentIdentity,
        source: &mut dyn FileHandle,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<StagedWorkspaceContent> {
        expected.validate().map_err(invalid_input)?;
        checkpoint()?;
        let request = WorkspaceContentUploadStart {
            content: expected,
            max_chunk_bytes: self
                .preferred_upload_chunk()
                .clamp(1, MAX_WORKSPACE_CONTENT_CHUNK_BYTES) as u32,
        };
        let session: WorkspaceContentUploadSession = self
            .control(
                "/collaboration/workspace/content/start",
                &request,
                checkpoint,
            )
            .await?;
        // Do not pass an invalid session ID back even to the abort operation.
        session.validate(request).map_err(invalid_response)?;
        let result = stage_file(self, &session, expected, source, checkpoint).await;
        if result.is_err() {
            let _: io::Result<()> = self
                .control(
                    "/collaboration/workspace/content/abort",
                    &WorkspaceContentUploadAbort {
                        session_id: session.session_id,
                    },
                    &mut || Ok(()),
                )
                .await;
        }
        result
    }

    async fn start_publication(
        &self,
        request: &WorkspacePublicationStart,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        request.selection.validate().map_err(invalid_input)?;
        self.control(
            "/collaboration/workspace/publication/start",
            request,
            checkpoint,
        )
        .await
    }

    async fn append_publication(
        &self,
        request: &WorkspacePublicationAppend,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationAppendAck> {
        let expected = request.validate().map_err(invalid_input)?;
        let ack = self
            .control(
                "/collaboration/workspace/publication/append",
                request,
                checkpoint,
            )
            .await?;
        if ack != expected {
            return Err(invalid_response(
                "workspace append acknowledged a different offset",
            ));
        }
        Ok(ack)
    }

    async fn finish_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<WorkspacePublicationOutcome> {
        let outcome = self
            .control(
                "/collaboration/workspace/publication/finish",
                request,
                checkpoint,
            )
            .await?;
        check_receipt(request.id, &outcome)?;
        Ok(outcome)
    }

    async fn lookup_publication(
        &self,
        request: &WorkspacePublicationFinish,
        checkpoint: WorkspaceTransferCheckpoint<'_>,
    ) -> io::Result<Option<WorkspacePublicationOutcome>> {
        let outcome: Option<WorkspacePublicationOutcome> = self
            .control(
                "/collaboration/workspace/publication/lookup",
                request,
                checkpoint,
            )
            .await?;
        if let Some(outcome) = &outcome {
            check_receipt(request.id, outcome)?;
        }
        Ok(outcome)
    }
}

async fn stage_file(
    transport: &impl RemoteWorkspaceTransport,
    session: &WorkspaceContentUploadSession,
    expected: WorkspaceContentIdentity,
    source: &mut dyn FileHandle,
    checkpoint: WorkspaceTransferCheckpoint<'_>,
) -> io::Result<StagedWorkspaceContent> {
    let mut verify = WorkspaceContentVerifier::new(expected);
    let mut buffer = vec![0; expected.size.min(u64::from(session.chunk_size_bytes)) as usize];
    let (mut offset, mut index) = (0_u64, 0_u64);
    while offset < expected.size {
        checkpoint()?;
        let length = (expected.size - offset).min(buffer.len() as u64) as usize;
        let mut filled = 0;
        while filled < length {
            let n = source.read_async(&mut buffer[filled..length]).await?;
            checkpoint()?;
            if n == 0 || n > length - filled {
                return Err(invalid_response(
                    "staged workspace input ended before its stated size",
                ));
            }
            filled += n;
        }
        let chunk = &buffer[..length];
        verify.update(chunk).map_err(invalid_response)?;
        let request = WorkspaceContentUploadChunk {
            session_id: session.session_id.clone(),
            index,
            offset,
            content: WorkspaceContentIdentity {
                size: length as u64,
                sha256: WorkspaceContentDigest(Sha256::digest(chunk).into()),
            },
        };
        let target: WorkspaceContentUploadTarget = transport
            .control(
                "/collaboration/workspace/content/chunk",
                &request,
                checkpoint,
            )
            .await?;
        checkpoint()?;
        if target.index != index || !allowed_headers(&target.headers) {
            return Err(invalid_response("invalid staged workspace upload target"));
        }
        let url = signed_url(transport.project_url(), &target.upload_url)?;
        transport.upload(&url, &target.headers, chunk).await?;
        offset += length as u64;
        index += 1;
    }

    checkpoint()?;
    if source.read_async(&mut [0]).await? != 0 {
        return Err(invalid_response(
            "staged workspace input exceeds its stated size",
        ));
    }
    verify.verify().map_err(invalid_response)?;
    checkpoint()?;
    let receipt: StagedWorkspaceContent = transport
        .control(
            "/collaboration/workspace/content/complete",
            &WorkspaceContentUploadComplete {
                session_id: session.session_id.clone(),
                chunk_count: index,
            },
            checkpoint,
        )
        .await?;
    checkpoint()?;
    receipt.validate().map_err(invalid_response)?;
    if receipt.content != expected {
        return Err(invalid_response(
            "staged workspace receipt changed the content identity",
        ));
    }
    Ok(receipt)
}

pub(super) struct DownloadSink<'a> {
    expected: WorkspaceContentVerifier,
    destination: &'a mut dyn FileHandle,
    checkpoint: WorkspaceTransferCheckpoint<'a>,
}

impl DownloadSink<'_> {
    pub(super) fn checkpoint(&mut self) -> io::Result<()> {
        (self.checkpoint)()
    }

    pub(super) async fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        self.checkpoint()?;
        self.expected.update(bytes).map_err(invalid_response)?;
        while !bytes.is_empty() {
            let written = self.destination.write_async(bytes).await?;
            self.checkpoint()?;
            if written == 0 || written > bytes.len() {
                return Err(io::Error::new(
                    ErrorKind::WriteZero,
                    "workspace staging write stalled",
                ));
            }
            bytes = &bytes[written..];
        }
        Ok(())
    }

    async fn finish(mut self) -> io::Result<()> {
        self.checkpoint()?;
        self.expected.verify().map_err(invalid_response)?;
        self.destination.flush_async().await?;
        (self.checkpoint)()
    }
}

fn signed_url(project: &Url, candidate: &str) -> io::Result<Url> {
    let url =
        Url::parse(candidate).map_err(|_| invalid_response("invalid workspace object URL"))?;
    let local = |url: &Url| match url.host() {
        Some(Host::Ipv4(ip)) => ip.is_loopback(),
        Some(Host::Ipv6(ip)) => ip.is_loopback(),
        Some(Host::Domain(host)) => host == "localhost",
        None => false,
    };
    if url.host().is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.fragment().is_some()
        || !(url.scheme() == "https"
            || (project.scheme() == "http"
                && local(project)
                && url.scheme() == "http"
                && local(&url)))
    {
        return Err(invalid_response("untrusted workspace object URL"));
    }
    Ok(url)
}

fn allowed_headers(headers: &[WorkspaceContentUploadHeader]) -> bool {
    headers.len() <= 32
        && headers.iter().enumerate().all(|(i, header)| {
            !header.name.eq_ignore_ascii_case("authorization")
                && !header.name.eq_ignore_ascii_case("cookie")
                && !header.name.eq_ignore_ascii_case("proxy-authorization")
                && !headers[..i]
                    .iter()
                    .any(|prior| prior.name.eq_ignore_ascii_case(&header.name))
        })
}

fn check_receipt(
    id: WorkspacePublicationId,
    outcome: &WorkspacePublicationOutcome,
) -> io::Result<()> {
    match outcome {
        WorkspacePublicationOutcome::Published { receipt }
        | WorkspacePublicationOutcome::CommittedPendingRecovery { receipt }
        | WorkspacePublicationOutcome::DurabilityIndeterminate { receipt }
            if receipt.id != id =>
        {
            Err(invalid_response(
                "workspace publication receipt belongs to another operation",
            ))
        }
        _ => Ok(()),
    }
}

fn invalid_input(error: WorkspaceTransferError) -> io::Error {
    io::Error::new(ErrorKind::InvalidInput, error)
}

pub(super) fn invalid_response(error: impl std::fmt::Display) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, error.to_string())
}

pub(super) fn status_error(status: u16) -> io::Error {
    let kind = match status {
        400 | 422 => ErrorKind::InvalidInput,
        401 | 403 => ErrorKind::PermissionDenied,
        404 => ErrorKind::NotFound,
        409 => ErrorKind::AlreadyExists,
        426 => ErrorKind::Unsupported,
        429 => ErrorKind::WouldBlock,
        _ => ErrorKind::Other,
    };
    io::Error::new(kind, format!("workspace transfer HTTP status {status}"))
}
