use std::{
    io,
    path::{Path, PathBuf},
    sync::Arc,
};

pub(crate) struct MeshFilesystemAuthority {
    filesystem: runmat_filesystem::CapturedProviderPaths,
    runtime: Option<crate::context::RuntimeContextLocalId>,
    cancellation: Option<runmat_execution::CancellationToken>,
}

impl MeshFilesystemAuthority {
    pub(crate) fn capture(paths: &[&Path]) -> io::Result<(Self, Vec<PathBuf>)> {
        let runtime = crate::context::legacy::active_local_identity();
        let cancellation = crate::interrupt::current_interrupt();
        let (filesystem, resolved) = runmat_filesystem::CapturedProviderPaths::capture(paths)?;
        let authority = Self {
            filesystem,
            runtime,
            cancellation,
        };
        authority.check()?;
        Ok((authority, resolved))
    }

    pub(crate) fn provider(&self) -> &Arc<dyn runmat_filesystem::FsProvider> {
        self.filesystem.provider()
    }

    fn provider_identity(&self) -> std::sync::Weak<dyn Send + Sync> {
        let erased: Arc<dyn Send + Sync> = self.provider().clone();
        Arc::downgrade(&erased)
    }

    pub(super) fn bind_native_location(
        &self,
        descriptor: PathBuf,
        path: PathBuf,
    ) -> io::Result<runmat_value::FeaMeshLocation> {
        self.check()?;
        let runtime = crate::context::legacy::active().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "a relative native supplied mesh requires a live study session",
            )
        })?;
        crate::context::host_allocation::require_unbounded_workspace(
            Some(&runtime),
            "fea.study",
            "a native mesh location is a live session attachment",
        )
        .map_err(|_| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "the selected workspace cannot retain a native mesh location",
            )
        })?;
        Ok(runmat_value::FeaMeshLocation::new(
            runtime.session_lease(),
            self.provider_identity(),
            self.filesystem.resource_revision(),
            descriptor,
            path,
        ))
    }

    pub(crate) fn select_native_location<'a>(
        &self,
        location: &'a runmat_value::FeaMeshLocation,
    ) -> io::Result<&'a Path> {
        self.check()?;
        let session =
            crate::context::legacy::read_active(|runtime| runtime.map(|r| r.session_lease()));
        session
            .as_ref()
            .and_then(|session| {
                location.select(
                    session,
                    &self.provider_identity(),
                    self.filesystem.resource_revision(),
                )
            })
            .ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "supplied mesh is not owned by this session and filesystem selection",
                )
            })
    }

    pub(crate) fn check_owner(&self) -> io::Result<()> {
        if self.runtime != crate::context::legacy::active_local_identity() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "original mesh invocation is no longer selected",
            ));
        }
        self.filesystem.check()?;
        let current = crate::interrupt::current_interrupt();
        let same = match (&self.cancellation, &current) {
            (Some(original), Some(current)) => original.same_generation(current),
            (None, None) => true,
            _ => false,
        };
        if !same {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "original mesh cancellation generation is no longer selected",
            ));
        }
        Ok(())
    }

    pub(crate) fn check(&self) -> io::Result<()> {
        self.check_owner()?;
        if self
            .cancellation
            .as_ref()
            .is_some_and(|original| original.is_cancelled())
            || crate::interrupt::is_cancelled()
        {
            return Err(io::Error::new(
                io::ErrorKind::Interrupted,
                "mesh operation cancelled",
            ));
        }
        Ok(())
    }

    pub(crate) async fn read(&self, path: &Path, maximum: u64) -> io::Result<Vec<u8>> {
        self.check()?;
        let metadata = self.provider().metadata(path).await;
        self.check()?;
        let oversize = || {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("encoded mesh or evidence exceeds the platform ceiling of {maximum} bytes"),
            )
        };
        if metadata?.len() > maximum {
            return Err(oversize());
        }
        let result = self.provider().read(path).await;
        // Check the original authority even when the provider responds with
        // a read error; a revoked provider's diagnostic is no longer selected.
        self.check()?;
        let bytes = result?;
        if bytes.len() as u64 > maximum {
            return Err(oversize());
        }
        Ok(bytes)
    }

    /// Participating native reads recover a durable pair before opening a
    /// member. An async project with no local workspace scope reads through
    /// its existing selected broker instead.
    pub(crate) fn read_published_workspace(
        &self,
        path: &Path,
        maximum: u64,
    ) -> io::Result<Option<Vec<u8>>> {
        self.check()?;
        let parent = path
            .parent()
            .ok_or_else(|| io::Error::other("mesh has no parent directory"))?;
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::other("mesh has no file name"))?;
        let result = match self.provider().workspace_access(parent, false, maximum) {
            Ok(scope) => scope.read(Path::new(name), maximum).map(Some),
            Err(error) if error.kind() == io::ErrorKind::Unsupported => Ok(None),
            Err(error) => Err(error),
        };
        self.check()?;
        result
    }
}

impl runmat_meshing_core::MeshingCancellationSignal for MeshFilesystemAuthority {
    fn is_cancelled(&self) -> bool {
        self.check().is_err()
    }
}
