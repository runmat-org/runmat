use crate::{
    ContentDigest, IdentityError, NormalizedRelativePath, PackageAlias, PackageGraph, SourceId,
};
use runmat_config::project::ProjectSourceFile;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub(crate) fn compute_source_revision(
    graph_digest: &ContentDigest,
    packages: &BTreeMap<ContentDigest, PackageSourceCatalog>,
) -> Result<ContentDigest, serde_json::Error> {
    #[derive(Serialize)]
    struct Input<'a> {
        format: &'static str,
        graph_digest: &'a ContentDigest,
        packages: &'a BTreeMap<ContentDigest, PackageSourceCatalog>,
    }

    serde_json::to_vec(&Input {
        format: "runmat-source-catalog-v1",
        graph_digest,
        packages,
    })
    .map(ContentDigest::sha256)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StableSourceId {
    pub package_instance: ContentDigest,
    pub relative_path: NormalizedRelativePath,
    pub content_digest: ContentDigest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenSourceDescriptor {
    pub id: StableSourceId,
    pub qualified_name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub package_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub class_qualified_name: Option<String>,
    pub is_private: bool,
}

impl FrozenSourceDescriptor {
    pub fn class_definition_qualified_name(&self) -> Option<&str> {
        self.class_qualified_name.as_deref().or_else(|| {
            self.package_path
                .as_ref()
                .map(|_| self.qualified_name.as_str())
        })
    }

    pub fn function_qualified_name(&self) -> Option<&str> {
        if self.is_private {
            return None;
        }
        (self.package_path.is_some() || self.class_name.is_some())
            .then_some(self.qualified_name.as_str())
            .filter(|name| name.contains('.'))
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageMount {
    pub package_instance: ContentDigest,
    pub source: SourceId,
    pub logical_root: NormalizedRelativePath,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PackageSourceCatalog {
    pub package_instance: ContentDigest,
    pub local_name: String,
    pub mount: PackageMount,
    pub sources: Vec<FrozenSourceDescriptor>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SourceCatalog {
    pub packages: BTreeMap<ContentDigest, PackageSourceCatalog>,
    pub revision: ContentDigest,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProjectRevision {
    pub graph_digest: ContentDigest,
    pub source_revision: ContentDigest,
}

impl ProjectRevision {
    /// Stable namespace for compiler and executable caches derived from this project.
    pub fn cache_namespace(&self) -> String {
        format!(
            "runmat-project-v1\0{}\0{}",
            self.graph_digest, self.source_revision
        )
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenProject {
    pub manifest_path: PathBuf,
    pub workspace_root: PathBuf,
    pub graph: PackageGraph,
    pub sources: SourceCatalog,
    #[serde(with = "stable_source_path_map")]
    pub access_paths: BTreeMap<StableSourceId, PathBuf>,
    pub native_interfaces: Vec<FrozenNativeInterface>,
    pub mex_artifacts: Vec<FrozenMexArtifact>,
    pub java_artifacts: Vec<FrozenJavaArtifact>,
    pub python_artifacts: Vec<FrozenPythonArtifact>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenNativeInterface {
    pub package_instance: ContentDigest,
    pub name: String,
    pub manifest_digest: ContentDigest,
    pub manifest_path: PathBuf,
    pub library_digest: ContentDigest,
    pub library_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenMexArtifact {
    pub package_instance: ContentDigest,
    pub name: String,
    pub manifest_digest: ContentDigest,
    pub manifest_path: PathBuf,
    pub module_digest: ContentDigest,
    pub module_path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenJavaArtifact {
    pub package_instance: ContentDigest,
    pub name: String,
    pub digest: ContentDigest,
    pub path: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrozenPythonArtifact {
    pub package_instance: ContentDigest,
    pub name: String,
    pub module: String,
    pub digest: ContentDigest,
    pub path: PathBuf,
}

pub(crate) struct FrozenPackageInput {
    pub instance: ContentDigest,
    pub local_name: String,
    pub source: SourceId,
    pub root: PathBuf,
    pub files: Vec<FrozenSourceInput>,
    pub native_interfaces: Vec<FrozenNativeInterfaceInput>,
    pub mex_artifacts: Vec<FrozenMexArtifactInput>,
    pub java_artifacts: Vec<FrozenJavaArtifactInput>,
    pub python_artifacts: Vec<FrozenPythonArtifactInput>,
}

pub(crate) struct FrozenSourceInput {
    pub descriptor: ProjectSourceFile,
    pub bytes: Vec<u8>,
}

pub(crate) struct FrozenNativeInterfaceInput {
    pub name: String,
    pub manifest_path: PathBuf,
    pub manifest_bytes: Vec<u8>,
    pub library_path: PathBuf,
    pub library_bytes: Vec<u8>,
}

pub(crate) struct FrozenMexArtifactInput {
    pub name: String,
    pub manifest_path: PathBuf,
    pub manifest_bytes: Vec<u8>,
    pub module_path: PathBuf,
    pub module_bytes: Vec<u8>,
}

pub(crate) struct FrozenJavaArtifactInput {
    pub name: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
}

pub(crate) struct FrozenPythonArtifactInput {
    pub name: String,
    pub module: String,
    pub path: PathBuf,
    pub bytes: Vec<u8>,
}

pub(crate) fn assemble_frozen_project(
    manifest_path: PathBuf,
    workspace_root: PathBuf,
    graph: PackageGraph,
    package_inputs: Vec<FrozenPackageInput>,
) -> Result<FrozenProject, CatalogAssemblyError> {
    let mut packages = BTreeMap::new();
    let mut access_paths = BTreeMap::new();
    let mut native_interfaces = Vec::new();
    let mut mex_artifacts = Vec::new();
    let mut java_artifacts = Vec::new();
    let mut python_artifacts = Vec::new();
    for package in package_inputs {
        if !graph.packages.contains_key(&package.instance) {
            return Err(CatalogAssemblyError::MissingInstance(package.instance));
        }
        let mut sources = Vec::with_capacity(package.files.len());
        for file in package.files {
            let relative_path = source_relative_path(&file.descriptor)?;
            let id = StableSourceId {
                package_instance: package.instance.clone(),
                relative_path,
                content_digest: ContentDigest::sha256(&file.bytes),
            };
            let access_path = package
                .root
                .join(&file.descriptor.source_root)
                .join(&file.descriptor.relative_path);
            if access_paths.insert(id.clone(), access_path).is_some() {
                return Err(CatalogAssemblyError::DuplicateSource(id));
            }
            sources.push(FrozenSourceDescriptor {
                id,
                qualified_name: file.descriptor.qualified_name,
                package_path: file.descriptor.package_path,
                class_name: file.descriptor.class_name,
                class_qualified_name: file.descriptor.class_qualified_name,
                is_private: file.descriptor.is_private,
            });
        }
        for interface in package.native_interfaces {
            native_interfaces.push(FrozenNativeInterface {
                package_instance: package.instance.clone(),
                name: interface.name,
                manifest_digest: ContentDigest::sha256(&interface.manifest_bytes),
                manifest_path: interface.manifest_path,
                library_digest: ContentDigest::sha256(&interface.library_bytes),
                library_path: interface.library_path,
            });
        }
        for artifact in package.mex_artifacts {
            mex_artifacts.push(FrozenMexArtifact {
                package_instance: package.instance.clone(),
                name: artifact.name,
                manifest_digest: ContentDigest::sha256(&artifact.manifest_bytes),
                manifest_path: artifact.manifest_path,
                module_digest: ContentDigest::sha256(&artifact.module_bytes),
                module_path: artifact.module_path,
            });
        }
        for artifact in package.java_artifacts {
            java_artifacts.push(FrozenJavaArtifact {
                package_instance: package.instance.clone(),
                name: artifact.name,
                digest: ContentDigest::sha256(&artifact.bytes),
                path: artifact.path,
            });
        }
        for artifact in package.python_artifacts {
            python_artifacts.push(FrozenPythonArtifact {
                package_instance: package.instance.clone(),
                name: artifact.name,
                module: artifact.module,
                digest: ContentDigest::sha256(&artifact.bytes),
                path: artifact.path,
            });
        }
        sources.sort_by(|left, right| left.id.cmp(&right.id));
        let logical_root = logical_mount_root(&package.instance)?;
        packages.insert(
            package.instance.clone(),
            PackageSourceCatalog {
                package_instance: package.instance.clone(),
                local_name: package.local_name,
                mount: PackageMount {
                    package_instance: package.instance.clone(),
                    source: package.source,
                    logical_root,
                },
                sources,
            },
        );
    }
    let revision = compute_source_revision(&graph.graph_digest, &packages)
        .map_err(|error| CatalogAssemblyError::Revision(error.to_string()))?;
    native_interfaces.sort_by(|left, right| {
        (&left.package_instance, &left.name).cmp(&(&right.package_instance, &right.name))
    });
    mex_artifacts.sort_by(|left, right| {
        (&left.package_instance, &left.name).cmp(&(&right.package_instance, &right.name))
    });
    java_artifacts.sort_by(|left, right| {
        (&left.package_instance, &left.name).cmp(&(&right.package_instance, &right.name))
    });
    python_artifacts.sort_by(|left, right| {
        (&left.package_instance, &left.name).cmp(&(&right.package_instance, &right.name))
    });
    Ok(FrozenProject {
        manifest_path,
        workspace_root,
        graph,
        sources: SourceCatalog { packages, revision },
        access_paths,
        native_interfaces,
        mex_artifacts,
        java_artifacts,
        python_artifacts,
    })
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum CatalogAssemblyError {
    #[error("package graph has no instance {0}")]
    MissingInstance(ContentDigest),
    #[error("source catalog contains duplicate source identity {0:?}")]
    DuplicateSource(StableSourceId),
    #[error("invalid project source path: {0}")]
    SourcePath(#[from] IdentityError),
    #[error("failed to encode source revision: {0}")]
    Revision(String),
}

fn source_relative_path(
    source: &ProjectSourceFile,
) -> Result<NormalizedRelativePath, IdentityError> {
    NormalizedRelativePath::new(source.source_root.join(&source.relative_path)).map_err(Into::into)
}

fn logical_mount_root(identity: &ContentDigest) -> Result<NormalizedRelativePath, IdentityError> {
    NormalizedRelativePath::new(format!(
        "packages/{}",
        identity.to_string().replace(':', "_")
    ))
    .map_err(Into::into)
}

mod stable_source_path_map {
    use super::StableSourceId;
    use serde::{de::Error as _, Deserialize, Deserializer, Serialize, Serializer};
    use std::collections::BTreeMap;
    use std::path::PathBuf;

    pub fn serialize<S>(
        paths: &BTreeMap<StableSourceId, PathBuf>,
        serializer: S,
    ) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        paths.iter().collect::<Vec<_>>().serialize(serializer)
    }

    pub fn deserialize<'de, D>(
        deserializer: D,
    ) -> Result<BTreeMap<StableSourceId, PathBuf>, D::Error>
    where
        D: Deserializer<'de>,
    {
        let entries = Vec::<(StableSourceId, PathBuf)>::deserialize(deserializer)?;
        let expected_len = entries.len();
        let paths = entries.into_iter().collect::<BTreeMap<_, _>>();
        if paths.len() != expected_len {
            return Err(D::Error::custom(
                "frozen-project access paths contain duplicate source identities",
            ));
        }
        Ok(paths)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct VisibleProjectSource<'a> {
    pub package: &'a PackageSourceCatalog,
    pub source: &'a FrozenSourceDescriptor,
    pub access_path: &'a Path,
    pub dependency_alias: Option<&'a PackageAlias>,
    pub directly_visible: bool,
}

impl FrozenProject {
    /// Source-only candidates must retain the admitted manifest. Comparing the
    /// canonical manifest preserves comments/formatting freedom without changing
    /// dependency, source-root, or capability interpretation under an old graph.
    pub fn validate_root_manifest(
        &self,
        manifest: &runmat_config::project::ProjectManifest,
    ) -> Result<(), String> {
        let root = self
            .graph
            .packages
            .get(&self.graph.root)
            .ok_or("admitted root package is missing")?;
        let SourceId::Path(source) = &root.instance.source else {
            return Err("workspace candidates require an admitted path project".into());
        };
        let canonical = toml::to_string(manifest).map_err(|error| error.to_string())?;
        if ContentDigest::sha256(canonical) != source.manifest_digest {
            return Err("captured manifest differs from the admitted project; readmit the project before checking source changes".into());
        }
        Ok(())
    }
    /// Replace only the admitted root package source inventory. Dependency
    /// catalogs and graph identities remain frozen; no filesystem is consulted.
    pub fn with_root_sources(
        &self,
        files: Vec<(ProjectSourceFile, Vec<u8>)>,
    ) -> Result<Self, String> {
        let mut candidate = self.clone();
        let root = &self.graph.root;
        candidate
            .access_paths
            .retain(|id, _| &id.package_instance != root);
        let package = candidate
            .sources
            .packages
            .get_mut(root)
            .ok_or_else(|| "frozen project has no root source catalog".to_string())?;
        package.sources.clear();
        for (file, bytes) in files {
            let relative_path = source_relative_path(&file).map_err(|error| error.to_string())?;
            let access_path = self.workspace_root.join(relative_path.as_str());
            // Recompute declaration identity with the canonical source index.
            // Caller-supplied qualified names cannot grant private visibility.
            let canonical = runmat_config::project::project_source_file_from_path(
                &access_path,
                &self.workspace_root.join(&file.source_root),
                &file.source_root,
            )
            .ok_or_else(|| "candidate source is not an admitted MATLAB source".to_string())?;
            if canonical != file {
                return Err(
                    "candidate source descriptor differs from canonical project indexing".into(),
                );
            }
            let id = StableSourceId {
                package_instance: root.clone(),
                relative_path,
                content_digest: ContentDigest::sha256(&bytes),
            };
            if candidate
                .access_paths
                .insert(id.clone(), access_path)
                .is_some()
            {
                return Err("duplicate candidate source identity".into());
            }
            if package
                .sources
                .iter()
                .any(|source| source.id.relative_path == id.relative_path)
            {
                return Err("duplicate candidate source path".into());
            }
            package.sources.push(FrozenSourceDescriptor {
                id,
                qualified_name: canonical.qualified_name,
                package_path: canonical.package_path,
                class_name: canonical.class_name,
                class_qualified_name: canonical.class_qualified_name,
                is_private: canonical.is_private,
            });
        }
        package
            .sources
            .sort_by(|left, right| left.id.cmp(&right.id));
        candidate.sources.revision =
            compute_source_revision(&candidate.graph.graph_digest, &candidate.sources.packages)
                .map_err(|error| error.to_string())?;
        Ok(candidate)
    }

    pub fn source_revision(&self) -> &ContentDigest {
        &self.sources.revision
    }

    pub fn graph_digest(&self) -> &ContentDigest {
        &self.graph.graph_digest
    }

    pub fn revision(&self) -> ProjectRevision {
        ProjectRevision {
            graph_digest: self.graph.graph_digest.clone(),
            source_revision: self.sources.revision.clone(),
        }
    }

    pub fn all_sources(&self) -> impl Iterator<Item = (&FrozenSourceDescriptor, &PathBuf)> {
        self.sources
            .packages
            .values()
            .flat_map(|package| package.sources.iter())
            .filter_map(|source| self.access_paths.get(&source.id).map(|path| (source, path)))
    }

    pub fn requester_instance(&self, requester_path: &Path) -> &ContentDigest {
        self.all_sources()
            .find(|(_, path)| paths_equivalent(path, requester_path))
            .map(|(source, _)| &source.id.package_instance)
            .unwrap_or(&self.graph.root)
    }

    pub fn visible_sources(&self, requester_path: &Path) -> Vec<VisibleProjectSource<'_>> {
        let requester = self.requester_instance(requester_path);
        self.visible_sources_from(requester, |source| {
            private_source_visible(requester_path, source)
        })
    }

    /// Compute visibility for an already admitted source and package identity.
    /// The requester is canonical; a live path alias cannot change its package
    /// or grant direct access to another package's private source directory.
    pub fn visible_sources_for_selected_requester(
        &self,
        requester: &ContentDigest,
        canonical_requester_path: &Path,
    ) -> Vec<VisibleProjectSource<'_>> {
        self.visible_sources_from(requester, |source| {
            source
                .parent()
                .and_then(Path::parent)
                .zip(canonical_requester_path.parent())
                .is_some_and(|(owner, requester)| owner == requester)
        })
    }

    fn visible_sources_from(
        &self,
        requester: &ContentDigest,
        private_visible: impl Fn(&Path) -> bool,
    ) -> Vec<VisibleProjectSource<'_>> {
        let mut visible = Vec::new();
        if let Some(package) = self.sources.packages.get(requester) {
            for source in &package.sources {
                let Some(access_path) = self.access_paths.get(&source.id) else {
                    continue;
                };
                visible.push(VisibleProjectSource {
                    package,
                    source,
                    access_path,
                    dependency_alias: None,
                    directly_visible: !source.is_private || private_visible(access_path),
                });
            }
        }
        for edge in self
            .graph
            .edges
            .iter()
            .filter(|edge| &edge.from == requester)
        {
            let Some(package) = self.sources.packages.get(&edge.to) else {
                continue;
            };
            for source in package.sources.iter().filter(|source| !source.is_private) {
                if let Some(access_path) = self.access_paths.get(&source.id) {
                    visible.push(VisibleProjectSource {
                        package,
                        source,
                        access_path,
                        dependency_alias: Some(&edge.alias),
                        directly_visible: true,
                    });
                }
            }
        }
        visible
    }
}

fn private_source_visible(requester_path: &Path, private_source: &Path) -> bool {
    private_source
        .parent()
        .and_then(Path::parent)
        .zip(requester_path.parent())
        .is_some_and(|(owner, requester)| paths_equivalent(owner, requester))
}

fn paths_equivalent(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    match (std::fs::canonicalize(left), std::fs::canonicalize(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => false,
    }
}
