//! Native qualification can select one exact authored plugin source. The
//! ordinary source loader still owns every lookup/read and all compilation.
use std::path::{Path, PathBuf};

use runmat_execution::Digest;
use runmat_parser::{ClassParentSyntax, ParserOptions, Stmt};
use runmat_runtime::{build_runtime_error, RuntimeError};
use runmat_types::ClassIdentity;

pub(in crate::session) struct SelectedParallelPluginSource {
    path: PathBuf,
    class: ClassIdentity,
    revision: Digest,
}

impl SelectedParallelPluginSource {
    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::session) fn matches_issued_class(
        &self,
        class: &ClassIdentity,
        source: &runmat_runtime::source_context::SelectedProgramSourceOwner,
    ) -> bool {
        &self.class == class
            && source.portable_map().entries.iter().any(|entry| {
                entry.content_revision == self.revision
                    && std::path::Path::new(&entry.relative_path).file_name()
                        == self.path.file_name()
            })
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub(in crate::session) fn new(
        path: PathBuf,
        class: ClassIdentity,
        revision: Digest,
    ) -> Result<Self, RuntimeError> {
        let leaf = class.display_name().rsplit('.').next();
        if !path.is_absolute()
            || path.extension().and_then(|ext| ext.to_str()) != Some("m")
            || path.file_stem().and_then(|stem| stem.to_str()) != leaf
        {
            return Err(rejected(
                "select the absolute .m file of the authored plugin class",
            ));
        }
        Ok(Self {
            path,
            class,
            revision,
        })
    }

    pub(in crate::session) fn select(
        &self,
        requested: &str,
        path: &Path,
        revision: &Digest,
    ) -> Result<bool, RuntimeError> {
        if path != self.path.as_path() || requested != self.class.display_name() {
            return Ok(false);
        }
        if revision != &self.revision {
            return Err(rejected("the selected authored plugin source changed"));
        }
        Ok(true)
    }
}

pub(super) fn parser_profile(compat: runmat_parser::CompatMode, selected: bool) -> ParserOptions {
    let options = ParserOptions::new(compat);
    if selected {
        options.with_staged_class_inheritance()
    } else {
        options
    }
}

pub(super) fn check_authored_class(body: &[Stmt], requested: &str) -> Result<(), RuntimeError> {
    use runmat_types::standard::{UNIT_TEST_PARALLELIZABLE, UNIT_TEST_RUNNER_PLUGIN};

    let mut declarations = body.iter().filter_map(|stmt| match stmt {
        Stmt::ClassDef {
            name,
            direct_superclasses,
            ..
        } => Some((name.as_str(), direct_superclasses)),
        _ => None,
    });
    let Some((name, Some(ClassParentSyntax { names, .. }))) = declarations.next() else {
        return Err(rejected(
            "the selected source must declare the authored parallel plugin",
        ));
    };
    let exact_source = runmat_static_analysis::project::composition::is_class_source_body(body)
        && declarations.next().is_none()
        && (name == requested || requested.rsplit('.').next() == Some(name));
    if !exact_source
        || names.len() != 2
        || !names
            .iter()
            .any(|name| name == UNIT_TEST_RUNNER_PLUGIN.display_name())
        || !names
            .iter()
            .any(|name| name == UNIT_TEST_PARALLELIZABLE.display_name())
    {
        return Err(rejected(
            "the selected authored plugin must directly declare both framework parents",
        ));
    }
    Ok(())
}

fn rejected(message: &'static str) -> RuntimeError {
    build_runtime_error(message)
        .with_identifier("RunMat:Testing:SelectedPluginSource")
        .build()
}
