//! The RunMat MCAD parts and assemblies a module names. The graph reads each design file for
//! the name it declares: an import must list that name, and the error for a `file =` path to a
//! design writes it into the import to use. The design's geometry comes from host inspection,
//! as for any other geometry file.

use crate::ast::{Headed, Item};
use crate::{Dialect, SourceModule};
use runmat_types::Span;

/// A part or assembly file the graph read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeaDesignSource {
    pub source: SourceModule,
    /// The part or assembly the file declares, with the span of its name in the file. `None`
    /// when the file declares none.
    pub declared: Option<(String, Span)>,
}

impl FeaDesignSource {
    pub fn new(source: SourceModule) -> Self {
        let text = String::from_utf8_lossy(&source.source);
        let declared = declared_design(source.logical_path.as_str(), &text);
        Self { source, declared }
    }

    pub fn declared_name(&self) -> Option<&str> {
        self.declared.as_ref().map(|(name, _)| name.as_str())
    }
}

/// The part or assembly the design file at `path` declares: the name of its `part <name>` or
/// `assembly <name>` declaration, whichever its extension calls for.
pub fn declared_design(path: &str, text: &str) -> Option<(String, Span)> {
    let dialect = Dialect::for_path(path)?;
    let keyword = match dialect {
        Dialect::Part => "part",
        Dialect::Assembly => "assembly",
        _ => return None,
    };
    crate::parse_source(dialect, text)
        .file()
        .items()
        .into_iter()
        .find_map(|item| match item {
            Item::Declaration(declaration) if declaration.keyword() == keyword => {
                declaration.name().map(|name| (name.text(), name.span()))
            }
            _ => None,
        })
}

#[cfg(test)]
mod tests {
    use super::declared_design;

    #[test]
    fn a_design_file_declares_its_part_or_assembly() {
        let (name, span) =
            declared_design("arms/arm.part", "// The arm.\npart arm {\n}\n").unwrap();
        assert_eq!(name, "arm");
        assert_eq!(span.start, "// The arm.\npart ".len());
        assert_eq!(
            declared_design("rig.assembly", "assembly rig {}\n").map(|(name, _)| name),
            Some("rig".to_string())
        );
        assert_eq!(declared_design("rig.assembly", "part rig {}\n"), None);
        assert_eq!(declared_design("study.fea", "geometry g {}\n"), None);
    }
}
