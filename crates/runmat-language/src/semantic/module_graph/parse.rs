use crate::{parse_fea, FeaDiagnostic, ParsedFeaModule, SourceModule};

impl ParsedFeaModule {
    pub fn from_source(source: SourceModule) -> Self {
        match String::from_utf8(source.source.clone()) {
            Ok(text) => {
                let syntax = parse_fea(text);
                let diagnostics = crate::semantic::module_graph::syntax_diagnostics(
                    &source.logical_path,
                    &syntax.diagnostics,
                );
                Self {
                    source,
                    syntax: Some(syntax),
                    diagnostics,
                }
            }
            Err(error) => Self {
                diagnostics: vec![FeaDiagnostic::error(
                    "fea.source.encoding",
                    format!("FEA source is not valid UTF-8: {error}"),
                    crate::FeaDiagnosticPhase::Syntax,
                    None,
                )],
                source,
                syntax: None,
            },
        }
    }
}
