use super::*;
use crate::tree::NodeKind;

impl FeaParser {
    /// `import { a, b as c } from "<path>"`. The 0.7.2 form `import <kind> <name> from "<path>"`
    /// parses far enough to report the list form to write, and stands for it.
    pub(super) fn parse_import(&mut self, start: usize, end: usize) -> Option<FeaImport> {
        let significant = self.significant(start, end);
        let fallback = self.range_span(start, end);
        // Match the import's syntax node. The terminator's CR and any trailing
        // spaces/comments are trivia, outside the import.
        let span = self
            .trimmed_range(start, end)
            .map_or(fallback, |range| range.span);
        let usage = "`.fea` imports name what they take: `import { <name>, <name> as <alias> } from \"<path>\"`";
        let Some(&second) = significant.get(1) else {
            self.import_error(fallback, usage.to_string());
            return None;
        };
        if self.kind(second).is_some_and(is_import_kind_word) {
            return self.parse_kind_word_import(&significant, span);
        }
        if !self.at(second, FeaTokenKind::LeftBrace) {
            self.import_error(self.token(second).span, usage.to_string());
            return None;
        }
        let mut names = Vec::new();
        let mut cursor = 2;
        loop {
            let Some(&index) = significant.get(cursor) else {
                self.import_error(span, "expected `}` to close the import list".to_string());
                return None;
            };
            if self.at(index, FeaTokenKind::RightBrace) {
                cursor += 1;
                break;
            }
            let name = self.name(index, FeaSyntaxDiagnosticKind::ExpectedIdentifier)?;
            cursor += 1;
            let mut alias = None;
            if significant
                .get(cursor)
                .is_some_and(|index| self.lexeme(*index) == "as")
            {
                let Some(&alias_index) = significant.get(cursor + 1) else {
                    self.import_error(span, "expected a name after `as`".to_string());
                    return None;
                };
                alias = Some(self.name(alias_index, FeaSyntaxDiagnosticKind::ExpectedIdentifier)?);
                cursor += 2;
            }
            names.push(FeaImportName { name, alias });
            match significant.get(cursor) {
                Some(index) if self.at(*index, FeaTokenKind::Comma) => cursor += 1,
                Some(index) if self.at(*index, FeaTokenKind::RightBrace) => {}
                Some(index) => {
                    self.import_error(
                        self.token(*index).span,
                        "expected `,` or `}` in the import list".to_string(),
                    );
                    return None;
                }
                None => {}
            }
        }
        if names.is_empty() {
            self.import_error(self.token(second).span, usage.to_string());
            return None;
        }
        let (source, source_span) = self.import_source(&significant, cursor, span)?;
        Some(FeaImport {
            names,
            source,
            source_span,
            span,
        })
    }

    /// `from "<path>"` at `significant[cursor]`, and nothing after it.
    fn import_source(
        &mut self,
        significant: &[usize],
        cursor: usize,
        span: Span,
    ) -> Option<(String, Span)> {
        match significant.get(cursor) {
            Some(index) if self.at(*index, FeaTokenKind::Keyword(FeaKeyword::From)) => {}
            other => {
                let at = other.map_or(span, |index| self.token(*index).span);
                self.import_error(at, "expected `from` in FEA import".to_string());
                return None;
            }
        }
        let Some(&index) = significant.get(cursor + 1) else {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::ExpectedString,
                span,
                message: "expected a quoted source path in FEA import".to_string(),
            });
            return None;
        };
        if !self.at(index, FeaTokenKind::String) {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::ExpectedString,
                span: self.token(index).span,
                message: "expected a quoted source path in FEA import".to_string(),
            });
            return None;
        }
        self.tree.node(NodeKind::StringLiteral, index, index + 1);
        if let Some(&extra) = significant.get(cursor + 2) {
            self.import_error(
                self.token(extra).span,
                "unexpected token after FEA import source".to_string(),
            );
        }
        Some((decode_string(self.lexeme(index)), self.token(index).span))
    }

    /// The 0.7.2 form `import <kind> <name> from "<path>"`: an error that prints the import to
    /// write. The import still stands for that name, so one error covers the line.
    fn parse_kind_word_import(&mut self, significant: &[usize], span: Span) -> Option<FeaImport> {
        let kind_word = self.lexeme(significant[1]).to_string();
        let name = significant
            .get(2)
            .and_then(|index| self.name(*index, FeaSyntaxDiagnosticKind::ExpectedIdentifier));
        let source = match name {
            Some(_) => self.import_source(significant, 3, span),
            None => None,
        };
        let (Some(name), Some((source, source_span))) = (name, source) else {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::ImportKindWord,
                span: self.token(significant[1]).span,
                message: format!(
                    "`.fea` imports take no kind word: write `import {{ <name> }} from \"<path>\"` in place of `import {kind_word} …`"
                ),
            });
            return None;
        };
        self.diagnostics.push(FeaSyntaxDiagnostic {
            code: None,
            kind: FeaSyntaxDiagnosticKind::ImportKindWord,
            span,
            message: format!(
                "write `import {{ {} }} from {}` in place of `import {kind_word} {} from …`",
                name.text,
                self.lexeme(significant[4]),
                name.text,
            ),
        });
        Some(FeaImport {
            names: vec![FeaImportName { name, alias: None }],
            source,
            source_span,
            span,
        })
    }

    fn import_error(&mut self, span: Span, message: String) {
        self.diagnostics.push(FeaSyntaxDiagnostic {
            code: None,
            kind: FeaSyntaxDiagnosticKind::ExpectedToken,
            span,
            message,
        });
    }

    pub(super) fn parse_declaration(&mut self, start: usize) -> (Option<FeaDeclaration>, usize) {
        let Some(FeaTokenKind::Keyword(keyword)) = self.kind(start) else {
            return (None, start + 1);
        };
        let Some(kind) = declaration_kind(keyword) else {
            return (None, start + 1);
        };
        let name_index = self.next_significant(start + 1);
        let name = name_index
            .and_then(|index| self.name(index, FeaSyntaxDiagnosticKind::ExpectedIdentifier));
        let mut cursor = name_index.map_or(start + 1, |index| index + 1);
        let mut open = None;
        while !self.at(cursor, FeaTokenKind::EndOfFile) {
            if self.at(cursor, FeaTokenKind::LeftBrace) {
                open = Some(cursor);
                break;
            }
            if self.is_newline(cursor) || self.at(cursor, FeaTokenKind::Semicolon) {
                break;
            }
            cursor += 1;
        }
        let Some(open) = open else {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::ExpectedToken,
                span: self.token(cursor.min(self.stream.tokens.len() - 1)).span,
                message: "expected `{` to begin FEA declaration".to_string(),
            });
            return (None, self.consume_terminator(self.statement_end(start)));
        };
        let (body, next) = self.parse_block(open);
        let header_start = name_index.map_or(start + 1, |index| index + 1);
        let header = self.token_range(header_start, open);
        if let Some(range) = self.trimmed_range(header_start, open) {
            self.tree.node(NodeKind::Header, range.start, range.end);
        }
        let header_significant = self.significant(header_start, open);
        let source = self.declaration_source(kind, &header_significant, header.span);
        let material_source = self.material_source(kind, &header_significant, header.span);
        let target = self.mesh_target(kind, &header_significant, header.span);
        let span = Span {
            start: self.token(start).span.start,
            end: body.span.end,
        };
        (
            name.map(|name| FeaDeclaration {
                kind,
                name,
                source,
                material_source,
                target,
                header,
                body,
                span,
            }),
            next,
        )
    }

    fn material_source(
        &mut self,
        kind: FeaDeclarationKind,
        header: &[usize],
        span: Span,
    ) -> Option<FeaExpression> {
        if kind != FeaDeclarationKind::Material
            || !header
                .first()
                .is_some_and(|index| self.at(*index, FeaTokenKind::Keyword(FeaKeyword::From)))
        {
            return None;
        }
        Some(self.parse_expression_indices(&header[1..], span))
    }

    fn declaration_source(
        &mut self,
        kind: FeaDeclarationKind,
        header: &[usize],
        span: Span,
    ) -> Option<FeaReference> {
        let prefix_matches = match kind {
            FeaDeclarationKind::Geometry => header
                .first()
                .is_some_and(|index| self.at(*index, FeaTokenKind::Keyword(FeaKeyword::From))),
            FeaDeclarationKind::Sweep => header
                .first()
                .is_some_and(|index| self.at(*index, FeaTokenKind::Keyword(FeaKeyword::Over))),
            _ => false,
        };
        if !prefix_matches {
            return None;
        }
        let reference = self.parse_reference_indices(&header[1..]);
        if reference.is_none() {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::InvalidExpression,
                span,
                message: match kind {
                    FeaDeclarationKind::Geometry => {
                        "expected a geometry reference after `from`".to_string()
                    }
                    FeaDeclarationKind::Sweep => {
                        "expected a study reference after `over`".to_string()
                    }
                    _ => unreachable!(),
                },
            });
        }
        reference
    }

    fn mesh_target(
        &mut self,
        kind: FeaDeclarationKind,
        header: &[usize],
        span: Span,
    ) -> Option<FeaReference> {
        if kind != FeaDeclarationKind::Mesh
            || !header
                .first()
                .is_some_and(|index| self.at(*index, FeaTokenKind::Keyword(FeaKeyword::On)))
        {
            return None;
        }
        let reference = self.parse_reference_indices(&header[1..]);
        if reference.is_none() {
            self.diagnostics.push(FeaSyntaxDiagnostic {
                code: None,
                kind: FeaSyntaxDiagnosticKind::InvalidExpression,
                span,
                message: "expected a geometry reference after `on`".to_string(),
            });
        }
        reference
    }
}
