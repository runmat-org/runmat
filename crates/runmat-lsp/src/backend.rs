use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use crate::core::analysis::{
    analyze_document_with_compat_and_source, completion_with_last_good, definition_locations_at,
    diagnostics_for_document, document_symbols, formatting_edits, function_definitions_in_document,
    function_references_in_document, hover_with_last_good, quick_information_at,
    references_locations_at, rename_subject_at, rename_subject_has_collision,
    semantic_document_facts, semantic_tokens_full, semantic_tokens_legend, signature_help_at,
    CompatMode, DocumentAnalysis, LastGoodAnalysis,
};
use crate::core::design::DesignDocumentAnalysis;
use crate::core::fea::FeaDocumentAnalysis;
use crate::core::position::position_to_offset;
use crate::core::project::ProjectContext;
use crate::core::workspace::{
    merge_workspace_symbols, path_to_uri, uri_to_path, workspace_symbols_from_documents,
    workspace_symbols_with_project,
};
use log::{debug, info};
use runmat_config::runtime::{ConfigLoader, LanguageCompatMode};
use serde_json::json;
use tokio::sync::RwLock;
use tower_lsp::jsonrpc::Result as RpcResult;
use tower_lsp::lsp_types::notification::Notification;
use tower_lsp::lsp_types::{
    CompletionOptions, CompletionParams, CompletionResponse, DidChangeConfigurationParams,
    DidChangeTextDocumentParams, DidChangeWorkspaceFoldersParams, DidCloseTextDocumentParams,
    DidOpenTextDocumentParams, DidSaveTextDocumentParams, DocumentFormattingParams,
    DocumentSymbolParams, DocumentSymbolResponse, GotoDefinitionParams, GotoDefinitionResponse,
    Hover, HoverParams, HoverProviderCapability, InitializeParams, InitializeResult,
    InitializedParams, Location, MessageType, OneOf, PositionEncodingKind, ReferenceParams,
    SemanticTokensOptions, SemanticTokensParams, SemanticTokensResult,
    SemanticTokensServerCapabilities, ServerCapabilities, ServerInfo, SignatureHelp,
    SignatureHelpOptions, SignatureHelpParams, TextDocumentContentChangeEvent,
    TextDocumentIdentifier, TextDocumentPositionParams, TextDocumentSyncCapability,
    TextDocumentSyncKind, TextEdit, Url, WorkspaceFoldersServerCapabilities,
    WorkspaceServerCapabilities, WorkspaceSymbolParams,
};
use tower_lsp::{async_trait, Client, LanguageServer};

mod design;
mod fea;
mod m_imports;
mod rename;
// Cargo substitutes this at compile time so we can surface the precise build version in logs.
const SERVER_VERSION: &str = env!("CARGO_PKG_VERSION");

struct RunmatStatusNotification;

impl Notification for RunmatStatusNotification {
    type Params = serde_json::Value;
    const METHOD: &'static str = "runmat/status";
}

#[derive(Clone, Default)]
struct DocumentState {
    text: String,
    version: Option<i32>,
    analysis: Option<DocumentAnalysis>,
    /// The last analysis with a semantic model, for completion and hover
    /// while the current text does not parse.
    last_good: Option<std::sync::Arc<LastGoodAnalysis>>,
    fea_analysis: Option<FeaDocumentAnalysis>,
    design_analysis: Option<DesignDocumentAnalysis>,
}

struct AnalyzerState {
    documents: HashMap<Url, DocumentState>,
    compat_mode: CompatMode,
    workspace_roots: Vec<PathBuf>,
    project_cache: Option<ProjectCache>,
    /// `.m` call results the host ran, by call key (`runmat/designValues`).
    design_values: crate::core::design::DesignValues,
}

#[derive(Clone)]
struct CachedProjectDoc {
    uri: Url,
    text: String,
    analysis: DocumentAnalysis,
}

#[derive(Clone)]
struct ProjectCache {
    manifest_path: PathBuf,
    graph_digest: runmat_package::ContentDigest,
    source_revision: runmat_package::ContentDigest,
    compat_mode: CompatMode,
    files: HashMap<PathBuf, CachedProjectDoc>,
}

fn parser_compat(mode: LanguageCompatMode) -> CompatMode {
    match mode {
        LanguageCompatMode::RunMat => CompatMode::RunMat,
        LanguageCompatMode::Matlab => CompatMode::Matlab,
        LanguageCompatMode::Strict => CompatMode::Strict,
    }
}

pub struct RunMatLanguageServer {
    client: Client,
    state: Arc<RwLock<AnalyzerState>>,
}

impl RunMatLanguageServer {
    pub fn new(client: Client) -> Self {
        Self {
            client,
            state: Arc::new(RwLock::new(AnalyzerState {
                documents: HashMap::new(),
                compat_mode: CompatMode::RunMat,
                workspace_roots: Vec::new(),
                project_cache: None,
                design_values: Default::default(),
            })),
        }
    }

    /// Revision-bound semantic test discovery. The request carries the exact
    /// frozen sources, including any intentionally selected editor overlays;
    /// the language server never re-resolves the project for this operation.
    pub async fn discover_tests(
        &self,
        snapshot: runmat_test::discovery::FrozenTestRunSnapshot,
    ) -> RpcResult<runmat_test::discovery::TestDiscovery> {
        let compat = self.state.read().await.compat_mode;
        Ok(runmat_static_analysis::testing::discover_frozen_tests(
            &snapshot, compat,
        ))
    }

    pub async fn quick_information(
        &self,
        params: TextDocumentPositionParams,
    ) -> RpcResult<Option<runmat_static_analysis::semantic::SemanticQuickInformation>> {
        let state = self.state.read().await;
        let Some(document) = state.documents.get(&params.text_document.uri) else {
            return Ok(None);
        };
        let Some(analysis) = document.analysis.as_ref() else {
            return Ok(None);
        };
        Ok(quick_information_at(
            &document.text,
            analysis,
            &params.position,
        ))
    }

    pub async fn semantic_facts(
        &self,
        params: TextDocumentIdentifier,
    ) -> RpcResult<Option<runmat_static_analysis::semantic::SemanticDocumentFacts>> {
        let state = self.state.read().await;
        Ok(state
            .documents
            .get(&params.uri)
            .and_then(|document| document.analysis.as_ref())
            .and_then(semantic_document_facts)
            .cloned())
    }

    async fn update_document(&self, uri: Url, text: String, version: Option<i32>) {
        {
            let mut state = self.state.write().await;
            let entry = state.documents.entry(uri.clone()).or_default();
            entry.text = text;
            entry.version = version;
        }
        self.reanalyze(&uri).await;
    }

    async fn reanalyze(&self, uri: &Url) {
        if design::reanalyze(self, uri).await {
            return;
        }
        if fea::reanalyze(self, uri).await {
            return;
        }
        let Some((analysis, previous_exports, new_exports)) = self.analyze_and_store(uri).await
        else {
            return;
        };
        self.publish_status_and_diagnostics(uri, &analysis).await;

        let changed_symbols = symmetric_diff_symbols(&previous_exports, &new_exports);
        if !changed_symbols.is_empty() {
            let dependent_uris = self
                .collect_dependent_documents(uri, &changed_symbols)
                .await;
            for dependent in dependent_uris {
                if let Some((analysis, _, _)) = self.analyze_and_store(&dependent).await {
                    self.publish_status_and_diagnostics(&dependent, &analysis)
                        .await;
                }
            }
        }
        fea::reanalyze_open_documents(self).await;
    }

    /// The compiled design document at `uri`, when it is one.
    async fn design_of(&self, uri: &Url) -> Option<DesignDocumentAnalysis> {
        self.state
            .read()
            .await
            .documents
            .get(uri)
            .and_then(|document| document.design_analysis.clone())
    }

    async fn analyze_and_store(
        &self,
        uri: &Url,
    ) -> Option<(
        DocumentAnalysis,
        std::collections::HashSet<String>,
        std::collections::HashSet<String>,
    )> {
        let previous_exports = {
            let state = self.state.read().await;
            state
                .documents
                .get(uri)
                .and_then(|doc| doc.analysis.as_ref())
                .and_then(|analysis| analysis.semantic.as_ref())
                .map(|semantic| semantic.exported_symbols.clone())
                .unwrap_or_default()
        };
        let compat = {
            let state = self.state.read().await;
            state.compat_mode
        };
        let (text, source_name) = {
            let state = self.state.read().await;
            let doc = state.documents.get(uri)?;
            let source_name = uri_to_path(uri).and_then(|path| path.to_str().map(str::to_string));
            (doc.text.clone(), source_name)
        };
        let analysis =
            analyze_document_with_compat_and_source(&text, compat, source_name.as_deref());
        let new_exports = analysis
            .semantic
            .as_ref()
            .map(|semantic| semantic.exported_symbols.clone())
            .unwrap_or_default();
        {
            let mut state = self.state.write().await;
            let doc = state.documents.get_mut(uri)?;
            doc.analysis = Some(analysis.clone());
            doc.last_good = LastGoodAnalysis::retain(doc.last_good.take(), &text, &analysis);
            if let Some(cache) = state.project_cache.as_mut() {
                if let Some(path) = uri_to_path(uri) {
                    if cache.files.contains_key(&path) {
                        cache.files.insert(
                            path,
                            CachedProjectDoc {
                                uri: uri.clone(),
                                text: text.clone(),
                                analysis: analysis.clone(),
                            },
                        );
                    }
                }
            }
        }
        Some((analysis, previous_exports, new_exports))
    }

    async fn publish_status_and_diagnostics(&self, uri: &Url, analysis: &DocumentAnalysis) {
        let status_payload = json!({
            "message": analysis.status_message(),
        });
        let _ = self
            .client
            .send_notification::<RunmatStatusNotification>(status_payload)
            .await;

        self.publish_diagnostics(uri, analysis).await;
    }

    async fn publish_diagnostics(&self, uri: &Url, analysis: &DocumentAnalysis) {
        let text = {
            let state = self.state.read().await;
            state
                .documents
                .get(uri)
                .map(|doc| doc.text.clone())
                .unwrap_or_default()
        };

        let mut diagnostics = diagnostics_for_document(&text, analysis);
        diagnostics.extend(self.m_import_diagnostics(uri, &text).await);

        self.client
            .publish_diagnostics(uri.clone(), diagnostics, None)
            .await;
    }

    async fn remove_document(&self, uri: &Url) {
        {
            let mut state = self.state.write().await;
            state.documents.remove(uri);
            if let Some(cache) = state.project_cache.as_mut() {
                if let Some(path) = uri_to_path(uri) {
                    cache.files.remove(&path);
                }
            }
        }
        self.client
            .publish_diagnostics(uri.clone(), Vec::new(), None)
            .await;
    }

    fn apply_change(text: &mut String, change: TextDocumentContentChangeEvent) {
        if let Some(range) = change.range {
            let start_offset = position_to_offset(text, &range.start);
            let end_offset = position_to_offset(text, &range.end);
            if start_offset <= end_offset && end_offset <= text.len() {
                text.replace_range(start_offset..end_offset, &change.text);
            } else {
                *text = change.text;
            }
        } else {
            *text = change.text;
        }
    }

    async fn collect_dependent_documents(
        &self,
        changed_uri: &Url,
        changed_symbols: &std::collections::HashSet<String>,
    ) -> Vec<Url> {
        let state = self.state.read().await;
        dependent_documents_for_symbols(&state.documents, changed_uri, changed_symbols)
    }

    async fn ensure_project_cache(&self, anchor_uri: Option<&Url>) -> Option<ProjectCache> {
        let (compat_mode, workspace_roots, open_docs) = {
            let state = self.state.read().await;
            let open_docs = state
                .documents
                .iter()
                .filter_map(|(uri, doc)| {
                    doc.analysis
                        .as_ref()
                        .map(|analysis| (uri.clone(), doc.text.clone(), analysis.clone()))
                })
                .collect::<Vec<_>>();
            (state.compat_mode, state.workspace_roots.clone(), open_docs)
        };

        let start_hint = anchor_uri
            .and_then(uri_file_path_string)
            .or_else(|| {
                open_docs
                    .first()
                    .and_then(|(uri, _, _)| uri_file_path_string(uri))
            })
            .or_else(|| {
                workspace_roots
                    .first()
                    .and_then(|path| path.to_str().map(str::to_owned))
            });

        let context = ProjectContext::discover_from_source_name(start_hint.as_deref())?;
        let manifest_path = context.manifest_path().to_path_buf();
        let graph_digest = context.graph_digest().clone();
        let source_revision = context.source_revision().clone();

        let existing = {
            let state = self.state.read().await;
            state.project_cache.clone()
        };

        if let Some(cache) = existing {
            if cache.manifest_path == manifest_path
                && cache.graph_digest == graph_digest
                && cache.source_revision == source_revision
                && cache.compat_mode == compat_mode
            {
                let mut updated = cache;
                for (uri, text, analysis) in open_docs {
                    if let Some(path) = uri_to_path(&uri) {
                        updated.files.insert(
                            path,
                            CachedProjectDoc {
                                uri,
                                text,
                                analysis,
                            },
                        );
                    }
                }
                let mut state = self.state.write().await;
                state.project_cache = Some(updated.clone());
                return Some(updated);
            }
        }

        let mut files = HashMap::new();
        let open_doc_by_path = open_docs
            .iter()
            .filter_map(|(uri, text, analysis)| {
                uri_to_path(uri).map(|path| (path, (uri.clone(), text.clone(), analysis.clone())))
            })
            .collect::<HashMap<_, _>>();

        for source_file in context.visible_source_files() {
            if let Some((uri, text, analysis)) = open_doc_by_path.get(source_file) {
                files.insert(
                    source_file.clone(),
                    CachedProjectDoc {
                        uri: uri.clone(),
                        text: text.clone(),
                        analysis: analysis.clone(),
                    },
                );
                continue;
            }
            let text =
                futures::executor::block_on(runmat_filesystem::read_to_string_async(source_file))
                    .ok()?;
            let source_name = source_file.to_str();
            let analysis = analyze_document_with_compat_and_source(&text, compat_mode, source_name);
            let uri = path_to_uri(source_file)?;
            files.insert(
                source_file.clone(),
                CachedProjectDoc {
                    uri,
                    text,
                    analysis,
                },
            );
        }

        let cache = ProjectCache {
            manifest_path,
            graph_digest,
            source_revision,
            compat_mode,
            files,
        };
        let mut state = self.state.write().await;
        state.project_cache = Some(cache.clone());
        Some(cache)
    }
}

fn symmetric_diff_symbols(
    before: &std::collections::HashSet<String>,
    after: &std::collections::HashSet<String>,
) -> std::collections::HashSet<String> {
    before
        .symmetric_difference(after)
        .cloned()
        .collect::<std::collections::HashSet<_>>()
}

fn uri_file_path_string(uri: &Url) -> Option<String> {
    uri_to_path(uri).and_then(|path| path.to_str().map(str::to_owned))
}

fn symbol_name_under_cursor(
    text: &str,
    analysis: &DocumentAnalysis,
    position: &tower_lsp::lsp_types::Position,
) -> Option<String> {
    let offset = position_to_offset(text, position);
    analysis
        .tokens
        .iter()
        .find(|token| token.start <= offset && offset < token.end)
        .map(|token| token.lexeme.clone())
}

fn dedupe_location_vec(locations: &mut Vec<Location>) {
    let mut seen = std::collections::HashSet::new();
    locations.retain(|loc| {
        let key = format!(
            "{}:{}:{}:{}:{}",
            loc.uri,
            loc.range.start.line,
            loc.range.start.character,
            loc.range.end.line,
            loc.range.end.character
        );
        seen.insert(key)
    });
}

fn dependent_documents_for_symbols(
    documents: &HashMap<Url, DocumentState>,
    changed_uri: &Url,
    changed_symbols: &std::collections::HashSet<String>,
) -> Vec<Url> {
    documents
        .iter()
        .filter_map(|(uri, doc)| {
            if uri == changed_uri {
                return None;
            }
            let referenced = doc
                .analysis
                .as_ref()
                .and_then(|analysis| analysis.semantic.as_ref())
                .map(|semantic| &semantic.referenced_symbols)?;
            if referenced
                .iter()
                .any(|symbol| changed_symbols.contains(symbol))
            {
                Some(uri.clone())
            } else {
                None
            }
        })
        .collect()
}

#[async_trait]
impl LanguageServer for RunMatLanguageServer {
    async fn initialize(&self, params: InitializeParams) -> RpcResult<InitializeResult> {
        info!("Initializing RunMat language server v{}", SERVER_VERSION);
        let server_info = Some(ServerInfo {
            name: "RunMat Language Server".into(),
            version: Some(SERVER_VERSION.to_string()),
        });

        let mut resolved_compat = params
            .initialization_options
            .as_ref()
            .and_then(parse_compat_mode);

        if resolved_compat.is_none() {
            resolved_compat = compat_mode_from_workspace(&params);
        }

        let roots = workspace_roots(&params);
        {
            let mut state = self.state.write().await;
            state.workspace_roots = roots;
            if let Some(mode) = resolved_compat {
                state.compat_mode = parser_compat(mode);
            }
            state.project_cache = None;
        }

        let capabilities = ServerCapabilities {
            text_document_sync: Some(TextDocumentSyncCapability::Kind(
                TextDocumentSyncKind::INCREMENTAL,
            )),
            hover_provider: Some(HoverProviderCapability::Simple(true)),
            definition_provider: Some(OneOf::Left(true)),
            references_provider: Some(OneOf::Left(true)),
            rename_provider: Some(OneOf::Right(tower_lsp::lsp_types::RenameOptions {
                prepare_provider: Some(true),
                work_done_progress_options: Default::default(),
            })),
            signature_help_provider: Some(SignatureHelpOptions::default()),
            semantic_tokens_provider: Some(
                SemanticTokensServerCapabilities::SemanticTokensOptions(SemanticTokensOptions {
                    legend: semantic_tokens_legend(),
                    range: None,
                    full: Some(tower_lsp::lsp_types::SemanticTokensFullOptions::Bool(true)),
                    work_done_progress_options: Default::default(),
                }),
            ),
            document_formatting_provider: Some(OneOf::Left(true)),
            code_action_provider: Some(tower_lsp::lsp_types::CodeActionProviderCapability::Simple(
                true,
            )),
            completion_provider: Some(CompletionOptions {
                resolve_provider: Some(false),
                trigger_characters: Some(vec![".".to_string()]),
                all_commit_characters: None,
                completion_item: None,
                work_done_progress_options: Default::default(),
            }),
            document_symbol_provider: Some(OneOf::Left(true)),
            workspace_symbol_provider: Some(OneOf::Left(true)),
            position_encoding: Some(PositionEncodingKind::UTF8),
            workspace: Some(WorkspaceServerCapabilities {
                workspace_folders: Some(WorkspaceFoldersServerCapabilities {
                    supported: Some(true),
                    change_notifications: Some(OneOf::Left(true)),
                }),
                file_operations: None,
            }),
            ..Default::default()
        };

        Ok(InitializeResult {
            capabilities,
            server_info,
        })
    }

    async fn initialized(&self, _: InitializedParams) {
        self.client
            .log_message(MessageType::INFO, "RunMat language server ready")
            .await;
    }

    async fn shutdown(&self) -> RpcResult<()> {
        info!("RunMat language server shutting down");
        Ok(())
    }

    async fn did_open(&self, params: DidOpenTextDocumentParams) {
        let uri = params.text_document.uri;
        let version = Some(params.text_document.version);
        self.update_document(uri, params.text_document.text, version)
            .await;
    }

    async fn did_change(&self, params: DidChangeTextDocumentParams) {
        let uri = params.text_document.uri.clone();
        let mut document = {
            let state = self.state.read().await;
            state.documents.get(&uri).cloned().unwrap_or_default()
        };

        for change in params.content_changes {
            Self::apply_change(&mut document.text, change);
        }

        document.version = Some(params.text_document.version);

        {
            let mut state = self.state.write().await;
            state.documents.insert(uri.clone(), document);
        }

        self.reanalyze(&uri).await;
    }

    async fn did_close(&self, params: DidCloseTextDocumentParams) {
        self.remove_document(&params.text_document.uri).await;
    }

    async fn did_save(&self, params: DidSaveTextDocumentParams) {
        self.reanalyze(&params.text_document.uri).await;
    }

    async fn hover(&self, params: HoverParams) -> RpcResult<Option<Hover>> {
        let uri = params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(design.hover(&position));
        }

        let (text, analysis, last_good, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.last_good.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(analysis.hover(&text, &position));
        }

        if let Some(hover) = self.m_import_hover(&uri, &text, &position).await {
            return Ok(Some(hover));
        }

        Ok(hover_with_last_good(
            &text,
            analysis.as_ref(),
            last_good.as_deref(),
            &position,
        ))
    }

    async fn completion(&self, params: CompletionParams) -> RpcResult<Option<CompletionResponse>> {
        let uri = params.text_document_position.text_document.uri;
        let position = params.text_document_position.position;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(Some(CompletionResponse::Array(
                design.completion_items(&position),
            )));
        }

        let (text, analysis, last_good, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.last_good.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(Some(CompletionResponse::Array(analysis.completion_items())));
        }

        let imported = self.m_import_completion(&uri, &text, &position).await;
        if !imported.is_empty() {
            return Ok(Some(CompletionResponse::Array(imported)));
        }

        Ok(Some(CompletionResponse::Array(completion_with_last_good(
            &text,
            analysis.as_ref(),
            last_good.as_deref(),
            &position,
        ))))
    }

    async fn goto_definition(
        &self,
        params: GotoDefinitionParams,
    ) -> RpcResult<Option<GotoDefinitionResponse>> {
        let uri = params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(design
                .definition(&position)
                .map(|location| GotoDefinitionResponse::Array(vec![location])));
        }

        let (text, analysis, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(analysis
                .definition(&text, &position)
                .map(|location| GotoDefinitionResponse::Array(vec![location])));
        }

        if let Some(location) = self.m_import_definition(&uri, &text, &position).await {
            return Ok(Some(GotoDefinitionResponse::Array(vec![location])));
        }

        let Some(analysis) = analysis else {
            return Ok(None);
        };

        let mut locations = definition_locations_at(&text, &analysis, &position, &uri);
        if let Some(symbol) = symbol_name_under_cursor(&text, &analysis, &position) {
            if let Some(cache) = self.ensure_project_cache(Some(&uri)).await {
                for doc in cache.files.values() {
                    for range in function_definitions_in_document(&doc.text, &doc.analysis, &symbol)
                    {
                        locations.push(Location {
                            uri: doc.uri.clone(),
                            range,
                        });
                    }
                }
                dedupe_location_vec(&mut locations);
            }
        }
        if locations.is_empty() {
            Ok(None)
        } else {
            Ok(Some(GotoDefinitionResponse::Array(locations)))
        }
    }

    async fn references(&self, params: ReferenceParams) -> RpcResult<Option<Vec<Location>>> {
        let uri = params.text_document_position.text_document.uri;
        let position = params.text_document_position.position;
        if let Some(design) = self.design_of(&uri).await {
            let locations = design.references(&position, params.context.include_declaration);
            return Ok((!locations.is_empty()).then_some(locations));
        }

        let (text, analysis, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };
        if let Some(analysis) = fea_analysis {
            let locations = analysis.references(&text, &position);
            return Ok((!locations.is_empty()).then_some(locations));
        }
        let Some(analysis) = analysis else {
            return Ok(None);
        };
        let mut locations = references_locations_at(&text, &analysis, &position, &uri);
        if let Some(symbol) = symbol_name_under_cursor(&text, &analysis, &position) {
            if let Some(cache) = self.ensure_project_cache(Some(&uri)).await {
                for doc in cache.files.values() {
                    for range in function_references_in_document(&doc.text, &doc.analysis, &symbol)
                    {
                        locations.push(Location {
                            uri: doc.uri.clone(),
                            range,
                        });
                    }
                }
                dedupe_location_vec(&mut locations);
            }
        }
        if locations.is_empty() {
            Ok(None)
        } else {
            Ok(Some(locations))
        }
    }

    async fn prepare_rename(
        &self,
        params: TextDocumentPositionParams,
    ) -> RpcResult<Option<tower_lsp::lsp_types::PrepareRenameResponse>> {
        rename::prepare(self, params).await
    }

    async fn rename(
        &self,
        params: tower_lsp::lsp_types::RenameParams,
    ) -> RpcResult<Option<tower_lsp::lsp_types::WorkspaceEdit>> {
        rename::rename(self, params).await
    }

    async fn signature_help(
        &self,
        params: SignatureHelpParams,
    ) -> RpcResult<Option<SignatureHelp>> {
        let uri = params.text_document_position_params.text_document.uri;
        let position = params.text_document_position_params.position;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(design.signature_help(&position));
        }

        let (text, analysis, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(analysis.signature_help(&text, &position));
        }

        let Some(analysis) = analysis else {
            return Ok(None);
        };

        Ok(signature_help_at(&text, &analysis, &position))
    }

    async fn semantic_tokens_full(
        &self,
        params: SemanticTokensParams,
    ) -> RpcResult<Option<SemanticTokensResult>> {
        let uri = params.text_document.uri;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(Some(SemanticTokensResult::Tokens(design.semantic_tokens())));
        }

        let (analysis, fea_analysis, text) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(document) => (
                    document.analysis.clone(),
                    document.fea_analysis.clone(),
                    document.text.clone(),
                ),
                None => return Ok(None),
            }
        };
        if let Some(analysis) = fea_analysis {
            return Ok(analysis
                .semantic_tokens(&text)
                .map(SemanticTokensResult::Tokens));
        }
        let Some(analysis) = analysis else {
            return Ok(None);
        };

        let tokens = semantic_tokens_full(&text, &analysis);
        Ok(tokens.map(SemanticTokensResult::Tokens))
    }

    /// Quick fixes: units of the expected kind for a wrong-unit value, in every language.
    async fn code_action(
        &self,
        params: tower_lsp::lsp_types::CodeActionParams,
    ) -> RpcResult<Option<tower_lsp::lsp_types::CodeActionResponse>> {
        let uri = params.text_document.uri;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(Some(design.code_actions(params.range)));
        }
        let (text, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (doc.text.clone(), doc.fea_analysis.clone()),
                None => return Ok(None),
            }
        };
        Ok(fea_analysis.map(|analysis| analysis.code_actions(&uri, &text, params.range)))
    }

    async fn formatting(
        &self,
        params: DocumentFormattingParams,
    ) -> RpcResult<Option<Vec<TextEdit>>> {
        let uri = params.text_document.uri;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(Some(design.formatting_edits()));
        }
        let (text, analysis, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(Some(analysis.formatting_edits(&text)));
        }

        let Some(analysis) = analysis else {
            return Ok(None);
        };

        let edits = formatting_edits(&text, &analysis);
        Ok(Some(edits))
    }

    async fn document_symbol(
        &self,
        params: DocumentSymbolParams,
    ) -> RpcResult<Option<DocumentSymbolResponse>> {
        let uri = params.text_document.uri;
        if let Some(design) = self.design_of(&uri).await {
            return Ok(Some(DocumentSymbolResponse::Nested(
                design.document_symbols(),
            )));
        }

        let (text, analysis, fea_analysis) = {
            let state = self.state.read().await;
            match state.documents.get(&uri) {
                Some(doc) => (
                    doc.text.clone(),
                    doc.analysis.clone(),
                    doc.fea_analysis.clone(),
                ),
                None => return Ok(None),
            }
        };

        if let Some(analysis) = fea_analysis {
            return Ok(Some(DocumentSymbolResponse::Nested(
                analysis.document_symbols(&text),
            )));
        }

        let Some(analysis) = analysis else {
            return Ok(None);
        };

        Ok(Some(DocumentSymbolResponse::Nested(document_symbols(
            &text, &analysis,
        ))))
    }

    async fn symbol(
        &self,
        _params: WorkspaceSymbolParams,
    ) -> RpcResult<Option<Vec<lsp_types::SymbolInformation>>> {
        let (docs, fea_symbols, compat_mode) = {
            let state = self.state.read().await;
            (
                state
                    .documents
                    .iter()
                    .filter_map(|(uri, doc)| {
                        doc.analysis
                            .as_ref()
                            .map(|analysis| (uri.clone(), doc.text.clone(), analysis.clone()))
                    })
                    .collect::<Vec<_>>(),
                state
                    .documents
                    .values()
                    .filter_map(|document| document.fea_analysis.as_ref())
                    .flat_map(|analysis| analysis.workspace_symbols(Some(_params.query.as_str())))
                    .chain(
                        state
                            .documents
                            .values()
                            .filter_map(|document| document.design_analysis.as_ref())
                            .flat_map(|analysis| {
                                analysis.workspace_symbols(Some(_params.query.as_str()))
                            }),
                    )
                    .collect::<Vec<_>>(),
                state.compat_mode,
            )
        };
        if let Some(cache) = self.ensure_project_cache(None).await {
            let project_docs = cache
                .files
                .values()
                .map(|doc| (doc.uri.clone(), doc.text.clone(), doc.analysis.clone()))
                .collect::<Vec<_>>();
            return Ok(Some(merge_workspace_symbols(
                workspace_symbols_from_documents(&project_docs, Some(_params.query.as_str())),
                fea_symbols,
                Some(_params.query.as_str()),
            )));
        }
        Ok(Some(merge_workspace_symbols(
            workspace_symbols_with_project(&docs, compat_mode, Some(_params.query.as_str())),
            fea_symbols,
            Some(_params.query.as_str()),
        )))
    }

    /// The client added or removed workspace folders: `.fea` studies resolve their relative
    /// paths within the new roots, so every open study is checked again.
    async fn did_change_workspace_folders(&self, params: DidChangeWorkspaceFoldersParams) {
        {
            let mut state = self.state.write().await;
            apply_workspace_folder_change(&mut state.workspace_roots, &params);
            state.project_cache = None;
        }
        fea::reanalyze_open_documents(self).await;
    }

    async fn did_change_configuration(&self, params: DidChangeConfigurationParams) {
        let Some(mode) = parse_compat_mode(&params.settings) else {
            debug!("Ignoring configuration update without a valid language.compat value");
            return;
        };
        let uris = {
            let mut state = self.state.write().await;
            state.compat_mode = parser_compat(mode);
            state.project_cache = None;
            state.documents.keys().cloned().collect::<Vec<_>>()
        };
        for uri in uris {
            self.reanalyze(&uri).await;
        }
        debug!("Configuration updated: {:?}", params.settings);
        self.client
            .log_message(MessageType::INFO, "RunMat configuration updated")
            .await;
    }
}

fn parse_compat_mode(opts: &serde_json::Value) -> Option<LanguageCompatMode> {
    let lang = opts.get("language")?;
    let compat = lang.get("compat")?.as_str()?;
    match compat.trim().to_ascii_lowercase().as_str() {
        "runmat" => Some(LanguageCompatMode::RunMat),
        "matlab" => Some(LanguageCompatMode::Matlab),
        "strict" => Some(LanguageCompatMode::Strict),
        _ => None,
    }
}

fn compat_mode_from_workspace(params: &InitializeParams) -> Option<LanguageCompatMode> {
    for root in workspace_roots(params) {
        if let Some(path) = ConfigLoader::discover_config_path_from(&root) {
            if let Ok(cfg) = ConfigLoader::load_from_file(&path) {
                let compat = cfg.language.compat;
                info!(
                    "Language compatibility set to '{}' via {}",
                    compat_label(parser_compat(compat)),
                    path.display()
                );
                return Some(compat);
            }
        }
    }
    None
}

fn workspace_roots(params: &InitializeParams) -> Vec<PathBuf> {
    let mut roots = Vec::new();
    if let Some(root_uri) = &params.root_uri {
        if let Some(path) = uri_to_path(root_uri) {
            roots.push(path);
        }
    }
    if let Some(folders) = &params.workspace_folders {
        for folder in folders {
            if let Some(path) = uri_to_path(&folder.uri) {
                if !roots.contains(&path) {
                    roots.push(path);
                }
            }
        }
    }
    roots
}

fn apply_workspace_folder_change(
    roots: &mut Vec<PathBuf>,
    params: &DidChangeWorkspaceFoldersParams,
) {
    for folder in &params.event.removed {
        if let Some(path) = uri_to_path(&folder.uri) {
            roots.retain(|root| root != &path);
        }
    }
    for folder in &params.event.added {
        if let Some(path) = uri_to_path(&folder.uri) {
            if !roots.contains(&path) {
                roots.push(path);
            }
        }
    }
}

fn compat_label(mode: CompatMode) -> &'static str {
    match mode {
        CompatMode::RunMat => "runmat",
        CompatMode::Matlab => "matlab",
        CompatMode::Strict => "strict",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn default_and_configured_compat_modes_preserve_runmat() {
        assert_eq!(LanguageCompatMode::default(), LanguageCompatMode::RunMat);
        assert_eq!(
            parse_compat_mode(&serde_json::json!({
                "language": { "compat": "runmat" }
            })),
            Some(LanguageCompatMode::RunMat)
        );
    }

    #[test]
    fn dependent_selection_targets_only_docs_referencing_changed_symbols() {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let root = std::env::temp_dir().join(format!("runmat_lsp_invalidation_{suffix}"));
        fs::create_dir_all(root.join("src/+stats")).expect("create package dir");
        fs::write(
            root.join("runmat.toml"),
            r#"
[package]
name = "demo"

[sources]
roots = ["src"]
"#,
        )
        .expect("write manifest");
        fs::write(
            root.join("src/+stats/summarize.m"),
            "function y = summarize(x); y = x + 1; end",
        )
        .expect("write summarize");
        fs::write(root.join("src/main.m"), "x = summarize(41);").expect("write main");
        fs::write(root.join("src/other.m"), "x = 1 + 2;").expect("write other");

        let summarize_uri =
            Url::from_file_path(root.join("src/+stats/summarize.m")).expect("summarize uri");
        let main_uri = Url::from_file_path(root.join("src/main.m")).expect("main uri");
        let other_uri = Url::from_file_path(root.join("src/other.m")).expect("other uri");

        let summarize_text =
            fs::read_to_string(root.join("src/+stats/summarize.m")).expect("read summarize");
        let main_text = fs::read_to_string(root.join("src/main.m")).expect("read main");
        let other_text = fs::read_to_string(root.join("src/other.m")).expect("read other");

        let summarize_analysis = analyze_document_with_compat_and_source(
            &summarize_text,
            CompatMode::RunMat,
            root.join("src/+stats/summarize.m").to_str(),
        );
        let main_analysis = analyze_document_with_compat_and_source(
            &main_text,
            CompatMode::RunMat,
            root.join("src/main.m").to_str(),
        );
        let other_analysis = analyze_document_with_compat_and_source(
            &other_text,
            CompatMode::RunMat,
            root.join("src/other.m").to_str(),
        );

        let mut docs = HashMap::new();
        docs.insert(
            summarize_uri.clone(),
            DocumentState {
                text: summarize_text,
                version: Some(1),
                analysis: Some(summarize_analysis),
                ..DocumentState::default()
            },
        );
        docs.insert(
            main_uri.clone(),
            DocumentState {
                text: main_text,
                version: Some(1),
                analysis: Some(main_analysis),
                ..DocumentState::default()
            },
        );
        docs.insert(
            other_uri.clone(),
            DocumentState {
                text: other_text,
                version: Some(1),
                analysis: Some(other_analysis),
                ..DocumentState::default()
            },
        );

        let changed_symbols = HashSet::from_iter([String::from("summarize")]);
        let dependents = dependent_documents_for_symbols(&docs, &summarize_uri, &changed_symbols);
        assert!(
            dependents.contains(&main_uri),
            "main.m should be invalidated by summarize change"
        );
        assert!(
            !dependents.contains(&other_uri),
            "other.m should not be invalidated"
        );

        let _ = fs::remove_dir_all(&root);
    }
}
