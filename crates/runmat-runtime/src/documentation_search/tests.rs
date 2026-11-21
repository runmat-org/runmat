use super::*;
use std::{fs, rc::Rc};

#[test]
fn local_documentation_index_searches_html_and_keeps_the_previous_complete_index() {
    let _provider = runmat_filesystem::provider_override_lock();
    futures::executor::block_on(async {
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()));
        let directory = tempfile::tempdir().unwrap();
        let root = directory.path();
        fs::create_dir(root.join("examples")).unwrap();
        fs::create_dir(root.join("helpsearch-v4")).unwrap();
        fs::write(
            root.join("guide.html"),
            "<!doctype html><title>Force &amp; moment</title><style>css-token</style>\
             <p>Calibrate a bracket</p><script>scriptBullet = '<p>secret</p>';</script>\
             <template><p>template-token</p></template><!-- comment-token -->",
        )
        .unwrap();
        fs::write(
            root.join("examples").join("case.HTM"),
            "<html><head><title>Fixture</title></head><body>Calibrate an &#x03b1; model</body>",
        )
        .unwrap();
        fs::write(
            root.join("implicit-body.html"),
            "<!doctype html><html><head><title>Retained</title>\
             <main>implicitbodymarker <svg><title>graphiclabelmarker</title></svg></main></html>",
        )
        .unwrap();
        fs::write(root.join("untitled.html"), "<p>bracket</p>").unwrap();
        fs::write(
            root.join("graphic-without-document-title.html"),
            "<svg><title>Graphic label</title></svg><p>orphangraphicmarker</p>",
        )
        .unwrap();
        fs::write(
            root.join("form.html"),
            "<title>Text Control</title>\n\
             <textarea><style>visibleliteralmarker</style> &beta;</textarea>\n\
             <template><textarea></template></textarea><p>inerttemplatemarker</p></template>",
        )
        .unwrap();
        fs::write(
            root.join("title-only.html"),
            "<title>Reference</title><body> Reference </body>",
        )
        .unwrap();
        fs::write(
            root.join("helpsearch-v4").join("private.html"),
            "<title>Foreign index</title><p>bracket</p>",
        )
        .unwrap();
        #[cfg(unix)]
        {
            let target = root.join("examples");
            std::os::unix::fs::symlink(target, root.join("aliased-examples")).unwrap();
        }

        runtime.build_local_documentation_index(root).await.unwrap();
        let search = |query| runtime.search_local_documentation_index(root, query);
        assert_eq!(
            search("BRACKET calibrate").await.unwrap(),
            [LocalDocumentationHit {
                path: "guide.html".to_owned(),
                title: "Force & moment".to_owned(),
            }]
        );
        assert_eq!(
            search("calibrate")
                .await
                .unwrap()
                .iter()
                .map(|page| page.path.as_str())
                .collect::<Vec<_>>(),
            ["examples/case.HTM", "guide.html"]
        );
        assert_eq!(search("α").await.unwrap()[0].title, "Fixture");
        assert_eq!(
            search("implicitbodymarker").await.unwrap(),
            [LocalDocumentationHit {
                path: "implicit-body.html".to_owned(),
                title: "Retained".to_owned(),
            }]
        );
        assert_eq!(
            search("visibleliteralmarker β").await.unwrap(),
            [LocalDocumentationHit {
                path: "form.html".to_owned(),
                title: "Text Control".to_owned(),
            }]
        );
        for private_term in [
            "reference",
            "scriptbullet",
            "secret",
            "template",
            "comment",
            "css",
            "orphangraphicmarker",
            "graphiclabelmarker",
            "inerttemplatemarker",
        ] {
            assert!(search(private_term).await.unwrap().is_empty());
        }

        let index = root.join(INDEX_FILE_NAME);
        let previous = fs::read(&index).unwrap();
        runtime.build_local_documentation_index(root).await.unwrap();
        assert_eq!(fs::read(&index).unwrap(), previous);
        fs::write(root.join("guide.html"), [0xff, 0xfe]).unwrap();
        assert!(runtime.build_local_documentation_index(root).await.is_err());
        assert_eq!(fs::read(&index).unwrap(), previous);
        assert!(root.join("helpsearch-v4").join("private.html").is_file());

        let mut index_data: serde_json::Value = serde_json::from_slice(&previous).unwrap();
        index_data["pages"][0]["path"] = "../unselected.html".into();
        fs::write(&index, serde_json::to_vec(&index_data).unwrap()).unwrap();
        assert!(search("calibrate").await.is_err());
    });
}

#[test]
fn selected_toolbox_result_opens_only_the_exact_current_page() {
    use crate::{
        builtins::common::path_state::{SearchPath, PATH_LIST_SEPARATOR},
        context::{
            PreparedWebViewerPresentation, RuntimePreparedWebViewer, RuntimeServiceFuture,
            RuntimeServicePorts, RuntimeWebViewerService, RuntimeWebViewerTab,
            WebViewerCommitOutcome, WebViewerContent, WebViewerRequest, WebViewerTab,
        },
    };
    use runmat_execution::CancellationToken;
    use std::{cell::RefCell, path::Path, sync::Arc};

    struct Tab;
    impl RuntimeWebViewerTab for Tab {
        fn close(&self, _: CancellationToken) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            Box::pin(async { WebViewerCommitOutcome::Committed })
        }
    }

    #[derive(Default)]
    struct ViewerState {
        reports: Vec<(String, String)>,
        revoke_on_prepare: bool,
    }
    struct Viewer {
        path: Arc<SearchPath>,
        state: Rc<RefCell<ViewerState>>,
    }
    struct Publication(Rc<RefCell<ViewerState>>, (String, String));
    impl RuntimePreparedWebViewer for Publication {
        fn commit(
            self: Box<Self>,
            cancellation: CancellationToken,
        ) -> RuntimeServiceFuture<WebViewerCommitOutcome> {
            Box::pin(async move {
                assert!(!cancellation.is_cancelled());
                self.0.borrow_mut().reports.push(self.1);
                WebViewerCommitOutcome::Committed
            })
        }
    }
    impl RuntimeWebViewerService for Viewer {
        fn prepare_web_viewer(
            &self,
            request: WebViewerRequest,
        ) -> RuntimeServiceFuture<BuiltinResult<PreparedWebViewerPresentation>> {
            let WebViewerContent::GeneratedReport(report) = request.content else {
                panic!("toolbox documentation must not submit arbitrary HTML or files");
            };
            assert!(request.options.new_tab && request.options.hide_address_box);
            let report = (report.title().to_owned(), report.into_html());
            if self.state.borrow().revoke_on_prepare {
                self.path.mark_user_authority_stale();
            }
            let state = self.state.clone();
            Box::pin(async move {
                Ok(PreparedWebViewerPresentation {
                    tab: WebViewerTab::new(Rc::new(Tab)),
                    current_address: "about:srcdoc".to_owned(),
                    publication: Box::new(Publication(state, report)),
                })
            })
        }
    }

    let _provider = runmat_filesystem::provider_override_lock();
    futures::executor::block_on(async {
        // Use the actual provider selected by Desktop for a local project.
        // Only fixture setup uses physical paths; index and viewer use the
        // same virtual paths that the app passes to the selected Runtime.
        let project = tempfile::tempdir().unwrap();
        let root = project.path().join("docs");
        let other = project.path().join("other");
        let folder = "/docs";
        let other_folder = "/other";
        let _sandbox = runmat_filesystem::replace_provider(Arc::new(
            runmat_filesystem::SandboxFsProvider::new(project.path().to_owned()).unwrap(),
        ));
        let paths = Arc::new(SearchPath::new(format!(
            "{folder}{PATH_LIST_SEPARATOR}{other_folder}"
        )));
        let state = Rc::new(RefCell::new(ViewerState::default()));
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_search_path(paths.clone())
                .with_service_ports(RuntimeServicePorts::default().with_web_viewer(Rc::new(
                    Viewer {
                        path: paths,
                        state: state.clone(),
                    },
                )));
        fs::create_dir_all(root.join("examples")).unwrap();
        let path = "examples/lift & turn#1.HTM";
        let file = root.join(path);
        let title = "<img src=no> Fixture";
        let text = "<title>&lt;img src=no&gt; Fixture</title>\
                    <p>Calibrate &amp; turn.</p><script>privateRunner()</script>";
        fs::write(&file, text).unwrap();
        fs::create_dir_all(other.join("examples")).unwrap();
        fs::write(other.join(path), text).unwrap();
        runtime
            .build_local_documentation_index(Path::new(folder))
            .await
            .unwrap();
        runtime
            .build_local_documentation_index(Path::new(other_folder))
            .await
            .unwrap();
        let results = runtime
            .search_toolbox_documentation_index(folder, "calibrate")
            .await
            .unwrap();
        assert_eq!(
            results.hits(),
            [LocalDocumentationHit {
                path: path.to_owned(),
                title: title.to_owned()
            }]
        );
        runtime
            .present_toolbox_documentation_result(folder, &results, 0)
            .await
            .unwrap();
        {
            let viewer = state.borrow();
            let [(display_title, html)] = viewer.reports.as_slice() else {
                panic!("expected one acknowledged documentation report");
            };
            assert_eq!(display_title, title);
            assert!(html.contains("&lt;img src=no&gt; Fixture"));
            assert!(html.contains("examples/lift &amp; turn#1.HTM"));
            assert!(html.contains("Calibrate &amp; turn."));
            assert!(!html.contains("<img") && !html.contains("privateRunner"));
        }

        assert!(runtime
            .present_toolbox_documentation_result(folder, &results, 1)
            .await
            .is_err());
        assert!(runtime
            .present_toolbox_documentation_result(other_folder, &results, 0)
            .await
            .is_err());

        let second_file = root.join("reference.html");
        fs::write(
            &second_file,
            format!(
                "<title>Reference</title><p>{} CALIBRATE {} <a href='https://elsewhere.invalid'>links</a></p>",
                "début ".repeat(90),
                "fin ".repeat(100)
            ),
        )
        .unwrap();
        runtime
            .build_local_documentation_index(Path::new(folder))
            .await
            .unwrap();
        let query = "<calibrate>";
        runtime
            .present_toolbox_documentation_search(folder, query)
            .await
            .unwrap();
        {
            let viewer = state.borrow();
            let (report_title, html) = &viewer.reports[1];
            assert_eq!(report_title, "Toolbox Documentation Search");
            assert!(html.contains("Query: <code>&lt;calibrate&gt;</code>"));
            assert_eq!(html.matches("<details><summary>").count(), 2);
            let first = html.find("examples/lift &amp; turn#1.HTM").unwrap();
            let second = html.find("reference.html").unwrap();
            assert!(first < second);
            assert!(html[first..second].contains("Calibrate &amp; turn."));
            assert!(html[second..].contains("CALIBRATE"));
            assert!(html[second..].contains("<p>…") && html[second..].contains("…</p>"));
            assert!(!html.contains("<img") && !html.contains("privateRunner"));
            assert!(!html.contains("href=") && !html.contains("elsewhere.invalid"));
        }
        runtime
            .present_toolbox_documentation_search(folder, "idonotoccur")
            .await
            .unwrap();
        assert!(state.borrow().reports[2].1.contains("No matching pages."));
        fs::write(
            &file,
            "<title>&lt;img src=no&gt; Fixture</title><p>Removed the matching text.</p>",
        )
        .unwrap();
        assert!(runtime
            .present_toolbox_documentation_result(folder, &results, 0)
            .await
            .is_err());
        assert!(runtime
            .present_toolbox_documentation_search(folder, query)
            .await
            .is_err());
        fs::write(file, text).unwrap();
        state.borrow_mut().revoke_on_prepare = true;
        assert!(runtime
            .present_toolbox_documentation_result(folder, &results, 0)
            .await
            .is_err());
        assert_eq!(state.borrow().reports.len(), 3);
    });
}

#[test]
fn selected_toolbox_folder_forms_require_authored_location_and_original_scope() {
    use crate::{
        builtins::common::path_state::{PathEntry, PathOrigin, ResolvedUserPath, SearchPath},
        context::RuntimeServicePorts,
    };
    use runmat_value::{CharArray, Value};
    use std::sync::Arc;

    fn info(name: &str, location: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
            <productinfo xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
                         xsi:noNamespaceSchemaLocation="http://example.invalid/productinfo.xsd">
            <matlabrelease>R2026a</matlabrelease><name>{name}</name>
            <type>toolbox</type><icon/><help_location>{location}</help_location>
            <help_contents_icon/></productinfo>"#
        )
    }

    async fn build(runtime: &RuntimeContext, folder: Value, outputs: usize) -> BuiltinResult<()> {
        let result = crate::call_builtin_sequence_async_with_outputs_in_context(
            runtime,
            "builddocsearchdb",
            &[folder],
            outputs,
        )
        .await?;
        assert!(result.is_empty());
        Ok(())
    }

    let _provider = runmat_filesystem::provider_override_lock();
    futures::executor::block_on(async {
        // Use a unique relative folder beneath the actual CWD; do not change
        // process CWD or the global filesystem provider for a fixture.
        let cwd = std::env::current_dir().unwrap();
        let fixture = tempfile::Builder::new()
            .prefix(".test-toolbox-")
            .tempdir_in(&cwd)
            .unwrap();
        let toolbox = fixture.path().join("toolbox");
        let docs = toolbox.join("docs");
        let sibling = fixture.path().join("foreign");
        let unregistered = toolbox.join("other");
        for folder in [&docs, &sibling, &unregistered] {
            fs::create_dir_all(folder).unwrap();
            fs::write(
                folder.join("page.html"),
                "<title>Toolbox Example</title><p>Real searchable example.</p>",
            )
            .unwrap();
        }
        let descriptor = toolbox.join("info.xml");
        fs::write(&descriptor, info("Exact &amp; Toolbox", "docs")).unwrap();
        let path = Arc::new(SearchPath::new(toolbox.to_str().unwrap().to_owned()));
        let runtime =
            RuntimeContext::new(Rc::new(crate::execution::RuntimeExecutionService::new()))
                .with_search_path(path.clone());
        let absolute = |folder: &Path| Value::String(folder.to_str().unwrap().to_owned().into());
        let relative = |folder: &Path| {
            Value::CharArray(CharArray::new_row(
                folder.strip_prefix(&cwd).unwrap().to_str().unwrap(),
            ))
        };

        let index_file = docs.join(INDEX_FILE_NAME);
        let denied = runtime
            .clone()
            .with_service_ports(RuntimeServicePorts::default().for_isolated_script_worker());
        assert!(build(&denied, relative(&docs), 0).await.is_err());
        assert!(!index_file.exists());
        assert!(build(&runtime, relative(&docs), 1).await.is_err());
        assert!(!index_file.exists());
        build(&runtime, relative(&docs), 0).await.unwrap();
        let first = fs::read(&index_file).unwrap();
        let index: Index = serde_json::from_slice(&first).unwrap();
        assert_eq!(
            index.toolbox,
            Some(LocalToolboxDocumentation {
                name: "Exact & Toolbox".to_owned(),
                kind: LocalToolboxKind::Package,
                authored_release: "R2026a".to_owned(),
            }),
        );
        build(&runtime, absolute(&docs), 0).await.unwrap();
        assert_eq!(fs::read(&index_file).unwrap(), first);
        // Read RunMat's older descriptor spelling without changing the saved metadata.
        fs::write(
            &descriptor,
            info("Exact &amp; Toolbox", "docs").replacen(
                "<type>toolbox</type>",
                "<type>package</type>",
                1,
            ),
        )
        .unwrap();
        build(&runtime, relative(&docs), 0).await.unwrap();
        assert_eq!(fs::read(&index_file).unwrap(), first);
        assert!(crate::call_builtin_sequence_async_with_outputs(
            "builddocsearchdb",
            &[absolute(&docs)],
            0,
        )
        .await
        .is_err());
        assert!(build(&runtime, Value::Num(12.0), 0).await.is_err());
        assert!(build(&runtime, relative(&unregistered), 0).await.is_err());
        assert!(build(&runtime, absolute(&unregistered), 0).await.is_err());
        assert!(!unregistered.join(INDEX_FILE_NAME).exists());

        // A second selected ancestor cannot silently claim the same folder.
        fs::write(
            fixture.path().join("info.xml"),
            info("Other", "toolbox/docs"),
        )
        .unwrap();
        path.replace_entries(vec![
            PathEntry::new(toolbox.to_str().unwrap().to_owned(), PathOrigin::Manual),
            PathEntry::new(
                fixture.path().to_str().unwrap().to_owned(),
                PathOrigin::Manual,
            ),
        ]);
        assert!(build(&runtime, absolute(&docs), 0).await.is_err());
        assert_eq!(fs::read(&index_file).unwrap(), first);

        // XML metadata cannot grant a folder outside its selected toolbox.
        // A separately selected absolute folder works with no adopted name.
        path.replace_entries(vec![
            PathEntry::new(toolbox.to_str().unwrap().to_owned(), PathOrigin::Manual),
            PathEntry::new(sibling.to_str().unwrap().to_owned(), PathOrigin::Manual),
        ]);
        fs::write(&descriptor, info("Exact Toolbox", "../foreign")).unwrap();
        assert!(build(&runtime, relative(&sibling), 0).await.is_err());
        assert!(!sibling.join(INDEX_FILE_NAME).exists());
        build(&runtime, absolute(&sibling), 0).await.unwrap();
        let index: Index =
            serde_json::from_slice(&fs::read(sibling.join(INDEX_FILE_NAME)).unwrap()).unwrap();
        assert!(index.toolbox.is_none());

        // Protect the factory root even if manually removed from the live list.
        assert!(path.install_captured_factory(
            ResolvedUserPath {
                presentation: String::new(),
                search_segment: None,
            },
            1,
            "",
            Some(toolbox.to_str().unwrap().to_owned()),
        ));
        path.replace_entries(vec![PathEntry::new(
            docs.to_str().unwrap().to_owned(),
            PathOrigin::Manual,
        )]);
        assert!(build(&runtime, absolute(&docs), 0).await.is_err());
        path.mark_user_authority_stale();
        assert!(build(&runtime, absolute(&sibling), 0).await.is_err());
        assert_eq!(fs::read(index_file).unwrap(), first);
    });
}
