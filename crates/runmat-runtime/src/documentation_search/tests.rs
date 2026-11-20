use super::*;
use std::{fs, rc::Rc};

#[test]
fn local_documentation_index_searches_html_and_keeps_the_previous_complete_index() {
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
        fs::write(root.join("untitled.html"), "<p>bracket</p>").unwrap();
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
        for private_term in [
            "reference",
            "scriptbullet",
            "secret",
            "template",
            "comment",
            "css",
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
