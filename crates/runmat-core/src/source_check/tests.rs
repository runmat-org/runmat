use super::*;
use runmat_filesystem::{FsProvider, MemoryFsProvider};
use std::sync::Arc;

#[test]
fn checkcode_language_forms_use_selected_files_and_emit_statement_output() {
    crate::source_check::admit_test_run_memory();
    use runmat_runtime::builtins::common::path_state::PATH_LIST_SEPARATOR;

    let text = "header\r\n  αβ\r\n\r\nxé\r\nafter";
    let start = text.find('α').unwrap();
    let end = text.find("after").unwrap();
    let (line, column) =
        runmat_static_analysis::project::check_report::source_position(text, start);
    let extents = host::multiline_extents(text, start..end, line, column).unwrap();
    assert_eq!(
        extents
            .iter()
            .map(|e| (e.line, e.first_column, e.last_column))
            .collect::<Vec<_>>(),
        [(2, 3, 4), (3, 1, 1), (4, 1, 2)]
    );
    assert!(host::multiline_extents(text, start + 1..end, line, column).is_none());

    let _serial = runmat_filesystem::provider_override_lock();
    let files = Arc::new(MemoryFsProvider::with_current_dir("/analyzer"));
    files
        .write_project_path(
            "/analyzer/reviewed.m",
            b"value = missing_analyzer_fixture_function(3); %#ok<RM-RES0001>\nselected = selected_fixture_helper(value);\n",
        )
        .unwrap();
    files
        .write_project_path("/analyzer/broken.m", b"x = ;\n")
        .unwrap();
    files
        .write_project_path(
            "/analyzer/support/selected_fixture_helper.m",
            b"function y = selected_fixture_helper(x)\ny = abs(x);\nend\n",
        )
        .unwrap();
    for (path, content) in [
        (
            "/analyzer/resources/codeAnalyzerConfiguration.json",
            r#"{"baseConfiguration":"factory","checks":{"LLMNC":{"enabled":true,"limit":20},"GVMIS":{"severity":"info"}}}"#,
        ),
        (
            "/analyzer/support/resources/codeAnalyzerConfiguration.json",
            r#"{"checks":{"LLMNC":{"severity":"info"},"GVMIS":{"messageText":"Pass an input instead."}}}"#,
        ),
        (
            "/analyzer/legacy.txt",
            "% RunMat legacy Code Analyzer settings\nLLMNC = 20   % line length limit\nNOPTS = off\nUNKNOWNID = on\n",
        ),
        (
            "/analyzer/legacy-bad.txt",
            "LLMNC: twenty\n",
        ),
        (
            "/analyzer/multiline.json",
            r#"{"baseConfiguration":"factory","checks":{"LLMNC":{"enabled":true,"limit":20,"messageText":"Line is too long.\r\nSplit it."}}}"#,
        ),
        (
            "/analyzer/analysis.json",
            r#"{
            // The slash inside the message belongs to the quoted value.
            "baseConfiguration":"factory",
            "checks":{
                "LLMNC":{"enabled":true,"limit":20,"severity":"error","messageText":"Read https://example.invalid/rules"},
                "FCNIL":{"enabled":true,"limit":1},
                "FCNOL":{"enabled":true,"limit":0},
                "FCNLL":{"enabled":true,"limit":4},
                "MNCSN":{"enabled":true,"limit":1},
                "GVMIS":{"severity":"error","messageText":"Use inputs, not global variables."},
                "DAFPV":{"enabled":true},
                "NoNumericCalls":{"enabled":true,"severity":"error","rule":{"template":"functionCall","functionNames":["abs","median"]}},
                "NoSizeVariable":{"enabled":true,"rule":{"template":"variableName","variableNames":"size"}},
                "NoImplicitInputCount":{"enabled":true,"rule":{"template":"variableName","variableNames":"nargin"}}
            }
        }"#,
        ),
        (
            "/analyzer/support/limits.m",
            "limited_width = 1; % noticeable length\nlimited_width = 2; %#ok<LLMNC>\n",
        ),
        (
            "/analyzer/support/arity.m",
            "function output = arity(first, second)\noutput = first + second;\nif first > 0\n    if second > 0\n        output = 1;\n    end\nend\nend\n",
        ),
        (
            "/analyzer/support/policy.m",
            "value = abs(-1);\nvalue = abs(-2); %#ok<NoNumericCalls>\nquoted = \"abs(-3)\";\nsize = value;\nmedian = [1, 2, 3];\nvalue = median(1);\nvalue = selected_fixture_helper(size);\n",
        ),
        (
            "/analyzer/support/declarations.m",
            "function value = declarations()\nglobal sharedValue\npersistent cachedValue\nglobal allowedGlobal %#ok<GVMIS>\npersistent allowedPersistent %#ok<DAFPV>\n% global commentOnly\nvalue = 'persistent textOnly';\nend\n",
        ),
        (
            "/analyzer/support/outputs.m",
            "x = ('é'), y = 2;\nz = 3 %#ok<NOPTS>\nfunction result = local(x)\nresult = x\nend\n",
        ),
        (
            "/analyzer/support/labels.m",
            "plain = string(('café ''quoted'' \"text\"'));\nalready = string(\"already\");\n",
        ),
        (
            "/analyzer/support/grow.m",
            "squares = [];\nfor k = 1:4\n    squares(k) = k^2;\nend\nkept = zeros(1, 4);\nfor k = 1:4\n    kept(k) = k;\n    names{end+1} = 'a'; %#ok<AGROW>\nend\nlabel = string('done');\n",
        ),
        (
            "/analyzer/support/pargrow.m",
            "found = [];\nparfor k = 1:4\n    found = [found k];\n    sliced(k) = k;\nend\n",
        ),
        (
            "/analyzer/support/plain_live.m",
            "%[text] # Saved measurements\n%[text] Ignore this sample: example_only(3).\n%%\nmeasurement = 17\n\n%[appendix]{\"version\":\"1.0\"}\n%---\n",
        ),
    ] {
        files.write_project_path(path, content.as_bytes()).unwrap();
    }
    let _provider = runmat_filesystem::replace_provider(files.clone());
    let mut session = crate::RunMatSession::with_frozen_environment(
        false,
        false,
        vec![(
            "RUNMAT_PATH".into(),
            format!("/analyzer/retired{PATH_LIST_SEPARATOR}/analyzer/support"),
        )],
    )
    .unwrap();
    let result = crate::execute_text_request_for_testing(
        &mut session,
        r#"
        [report, paths] = checkcode({'reviewed.m', 'broken.m'}, '-struct', '-id', '-notok');
        assert(iscell(report) && numel(report) == 2);
        assert(strcmp(paths{1}, '/analyzer/reviewed.m'));
        assert(strcmp(paths{2}, '/analyzer/broken.m'));
        reviewed = report{1};
        unresolvedCount = 0;
        for diagnostic = 1:numel(reviewed)
            if strcmp(reviewed(diagnostic).id, 'RM-RES0001')
                assert(reviewed(diagnostic).line == 1 && numel(reviewed(diagnostic).column) == 2);
                unresolvedCount = unresolvedCount + 1;
            end
        end
        assert(unresolvedCount == 1, 'checkcode -notok must retain the suppressed unresolved call');
        text = checkcode('/analyzer/reviewed.m', '-string', '-fullpath', '-id');
        assert(contains(text, 'LLMNC'), 'checkcode must include findings from the active configuration');
        assert(~contains(text, 'RM-RES0001'));
        checkcode('broken.m', '-id');
        activeText = checkcode('support/limits.m', '-string', '-id');
        assert(contains(activeText, 'LLMNC'));
        factoryText = checkcode('support/limits.m', '-string', '-id', '-config=factory');
        assert(~contains(factoryText, 'LLMNC'));
        chosenText = checkcode('support/limits.m', '-string', '-id', '-config=analysis.json');
        assert(contains(chosenText, 'Read https://example.invalid/rules'));
        fallbackText = checkcode('support/limits.m', '-string', '-id', '-config=missing-settings.json');
        assert(~contains(fallbackText, 'LLMNC'));
        legacyText = checkcode('support/limits.m', '-string', '-id', '-config=legacy.txt');
        assert(contains(legacyText, 'LLMNC'), legacyText);
        badText = checkcode('support/limits.m', '-string', '-id', '-config=legacy-bad.txt');
        assert(~contains(badText, 'LLMNC'), badText);
        multiText = checkcode('support/limits.m', '-string', '-config=multiline.json');
        multiLines = splitlines(string(multiText));
        first = find(endsWith(multiLines, ': Line is too long.'), 1);
        assert(~isempty(first) && startsWith(multiLines(first), 'L '), multiText);
        assert(multiLines(first + 1) == "Split it.", multiText);
        issues = codeIssues('/analyzer', IncludeSubfolders=false, CodeAnalyzerConfiguration='factory');
        assert(isa(issues, 'codeIssues') && isdatetime(issues.Date));
        assert(numel(issues.Files) == 2 && strcmp(issues.CodeAnalyzerConfiguration, 'factory'));
        assert(istable(issues.Issues) && width(issues.Issues) == 10);
        assert(height(issues.SuppressedIssues) == 1 && width(issues.SuppressedIssues) == 11);
        assert(contains(issues.SuppressedIssues.Suppression(1), 'line'));
        active = codeIssues('support/limits.m');
        assert(any((active.Issues.CheckID == 'LLMNC')));
        assert(any((active.Issues.Severity == 'info')));
        assert(any((active.SuppressedIssues.CheckID == 'LLMNC')));
        explicit = codeIssues('support/limits.m', CodeAnalyzerConfiguration='analysis.json');
        assert(strcmp(explicit.CodeAnalyzerConfiguration, 'analysis.json'));
        assert(any((explicit.Issues.Severity == 'error')));
        assert(any(strcmp(explicit.Issues.Description, 'Read https://example.invalid/rules')));
        assert(any((explicit.SuppressedIssues.CheckID == 'LLMNC')));
        arityReport = codeIssues('support/arity.m', CodeAnalyzerConfiguration='analysis.json');
        assert(any((arityReport.Issues.CheckID == 'FCNIL')));
        assert(any((arityReport.Issues.CheckID == 'FCNOL')));
        assert(any((arityReport.Issues.CheckID == 'FCNLL')));
        nested = (arityReport.Issues.CheckID == 'MNCSN');
        assert(sum(nested) == 1 && arityReport.Issues.LineStart(nested) == 4);
        assert(~any((arityReport.Issues.CheckID == 'NoImplicitInputCount')));
        custom = codeIssues('support/policy.m', CodeAnalyzerConfiguration='analysis.json');
        found = (custom.Issues.CheckID == 'NoNumericCalls');
        assert(sum(found) == 1 && custom.Issues.LineStart(found) == 1);
        assert(all(custom.Issues.Severity == 'error' | ~found));
        assert(sum((custom.SuppressedIssues.CheckID == 'NoNumericCalls')) == 1);
        vars = (custom.Issues.CheckID == 'NoSizeVariable');
        assert(sum(vars) == 1 && custom.Issues.LineStart(vars) == 4);
        declarations = codeIssues('support/declarations.m');
        globals = (declarations.Issues.CheckID == 'GVMIS');
        assert(sum(globals) == 1 && declarations.Issues.LineStart(globals) == 2);
        assert(all(declarations.Issues.Severity == 'info' | ~globals));
        assert(strcmp(declarations.Issues.Description(globals), 'Pass an input instead.'));
        assert(sum((declarations.SuppressedIssues.CheckID == 'GVMIS')) == 1);
        assert(~any((declarations.Issues.CheckID == 'DAFPV')));
        factoryDeclarations = codeIssues('support/declarations.m', CodeAnalyzerConfiguration='factory');
        globals = (factoryDeclarations.Issues.CheckID == 'GVMIS');
        assert(sum(globals) == 1 && all(factoryDeclarations.Issues.Severity == 'warning' | ~globals));
        assert(~any((factoryDeclarations.Issues.CheckID == 'DAFPV')));
        declarationText = checkcode('support/declarations.m', '-string', '-id', '-config=analysis.json');
        assert(contains(declarationText, 'Use inputs, not global variables.'));
        assert(contains(declarationText, 'DAFPV'));
        configuredDeclarations = codeIssues('support/declarations.m', CodeAnalyzerConfiguration='analysis.json');
        persistents = (configuredDeclarations.Issues.CheckID == 'DAFPV');
        assert(sum(persistents) == 1 && configuredDeclarations.Issues.LineStart(persistents) == 3);
        assert(sum((configuredDeclarations.SuppressedIssues.CheckID == 'DAFPV')) == 1);
        defaults = codeIssues('support/limits.m', CodeAnalyzerConfiguration='factory');
        assert(~any((defaults.Issues.CheckID == 'LLMNC')));
        outputs = codeIssues('support/outputs.m', CodeAnalyzerConfiguration='factory');
        nopts = (outputs.Issues.CheckID == 'NOPTS');
        noprt = (outputs.Issues.CheckID == 'NOPRT');
        assert(sum(nopts) == 1 && outputs.Issues.LineStart(nopts) == 1);
        assert(all(outputs.Issues.Fixability == 'auto' | ~nopts));
        assert(sum(noprt) == 1 && outputs.Issues.LineStart(noprt) == 4);
        assert(all(outputs.Issues.Fixability == 'auto' | ~noprt));
        assert(sum((outputs.SuppressedIssues.CheckID == 'NOPTS')) == 1);
        [byFile, result] = fix(outputs, 'NOPTS', 'outputs.m');
        assert(isa(byFile, 'codeIssues') && istable(result) && width(result) == 9);
        assert(height(result) == 1 && result.Success(1) && ismissing(result.ErrorID(1)));
        assert(~any((byFile.Issues.CheckID == 'NOPTS')));
        [old, staleResult] = fix(outputs, 'NOPTS');
        assert(height(staleResult) == 1 && ~staleResult.Success(1));
        assert(strcmp(staleResult.ErrorID(1), 'RunMat:CodeAnalyzer:StaleSource'));
        assert(height(byFile.Issues(false, :)) == 0);
        single = byFile.Issues(:, 'CheckID');
        assert(width(single(:, true)) == 1 && width(single(:, false)) == 0);
        pending = byFile.Issues((byFile.Issues.CheckID == 'NOPRT'), :);
        [finalReport, tableResult] = byFile.fix(pending);
        assert(height(tableResult) == 1 && tableResult.Success(1));
        assert(~any((finalReport.Issues.CheckID == 'NOPRT')));
        assert(any((finalReport.SuppressedIssues.CheckID == 'NOPTS')));
        assert(fix(-2.75) == -2);
        labels = codeIssues('support/labels.m', CodeAnalyzerConfiguration='factory');
        assert(sum((labels.Issues.CheckID == 'STRQUOT')) == 1);
        [fixedLabels, labelResult] = fix(labels, 'STRQUOT');
        assert(height(labelResult) == 1 && labelResult.Success(1));
        assert(~any((fixedLabels.Issues.CheckID == 'STRQUOT')));
        grown = codeIssues('support/grow.m', CodeAnalyzerConfiguration='factory');
        agrow = (grown.Issues.CheckID == 'AGROW');
        assert(sum(agrow) == 1 && grown.Issues.LineStart(agrow) == 3 && grown.Issues.ColumnStart(agrow) == 5);
        assert(all(grown.Issues.Fixability == 'manual' | ~agrow) && all(grown.Issues.Severity == 'warning' | ~agrow));
        assert(contains(grown.Issues.Description(agrow), 'squares'));
        assert(sum((grown.SuppressedIssues.CheckID == 'AGROW')) == 1);
        [unchanged, growResult] = fix(grown, 'AGROW');
        assert(height(growResult) == 1 && ~growResult.Success(1));
        assert(strcmp(growResult.ErrorID(1), 'MATLAB:codeanalyzer:CheckIDHasNoFix'));
        assert(sum((unchanged.Issues.CheckID == 'AGROW')) == 1);
        [allFixed, allResults] = fix(grown, grown.Issues);
        assert(height(allResults) == height(grown.Issues));
        assert(sum(allResults.Success) == sum((grown.Issues.Fixability == 'auto')) && sum(allResults.Success) == 1);
        assert(~any((allFixed.Issues.CheckID == 'STRQUOT')) && any((allFixed.Issues.CheckID == 'AGROW')));
        pargrown = codeIssues('support/pargrow.m', CodeAnalyzerConfiguration='factory');
        paragrow = (pargrown.Issues.CheckID == 'AGROW');
        assert(sum(paragrow) == 1 && pargrown.Issues.LineStart(paragrow) == 3 && pargrown.Issues.ColumnStart(paragrow) == 5);
        assert(contains(pargrown.Issues.Description(paragrow), 'found'));
        parText = checkcode('support/pargrow.m', '-string', '-id', '-config=factory');
        assert(contains(parText, 'L 3 (C 5-9): AGROW'));
        growText = checkcode('support/grow.m', '-string', '-id', '-config=factory');
        assert(contains(growText, 'AGROW') && contains(growText, 'squares'));
        liveCheck = checkcode('support/plain_live.m', '-id', '-config=factory');
        assert(numel(liveCheck) == 1 && strcmp(liveCheck.id, 'NOPTS') && liveCheck.line == 4);
        liveReport = codeIssues('support/plain_live.m', CodeAnalyzerConfiguration='factory');
        assert(height(liveReport.Issues) == 1 && liveReport.Issues.LineStart(1) == 4);
        assert(all(liveReport.Issues.CheckID == 'NOPTS'));
        export(issues, 'report.json');
        issues.export('report', SourceRoot='/analyzer');
        cleanSource = codeIssues('support/selected_fixture_helper.m', CodeAnalyzerConfiguration='factory');
        assert(isempty(cleanSource.Issues) && isempty(cleanSource.SuppressedIssues));
        export(cleanSource, 'clean report.sarif', SourceRoot='/analyzer');
        export(issues, 'external', FileFormat='sonarqube');
    "#,
    )
    .unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    assert!(result
        .streams
        .iter()
        .any(|entry| entry.text.as_str().contains("RunMat:ParseError")));
    assert!(result.streams.iter().any(|entry| entry
        .text
        .as_str()
        .contains("Using factory analyzer rules.")));
    let read = |path| {
        let raw = futures::executor::block_on(files.read(std::path::Path::new(path))).unwrap();
        serde_json::from_slice::<serde_json::Value>(&raw).unwrap()
    };
    let report = read("/analyzer/report.json");
    assert_eq!(report["CodeAnalyzerConfiguration"], "factory");
    assert_eq!(report.as_object().unwrap().len(), 6);
    let sarif = read("/analyzer/report.sarif");
    assert_eq!(sarif["version"], "2.1.0");
    let run = &sarif["runs"][0];
    assert_eq!(run["columnKind"], "unicodeCodePoints");
    assert_eq!(
        run["originalUriBaseIds"]["%SRCROOT%"]["uri"],
        "file:///analyzer/"
    );
    let artifacts = run["artifacts"].as_array().unwrap();
    assert_eq!(artifacts.len(), 2);
    assert!(artifacts.iter().any(|entry| {
        entry["location"]["uri"] == "broken.m" && entry["location"]["uriBaseId"] == "%SRCROOT%"
    }));
    let clean = read("/analyzer/clean report.sarif");
    let clean_run = &clean["runs"][0];
    assert!(clean_run["results"].as_array().unwrap().is_empty());
    assert_eq!(
        clean_run["artifacts"],
        serde_json::json!([{"location": {
            "uri": "support/selected_fixture_helper.m", "uriBaseId": "%SRCROOT%"
        }}])
    );
    assert!(run["results"].as_array().unwrap().iter().any(|entry| {
        let location = &entry["locations"][0]["physicalLocation"];
        location["artifactLocation"]["uri"] == "broken.m"
            && location["artifactLocation"]["uriBaseId"] == "%SRCROOT%"
            && location["region"]["startLine"] == 1
    }));
    assert!(run["results"].as_array().unwrap().iter().any(|entry| {
        entry["ruleId"] == "RM-RES0001" && entry["suppressions"][0]["kind"] == "inSource"
    }));
    let external = read("/analyzer/external.json");
    let rules = external["rules"].as_array().unwrap();
    let issues = external["issues"].as_array().unwrap();
    assert!(!issues.is_empty());
    assert!(issues.iter().all(|issue| {
        issue["ruleId"] != "RM-RES0001" && rules.iter().any(|rule| rule["id"] == issue["ruleId"])
    }));
    let path = std::path::Path::new("/analyzer/support/outputs.m");
    let bytes = futures::executor::block_on(files.read(path)).unwrap();
    assert_eq!(
        bytes,
        "x = ('é'); y = 2;\nz = 3 %#ok<NOPTS>\nfunction result = local(x)\nresult = x;\nend\n"
            .as_bytes()
    );
    let labels =
        futures::executor::block_on(files.read(std::path::Path::new("/analyzer/support/labels.m")))
            .unwrap();
    assert_eq!(
        labels,
        "plain = \"café 'quoted' \"\"text\"\"\";\nalready = string(\"already\");\n".as_bytes()
    );
    let original =
        "x = ('é'), y = 2;\nz = 3 %#ok<NOPTS>\nfunction result = local(x)\nresult = x\nend\n";
    files.write_project_path(path, original.as_bytes()).unwrap();
    let bytes = original.as_bytes();
    let policy = policy::AnalyzerPolicy::default();
    let checked = futures::executor::block_on(host::check_source_for_policy(
        SourceCheckRequest {
            target: CheckTarget::Script { path: path.into() },
            user_settings_json: None,
            policy: Default::default(),
            deny_warnings: false,
            search_paths: Vec::new(),
            input_manifest: None,
        },
        |settings| settings.resolve().map_err(|error| error.to_string()),
        &policy,
    ))
    .unwrap();
    let document = &checked.documents[0];
    assert_eq!(
        document.analyzer.as_ref().unwrap().source_revision,
        runmat_execution::Digest::sha256(bytes)
    );
    let candidates = document
        .diagnostics
        .iter()
        .flat_map(|diagnostic| &diagnostic.suggestions)
        .collect::<Vec<_>>();
    assert_eq!(candidates.len(), 3);
    assert!(candidates
        .iter()
        .all(|candidate| candidate.replacement == ";"));
    assert_eq!(
        &bytes[candidates[0].span.start..candidates[0].span.end],
        b","
    );
    for (candidate, following) in candidates[1..].iter().zip([b' ', b'\n']) {
        assert_eq!(candidate.span.start, candidate.span.end);
        assert_eq!(bytes[candidate.span.start], following);
    }

    let selected_path = "/analyzer/support/provider_origin.m";
    let other_report_path = "/analyzer/support/later_edit.m";
    let same_bytes = b"x = 1\n";
    for path in [selected_path, other_report_path] {
        files.write_project_path(path, same_bytes).unwrap();
    }
    let issue = crate::execute_text_request_for_testing(
        &mut session,
        r#"
        originalOwner = codeIssues('support/provider_origin.m', CodeAnalyzerConfiguration='factory');
        stillSelected = codeIssues('support/later_edit.m', CodeAnalyzerConfiguration='factory');
        "#,
    )
    .unwrap();
    assert!(issue.error.is_none(), "{:?}", issue.error);
    let same = crate::execute_text_request_for_testing(
        &mut session,
        "[~, applied] = fix(stillSelected, 'NOPTS'); assert(applied.Success(1));",
    )
    .unwrap();
    assert!(same.error.is_none(), "{:?}", same.error);
    assert_eq!(
        files.read_project_path(other_report_path).unwrap(),
        b"x = 1;\n"
    );

    let other = Arc::new(MemoryFsProvider::with_current_dir("/analyzer"));
    let protected = std::path::Path::new("/analyzer/support/untouched.m");
    other.write_project_path(selected_path, same_bytes).unwrap();
    other
        .write_project_path(protected, b"protected = 42;\n")
        .unwrap();
    other.set_readonly_project_path(protected, true).unwrap();
    let _other_provider = runmat_filesystem::replace_provider(other.clone());
    let stale = crate::execute_text_request_for_testing(
        &mut session,
        "assert(istable(originalOwner.Issues)); rejected = fix(originalOwner, 'NOPTS');",
    )
    .unwrap();
    let error = stale
        .error
        .as_ref()
        .expect("old report must not edit another provider");
    assert_eq!(
        error.identifier.as_deref(),
        Some("RunMat:CodeAnalyzer:SelectedProviderMismatch")
    );
    assert_eq!(files.read_project_path(selected_path).unwrap(), same_bytes);
    assert_eq!(other.read_project_path(selected_path).unwrap(), same_bytes);
    assert_eq!(
        other.read_project_path(protected).unwrap(),
        b"protected = 42;\n"
    );
    assert!(other
        .metadata_project_path(protected)
        .unwrap()
        .is_readonly());
}

fn packaged_document(paragraphs: &[(&str, &str)]) -> Vec<u8> {
    use std::io::Write;
    let mut body = String::new();
    for (style, text) in paragraphs {
        body.push_str(&format!(
            "<w:p><w:pPr><w:pStyle w:val=\"{style}\"/></w:pPr><w:r><w:t><![CDATA[{text}]]></w:t></w:r></w:p>"
        ));
    }
    let xml = format!(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?><w:document xmlns:w=\"http://schemas.openxmlformats.org/wordprocessingml/2006/main\"><w:body>{body}</w:body></w:document>"
    );
    let mut archive = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
    let options = zip::write::SimpleFileOptions::default()
        .compression_method(zip::CompressionMethod::Deflated);
    archive.start_file("[Content_Types].xml", options).unwrap();
    archive.write_all(b"<Types/>").unwrap();
    archive.start_file("matlab/document.xml", options).unwrap();
    archive.write_all(xml.as_bytes()).unwrap();
    archive.finish().unwrap().into_inner()
}

/// R2026a checkcode and codeIssues: Live Scripts and apps are checked with
/// Live Editor line numbers, fix ignores them, and the issue tables use the
/// documented column types.
#[test]
fn live_scripts_and_apps_are_checked_with_editor_lines_and_typed_issue_columns() {
    crate::source_check::admit_test_run_memory();
    let _serial = runmat_filesystem::provider_override_lock();
    let files = Arc::new(MemoryFsProvider::with_current_dir("/live"));
    files
        .write_project_path(
            "/live/measure.mlx",
            &packaged_document(&[
                ("title", "Saved measurements"),
                ("text", "Ignore this sample: example_only(3)."),
                ("code", "measurement = 17"),
                ("code", "other = 2;"),
            ]),
        )
        .unwrap();
    files
        .write_project_path(
            "/live/viewer.mlapp",
            &packaged_document(&[(
                "code",
                "classdef viewer < handle\n    methods\n        function show(app)\n            shown = 3\n        end\n    end\nend",
            )]),
        )
        .unwrap();
    files
        .write_project_path("/live/plain.m", b"value = 4\n")
        .unwrap();
    files
        .write_project_path("/broken/broken.mlx", b"not a package")
        .unwrap();
    let _provider = runmat_filesystem::replace_provider(files.clone());
    let mut session = crate::RunMatSession::with_frozen_environment(false, false, vec![]).unwrap();
    let result = crate::execute_text_request_for_testing(
        &mut session,
        r#"
        live = checkcode('measure.mlx', '-id', '-config=factory');
        assert(numel(live) == 1 && strcmp(live.id, 'NOPTS') && live.line == 3);
        app = checkcode('viewer.mlapp', '-id', '-config=factory');
        assert(numel(app) == 1 && strcmp(app.id, 'NOPRT') && app.line == 4);
        [text, paths] = checkcode('measure', '-string', '-config=factory');
        assert(startsWith(text, 'L 3 (C '), text);
        assert(endsWith(paths{1}, 'measure.mlx'));
        report = codeIssues(pwd, CodeAnalyzerConfiguration='factory');
        assert(numel(report.Files) == 3);
        issues = report.Issues;
        names = cellstr(string(issues.Properties.VariableNames));
        assert(isequal(names(:)', {'Location', 'Severity', 'Fixability', 'Description', 'CheckID', 'LineStart', 'LineEnd', 'ColumnStart', 'ColumnEnd', 'FullFilename'}), strjoin(names(:)', ','));
        assert(isstring(issues.Location) && isstring(issues.Description) && isstring(issues.FullFilename));
        assert(iscategorical(issues.Severity) && iscategorical(issues.Fixability) && iscategorical(issues.CheckID));
        assert(isa(issues.LineStart, 'double') && isa(issues.ColumnEnd, 'double'));
        mlx = issues(issues.Location == "measure.mlx", :);
        assert(height(mlx) == 1 && mlx.LineStart == 3 && mlx.CheckID == 'NOPTS' && mlx.Fixability == 'auto');
        assert(any(issues.Location == "viewer.mlapp" & issues.LineStart == 4));
        try
            checkcode('/broken/broken.mlx', '-fullpath');
            error('expected an unreadable package error');
        catch err
            assert(contains(err.message, 'not a Live Script or app package'), err.message);
        end
        suppressed = report.SuppressedIssues;
        snames = cellstr(string(suppressed.Properties.VariableNames));
        assert(strcmp(snames{5}, 'Suppression') && iscategorical(suppressed.CheckID));
        [after, results] = fix(report, 'NOPTS');
        assert(iscategorical(results.CheckID));
        assert(height(results) == 2 && sum(results.Success) == 1);
        assert(all(endsWith(results.FullFilename(results.Success), "plain.m")));
        assert(all(results.ErrorID(~results.Success) == "RunMat:CodeAnalyzer:PackagedSourceFix"));
        assert(sum(after.Issues.CheckID == 'NOPTS') == 1);
    "#,
    )
    .unwrap();
    assert!(result.error.is_none(), "{:?}", result.error);
    assert_eq!(
        String::from_utf8(files.read_project_path("/live/plain.m").unwrap()).unwrap(),
        "value = 4;\n"
    );
}

#[test]
fn ordinary_check_matrix_uses_project_policy_unreached_roots_and_typed_function_selection() {
    crate::source_check::admit_test_run_memory();
    let _serial = runmat_filesystem::provider_override_lock();
    let fs = Arc::new(MemoryFsProvider::with_current_dir("/project"));
    fs.write_project_path("/project/runmat.toml", b"[package]\nname=\"check-fixture\"\n[sources]\nroots=[\"src\"]\n[runtime.language]\ncompat=\"matlab\"\n").unwrap();
    fs.write_project_path("/project/src/main.m", b"answer=helper(41);\n")
        .unwrap();
    fs.write_project_path(
        "/project/src/helper.m",
        b"function y=helper(x)\ny=x+1;\nend\n",
    )
    .unwrap();
    fs.write_project_path(
        "/project/src/unused.m",
        b"% unused source must still be checked\nx = ;\n",
    )
    .unwrap();
    fs.write_project_path(
        "/project/src/app/server.m",
        b"function y=main(x)\ny=x+1;\nend\n",
    )
    .unwrap();
    fs.write_project_path(
        "/project/src/private/secret.m",
        b"function y=secret(x)\ny=x+1;\nend\n",
    )
    .unwrap();
    let provider: Arc<dyn FsProvider> = fs.clone();
    let _provider = runmat_filesystem::replace_provider(provider.clone());
    for (target, kind) in [
        (
            serde_json::json!({"kind":"script","path":"/project/src/main.m"}),
            "script",
        ),
        (
            serde_json::json!({"kind":"function","path":"/project/src/helper.m","function":"helper"}),
            "function",
        ),
        (
            serde_json::json!({"kind":"project","path":"/project/runmat.toml"}),
            "project",
        ),
        (
            serde_json::json!({"kind":"function","path":"/project/src/app/server.m","function":"main"}),
            "function",
        ),
        (
            serde_json::json!({"kind":"function","path":"/project/src/private/secret.m","function":"secret"}),
            "function",
        ),
    ] {
        let request: SourceCheckRequest =
            serde_json::from_value(serde_json::json!({"target":target,
            "userSettingsJson":"{\"runtime\":{\"language\":{\"compat\":\"strict\"}}}"}))
            .unwrap();
        let report = futures::executor::block_on(check_source(request)).unwrap();
        assert_eq!(report.document_kind, kind);
        assert_eq!(report.language_compatibility, LanguageCompatMode::Matlab);
        assert!(report.project_revision.is_some());
        if kind == "project" {
            assert_eq!(report.documents.len(), 5);
            assert_eq!(report.outcome, CheckOutcome::Failed);
            let unused = report
                .documents
                .iter()
                .find(|d| d.path.ends_with("unused.m"))
                .unwrap();
            let syntax = unused
                .diagnostics
                .iter()
                .find(|d| d.code == "RunMat:ParseError")
                .unwrap();
            assert!(matches!(
                syntax.stage,
                runmat_static_analysis::project::check_report::CheckStage::Syntax
            ));
            assert_eq!(
                syntax.location.path.as_deref(),
                Some(std::path::Path::new("/project/src/unused.m"))
            );
        } else {
            assert_eq!(report.documents.len(), 1);
            assert!(!report.documents[0]
                .diagnostics
                .iter()
                .any(|d| d.code == "RunMat:Check:FunctionNotFound"));
        }
        assert!(Arc::ptr_eq(
            &runmat_filesystem::current_provider(),
            &provider
        ));
    }
    let selected: SourceCheckRequest = serde_json::from_value(serde_json::json!({
        "target":{"kind":"function","path":"/project/src/helper.m","function":"not_helper"}
    }))
    .unwrap();
    let missing = futures::executor::block_on(check_source(selected)).unwrap();
    assert!(missing.documents[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "RunMat:Check:FunctionNotFound"));
    let companion: SourceCheckRequest = serde_json::from_value(serde_json::json!({
        "target":{"kind":"function","path":"/project/src/main.m","function":"helper"}
    }))
    .unwrap();
    let wrong_primary = futures::executor::block_on(check_source(companion)).unwrap();
    assert!(wrong_primary.documents[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "RunMat:Check:FunctionNotFound"));
    let malformed: SourceCheckRequest = serde_json::from_value(serde_json::json!({
        "target":{"kind":"function","path":"/project/src/unused.m","function":"missing"}
    }))
    .unwrap();
    let syntax = futures::executor::block_on(check_source(malformed)).unwrap();
    assert!(syntax.documents[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "RunMat:ParseError"));
    assert!(!syntax.documents[0]
        .diagnostics
        .iter()
        .any(|d| d.code == "RunMat:Check:FunctionNotFound"));
    // A native embedding resolves its actual host layers at this same captured
    // boundary. It cannot accidentally fall back to browser defaults or select
    // a second project from the process CWD. Exercise the existing canonical
    // explicit-file layer above the captured project's MATLAB policy.
    let host_settings = tempfile::Builder::new().suffix(".toml").tempfile().unwrap();
    std::fs::write(
        host_settings.path(),
        "[runtime.language]\ncompat='strict'\n",
    )
    .unwrap();
    let native: SourceCheckRequest = serde_json::from_value(serde_json::json!({
        "target":{"kind":"script","path":"/project/src/main.m"}
    }))
    .unwrap();
    let native_report =
        futures::executor::block_on(check_source_with_runtime_settings(native, |settings| {
            use runmat_config::runtime::{ConfigLoadOptions, ConfigLoader, UserSettingsSource};
            let project = settings
                .project
                .expect("Core must retain the captured project");
            assert!(project.source.contains("check-fixture"));
            ConfigLoader::load_with_options(&ConfigLoadOptions {
                user: UserSettingsSource::Disabled,
                project_document: Some((project.source, project.format)),
                explicit_file: Some(host_settings.path().into()),
                policy: settings.policy,
                environment: false,
                ..Default::default()
            })
            .map_err(|error| error.to_string())
        }))
        .unwrap();
    assert_eq!(
        native_report.language_compatibility,
        LanguageCompatMode::Strict
    );
    assert_eq!(native_report.project_revision, syntax.project_revision);

    // Analyzer presentation keeps the complete ordinary diagnostic inventory.
    // Only actual directives on the primary source can mark a warning.
    fs.write_project_path(
        "/project/src/annotated.m",
        b"x = missing_analyzer_fixture_function(3); %#ok<RM-RES0001>\n",
    )
    .unwrap();
    fs.write_project_path(
        "/project/src/invalid_annotated.m",
        b"%#ok<*RunMat:ParseError>\nx = ;\n",
    )
    .unwrap();
    for (file, malformed) in [("annotated.m", false), ("invalid_annotated.m", true)] {
        let path = format!("/project/src/{file}");
        let request = || {
            serde_json::from_value(serde_json::json!({
                "target":{"kind":"script","path":path}
            }))
            .unwrap()
        };
        let plain = futures::executor::block_on(check_source(request())).unwrap();
        let annotated =
            futures::executor::block_on(check_source_for_analyzer(request(), |settings| {
                settings.resolve().map_err(|error| error.to_string())
            }))
            .unwrap();
        assert!(plain.documents[0].analyzer.is_none());
        assert_eq!(
            serde_json::to_value(&plain).unwrap(),
            serde_json::to_value(&annotated).unwrap(),
        );
        let document = &annotated.documents[0];
        let facts = document.analyzer.as_ref().unwrap();
        if malformed {
            assert_eq!(document.outcome, CheckOutcome::Failed);
            assert!(facts.complexity.is_empty());
            assert!(facts.suppressed.is_empty());
        } else {
            assert_eq!(facts.complexity.len(), 1);
            assert_eq!(facts.suppressed.len(), 1);
            let candidate = &facts.suppressed[0];
            assert_eq!(candidate.directive_line, 1);
            assert_eq!(document.diagnostics[candidate.index].code, "RM-RES0001");
        }
    }

    use runmat_runtime::context::{
        AnalyzerConfiguration, AnalyzerPathMode, AnalyzerSeverity, RuntimeContext,
        RuntimeServicePorts, RuntimeSourceAnalyzer,
    };
    let new_runtime = || {
        RuntimeContext::new(std::rc::Rc::new(
            runmat_runtime::execution::RuntimeExecutionService::new(),
        ))
    };
    let runtime = new_runtime();
    let port = CoreSourceAnalyzer(runtime.local_identity());
    let first = std::path::PathBuf::from("/project/src/invalid_annotated.m");
    let second = std::path::PathBuf::from("/project/src/annotated.m");
    let reports = futures::executor::block_on(port.analyze(
        runtime.clone(),
        vec![first.clone(), second.clone()],
        Vec::new(),
        AnalyzerConfiguration::Factory,
        None,
    ))
    .unwrap();
    assert_eq!(
        reports.iter().map(|r| &r.path).collect::<Vec<_>>(),
        [&first, &second]
    );
    assert!(reports[0]
        .diagnostics
        .iter()
        .any(|d| { d.severity == AnalyzerSeverity::Error && d.suppression.is_none() }));
    assert!(reports[1].diagnostics.iter().any(|d| {
        d.code == "RM-RES0001"
            && d.suppression
                .is_some_and(|setting| setting.directive_line == 1)
            && d.source.as_ref() == Some(&second)
    }));
    let [issues, suppressed] = runtime.analyzer_issue_tables(&reports).unwrap();
    use runmat_runtime::builtins::table::{table_height, table_variable_names_from_object};
    let runmat_value::Value::Object(issues) = issues.value() else {
        panic!("ordinary issues must be a table")
    };
    let runmat_value::Value::Object(suppressed) = suppressed.value() else {
        panic!("suppressed issues must be a table")
    };
    assert!(table_height(issues).unwrap() >= 1);
    assert_eq!(table_height(suppressed).unwrap(), 1);
    let normal_names = table_variable_names_from_object(issues).unwrap();
    let suppressed_names = table_variable_names_from_object(suppressed).unwrap();
    assert_eq!(
        normal_names,
        [
            "Location",
            "Severity",
            "Fixability",
            "Description",
            "CheckID",
            "LineStart",
            "LineEnd",
            "ColumnStart",
            "ColumnEnd",
            "FullFilename"
        ]
    );
    assert_eq!(suppressed_names[4], "Suppression");
    assert_eq!(suppressed_names.len(), normal_names.len() + 1);
    use runmat_runtime::builtins::common::path_state::SearchPath;
    fs.write_project_path("/project/annotated.m", b"value = 1;\n")
        .unwrap();
    let selected_id = runtime.local_identity();
    let runtime = runtime
        .with_search_path(Arc::new(SearchPath::new("/project/src".into())))
        .with_service_ports(
            RuntimeServicePorts::default()
                .with_source_analyzer(std::rc::Rc::new(CoreSourceAnalyzer(selected_id))),
        );
    let lookup = futures::executor::block_on(runtime.analyze_m_files(
        "checkcode",
        &[
            "invalid_annotated.m".into(),
            "annotated.m".into(),
            "./src/annotated.m".into(),
        ],
        AnalyzerPathMode::Search,
    ))
    .unwrap();
    assert_eq!(lookup[0].path, first);
    assert_eq!(lookup[1].path, std::path::Path::new("/project/annotated.m"));
    assert_eq!(lookup[2].path, second);
    assert!(lookup[2].diagnostics.iter().any(|item| item
        .suppression
        .is_some_and(|setting| setting.directive_line == 1)));
    let missing = futures::executor::block_on(runtime.analyze_m_files(
        "checkcode",
        &["./invalid_annotated.m".into()],
        AnalyzerPathMode::Search,
    ))
    .unwrap_err();
    assert_eq!(
        missing.identifier(),
        Some("RunMat:CodeAnalyzer:FileNotFound")
    );
    let absolute = futures::executor::block_on(runtime.analyze_m_files(
        "checkcode",
        &["/project/src/annotated.m".into()],
        AnalyzerPathMode::Absolute,
    ))
    .unwrap();
    assert_eq!(absolute[0].path, second);
    let relative = futures::executor::block_on(runtime.analyze_m_files(
        "checkcode",
        &["annotated.m".into()],
        AnalyzerPathMode::Absolute,
    ))
    .unwrap_err();
    assert_eq!(
        relative.identifier(),
        Some("RunMat:CodeAnalyzer:ExpectedAbsolutePath")
    );
    let args = runmat_runtime::call::BuiltinArguments::from_borrowed(
        &[
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("src/annotated.m")),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("-string")),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("-notok")),
            runmat_value::Value::CharArray(runmat_value::CharArray::new_row("-id")),
        ],
        Some(&runtime),
    )
    .unwrap();
    let result = futures::executor::block_on(
        runmat_runtime::builtins::diagnostics::checkcode::checkcode_builtin(
            Some(runtime.clone()),
            Some(2),
            args,
        ),
    )
    .unwrap();
    let [runmat_value::Value::CharArray(messages), runmat_value::Value::Cell(paths)] =
        result.as_slice()
    else {
        panic!("expected character diagnostics and a path cell array");
    };
    assert_eq!(paths.data().len(), 1);
    let runmat_value::Value::CharArray(path) = &paths.data()[0] else {
        panic!("expected a character vector for the checked path");
    };
    let decode = |value: &runmat_value::CharArray| {
        runmat_value::decode_utf16_code_units(value.data()).unwrap()
    };
    assert!(decode(messages).contains("RM-RES0001"));
    assert_eq!(decode(path), "/project/src/annotated.m");

    for name in [
        "/project/analyzer_tree/z.m",
        "/project/analyzer_tree/nested/a.M",
    ] {
        fs.write_project_path(name, b"value = 1;\n").unwrap();
    }
    fs.write_project_path("/project/analyzer_tree/data.csv", b"1,2\n")
        .unwrap();
    let inspect = |descend| {
        futures::executor::block_on(runtime.analyze_m_targets(
            "codeIssues",
            &["analyzer_tree".into(), "analyzer_tree/z.m".into()],
            descend,
        ))
        .unwrap()
        .into_iter()
        .map(|report| report.path)
        .collect::<Vec<_>>()
    };
    assert_eq!(
        inspect(false),
        [std::path::PathBuf::from("/project/analyzer_tree/z.m")]
    );
    assert_eq!(
        inspect(true),
        [
            std::path::PathBuf::from("/project/analyzer_tree/nested/a.M"),
            std::path::PathBuf::from("/project/analyzer_tree/z.m"),
        ]
    );
    let refused = futures::executor::block_on(port.analyze(
        new_runtime(),
        vec![first],
        Vec::new(),
        AnalyzerConfiguration::Factory,
        None,
    ))
    .unwrap_err();
    assert_eq!(
        refused.identifier(),
        Some("RunMat:CodeAnalyzer:SelectedSessionMismatch")
    );
    let cancellation = runmat_execution::cancellation::CancellationSource::new();
    let runtime = runtime.with_cancellation_token(cancellation.token());
    assert!(cancellation.cancel(runmat_execution::CancellationReason::User));
    let cancelled = futures::executor::block_on(port.analyze(
        runtime,
        vec![second],
        Vec::new(),
        AnalyzerConfiguration::Factory,
        None,
    ))
    .unwrap_err();
    assert_eq!(cancelled.identifier(), Some("RunMat:Cancelled"));

    // The selected version does not exist: an unavailable immutable input
    // must reject instead of silently falling back to the live workspace bytes.
    let pinned: SourceCheckRequest = serde_json::from_value(serde_json::json!({
        "target":{"kind":"script","path":"/project/src/main.m"},
        "inputManifest":{"snapshotId":"missing-version","entries":[{"path":"/project/src/main.m","content":{"kind":"file","versionId":"absent","size":19}}]}
    })).unwrap();
    let resolved = std::cell::Cell::new(false);
    assert!(
        futures::executor::block_on(check_source_with_runtime_settings(pinned, |settings| {
            resolved.set(true);
            settings.resolve().map_err(|error| error.to_string())
        }))
        .is_err()
    );
    assert!(
        !resolved.get(),
        "unavailable captured inputs precede host resolution"
    );
    assert!(Arc::ptr_eq(
        &runmat_filesystem::current_provider(),
        &provider
    ));
}
