use runmat_package::{GitRepositoryUrl, GitSelector, NormalizedRelativePath};
use runmat_package_cache_native::filesystem::CacheLayout;
use runmat_package_cache_native::git::{GitAcquireRequest, NativeGitClient};
use std::fs;
use std::process::{Command, Output};
use tempfile::TempDir;

#[test]
fn explicit_primary_outside_source_roots_runs_by_path_and_declared_entrypoint() {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    let cache = temp.path().join("cache");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::create_dir_all(project.join("scripts")).unwrap();
    fs::write(
        project.join("src/helper.m"),
        "function y = helper(); y = 2; end\n",
    )
    .unwrap();
    fs::write(
        project.join("runmat.toml"),
        r#"[package]
name = "primary-outside-roots"
version = "1.0.0"

[sources]
roots = ["src"]

[entrypoints.report]
path = "scripts/report.m"
"#,
    )
    .unwrap();
    let script = project.join("scripts/report.m");
    fs::write(&script, "answer = helper() + 40\n").unwrap();

    for args in [&["run", "scripts/report.m"][..], &["run", "report"][..]] {
        let output = runmat(&project, &cache, args);
        assert!(output.status.success(), "{args:?}: {output:?}");
    }

    // The explicitly selected file is captured anew on the next invocation;
    // its program identity cannot alias the previous driver bytes.
    fs::write(&script, "answer = helper() + 41\n").unwrap();
    let output = runmat(&project, &cache, &["run", "report"]);
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains("answer = 43"));
}

#[test]
fn package_inspect_emits_the_deterministic_release_contract() {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    let cache = temp.path().join("cache");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(
        project.join("runmat.toml"),
        r#"
[package]
name = "tools"
organization = "acme"
version = "1.2.3"

[sources]
roots = ["src"]

[publish]
license = "MIT"
"#,
    )
    .unwrap();
    fs::write(
        project.join("src/tool.m"),
        "function value = tool(); value = 42; end\n",
    )
    .unwrap();

    let first = runmat(&project, &cache, &["package", "inspect", "--json"]);
    let second = runmat(&project, &cache, &["package", "inspect", "--json"]);
    assert!(first.status.success(), "{first:?}");
    assert_eq!(first.stdout, second.stdout);
    let output: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(output["manifest"]["version"], "1.2.3");
    assert_eq!(output["manifest"]["license"], "MIT");
    assert_eq!(output["inventory"]["fileCount"], 2);
    assert!(output["manifest"]["artifactDigest"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));
}

#[test]
fn offline_git_project_resolves_locks_checks_and_executes_from_shared_cache() {
    let temp = TempDir::new().unwrap();
    let cache = temp.path().join("cache");
    let source = create_source_repository(temp.path().join("source"));
    let repository = GitRepositoryUrl::new("https://example.com/acme/helper.git").unwrap();
    let layout = CacheLayout::new(cache.clone());
    layout.create().unwrap();
    seed_shared_repository(&layout, &repository, &source);
    let commit = source.head().unwrap().target().unwrap().to_string();
    NativeGitClient::new(layout)
        .acquire(&GitAcquireRequest {
            repository,
            selector: GitSelector::Rev {
                value: commit.clone(),
            },
            subdir: NormalizedRelativePath::new(".").unwrap(),
            allow_network: false,
        })
        .unwrap();

    let project = temp.path().join("project");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::write(project.join("src/main.m"), "answer = helper();\n").unwrap();
    fs::write(
        project.join("runmat.toml"),
        format!(
            r#"
[package]
name = "application"
version = "1.0.0"

[sources]
roots = ["src"]

[dependencies]
helper = {{ git = "https://example.com/acme/helper.git", rev = "{commit}", version = "2.0.0" }}
"#
        ),
    )
    .unwrap();

    let resolved = runmat(&project, &cache, &["--offline", "package", "resolve"]);
    assert!(resolved.status.success(), "{resolved:?}");
    assert!(project.join("runmat.lock").is_file());

    let checked = runmat(&project, &cache, &["--offline", "check", "src/main.m"]);
    assert!(checked.status.success(), "{checked:?}");
    assert!(!String::from_utf8_lossy(&checked.stdout).contains("cannot find function"));

    let executed = runmat(&project, &cache, &["--offline", "run", "src/main.m"]);
    assert!(executed.status.success(), "{executed:?}");
}

#[test]
fn frozen_path_project_executes_from_verified_vendor_copy_and_rejects_tampering() {
    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    let cache = temp.path().join("cache");
    fs::create_dir_all(project.join("src")).unwrap();
    fs::create_dir_all(project.join("deps/helper/src")).unwrap();
    fs::write(project.join("src/main.m"), "answer = helper();\n").unwrap();
    fs::write(
        project.join("runmat.toml"),
        r#"
[package]
name = "application"
version = "1.0.0"
[sources]
roots = ["src"]
[dependencies]
helper = { path = "deps/helper", version = "2.0.0" }
"#,
    )
    .unwrap();
    fs::write(
        project.join("deps/helper/runmat.toml"),
        r#"
[package]
name = "helper"
version = "2.0.0"
[sources]
roots = ["src"]
"#,
    )
    .unwrap();
    fs::write(
        project.join("deps/helper/src/helper.m"),
        "function value = helper(); value = 42; end\n",
    )
    .unwrap();

    let resolved = runmat(&project, &cache, &["package", "resolve"]);
    assert!(resolved.status.success(), "{resolved:?}");
    let unvendored = runmat(&project, &cache, &["--frozen", "run", "src/main.m"]);
    assert!(!unvendored.status.success(), "{unvendored:?}");
    assert!(
        String::from_utf8_lossy(&unvendored.stderr)
            .contains(runmat_package::VENDOR_MANIFEST_FILENAME),
        "{unvendored:?}"
    );
    let vendored = runmat(&project, &cache, &["package", "vendor"]);
    assert!(vendored.status.success(), "{vendored:?}");
    let vendor_manifest: runmat_package::VendorManifest = serde_json::from_slice(
        &fs::read(project.join(runmat_package::VENDOR_MANIFEST_FILENAME)).unwrap(),
    )
    .unwrap();
    let helper = vendor_manifest
        .packages
        .iter()
        .find(|package| matches!(package.source, runmat_package::SourceId::Path(_)))
        .unwrap();
    let vendored_helper = project.join(helper.path.as_str()).join("src/helper.m");
    assert!(vendored_helper.is_file());

    fs::remove_dir_all(project.join("deps")).unwrap();
    let frozen = runmat(&project, &cache, &["--frozen", "run", "src/main.m"]);
    assert!(frozen.status.success(), "{frozen:?}");

    fs::write(
        &vendored_helper,
        "function value = helper(); value = 7; end\n",
    )
    .unwrap();
    let tampered = runmat(&project, &cache, &["--frozen", "run", "src/main.m"]);
    assert!(!tampered.status.success(), "{tampered:?}");
    assert!(
        String::from_utf8_lossy(&tampered.stderr)
            .contains("does not match its locked manifest and tree digests"),
        "{tampered:?}"
    );
}

#[test]
fn declared_java_artifact_executes_from_the_project_package() {
    let Some(java_home) = std::env::var_os("RUNMAT_TEST_JAVA_HOME").map(std::path::PathBuf::from)
    else {
        eprintln!("RUNMAT_TEST_JAVA_HOME is unset; packaged Java execution was not requested");
        return;
    };
    let javac = java_home
        .join("bin")
        .join(if cfg!(windows) { "javac.exe" } else { "javac" });
    let jar = java_home
        .join("bin")
        .join(if cfg!(windows) { "jar.exe" } else { "jar" });
    if !javac.is_file() || !jar.is_file() {
        eprintln!("packaged Java execution requires javac and jar");
        return;
    }

    let temp = TempDir::new().unwrap();
    let project = temp.path().join("project");
    let cache = temp.path().join("cache");
    let java_source = temp.path().join("java/fixture/packaged/Value.java");
    let java_classes = temp.path().join("classes");
    fs::create_dir_all(java_source.parent().unwrap()).unwrap();
    fs::create_dir_all(&java_classes).unwrap();
    fs::create_dir_all(project.join("src")).unwrap();
    fs::create_dir_all(project.join("lib")).unwrap();
    fs::write(
        &java_source,
        "package fixture.packaged; public final class Value { private Value() {} public static int read() { return 73; } }",
    )
    .unwrap();
    assert!(Command::new(&javac)
        .args(["-d", java_classes.to_str().unwrap()])
        .arg(&java_source)
        .status()
        .unwrap()
        .success());
    let jar_path = project.join("lib/fixture.jar");
    assert!(Command::new(&jar)
        .args(["--create", "--file"])
        .arg(&jar_path)
        .args(["-C", java_classes.to_str().unwrap(), "."])
        .status()
        .unwrap()
        .success());
    fs::write(
        project.join("runmat.toml"),
        r#"
[package]
name = "java-application"
version = "1.0.0"

[sources]
roots = ["src"]

[java-artifacts.fixture]
path = "lib/fixture.jar"
"#,
    )
    .unwrap();
    fs::write(
        project.join("src/main.m"),
        "value = fixture.packaged.Value.read(); disp(value);\n",
    )
    .unwrap();

    let output = Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(&project)
        .env("RUNMAT_PACKAGE_CACHE_DIR", &cache)
        .env(
            "RUNMAT_EXECUTION_STATE_DIR",
            temp.path().join("execution-state"),
        )
        .env("JAVA_HOME", &java_home)
        .env("NO_GUI", "1")
        .env_remove("RUNMAT_CONFIG")
        .args(["run", "src/main.m"])
        .output()
        .expect("run packaged Java project");
    assert!(output.status.success(), "{output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "73");
}

fn runmat(project: &std::path::Path, cache: &std::path::Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_runmat"))
        .current_dir(project)
        .env("RUNMAT_PACKAGE_CACHE_DIR", cache)
        .env_remove("RUNMAT_CONFIG")
        .args(args)
        .output()
        .expect("run package CLI")
}

fn create_source_repository(path: std::path::PathBuf) -> git2::Repository {
    fs::create_dir_all(path.join("src")).unwrap();
    fs::write(
        path.join("src/helper.m"),
        "function value = helper(); value = 42; end\n",
    )
    .unwrap();
    fs::write(
        path.join("runmat.toml"),
        r#"
[package]
name = "helper"
version = "2.0.0"

[sources]
roots = ["src"]
"#,
    )
    .unwrap();
    let repository = git2::Repository::init(&path).unwrap();
    let mut index = repository.index().unwrap();
    index
        .add_all(["*"], git2::IndexAddOption::DEFAULT, None)
        .unwrap();
    index.write().unwrap();
    let tree_id = index.write_tree().unwrap();
    {
        let tree = repository.find_tree(tree_id).unwrap();
        let signature = git2::Signature::now("RunMat Test", "test@runmat.invalid").unwrap();
        repository
            .commit(
                Some("refs/heads/main"),
                &signature,
                &signature,
                "initial",
                &tree,
                &[],
            )
            .unwrap();
    }
    repository.set_head("refs/heads/main").unwrap();
    repository
}

fn seed_shared_repository(
    layout: &CacheLayout,
    identity: &GitRepositoryUrl,
    source: &git2::Repository,
) {
    let target = git2::Repository::init_bare(layout.git_repository_path(identity)).unwrap();
    target.remote("origin", identity.as_str()).unwrap();
    target
        .remote("seed", source.path().parent().unwrap().to_str().unwrap())
        .unwrap();
    target
        .find_remote("seed")
        .unwrap()
        .fetch(&["+refs/heads/main:refs/heads/seed"], None, None)
        .unwrap();
}

#[test]
fn local_package_install_resolves_its_dependency_after_restart() {
    let temp = TempDir::new().unwrap();
    let base = temp.path();
    let cache = base.join("cache");
    let id = "4aab6bd4-591b-44a4-9fa5-7683c099610b";
    for (name, uuid, dependencies) in [
        ("vectors", id, serde_json::json!([])),
        (
            "geometry",
            "dbacb02e-16ad-4f56-a287-bc4c63217305",
            serde_json::json!([{"name":"vectors","id":id,"compatibleVersions":">=1.0.0 <2.0.0"}]),
        ),
    ] {
        let path = base.join(name);
        fs::create_dir_all(path.join("resources")).unwrap();
        fs::create_dir(path.join("src")).unwrap();
        fs::write(path.join("resources/mpackage.json"),serde_json::json!({"name":name,"id":uuid,"schemaVersion":"1.1.0","version":"1.0.0","folders":[{"path":"src"}],"dependencies":dependencies}).to_string()).unwrap();
    }
    fs::write(
        base.join("vectors/src/vecAnswer.m"),
        "function y=vecAnswer(); y=42; end\n",
    )
    .unwrap();
    fs::write(
        base.join("geometry/src/geoAnswer.m"),
        "function y=geoAnswer(); y=vecAnswer(); end\n",
    )
    .unwrap();
    fs::write(
        base.join("activate.m"),
        r#"
        assert(isempty(mpmlist()));
        rejected=false;
        try
            mpminstall('geometry');
        catch
            rejected=true;
        end
        assert(rejected && isempty(mpmlist()));
        v=mpminstall('vectors');
        assert(strcmp(v.Name,'vectors'));
        g=mpminstall('geometry');
        assert(geoAnswer()==42);
        assert(numel(mpmlist())==2);
        p=mpmcreate('example','work','Version','2.1.0','Summary','Vector operations');
        assert(strcmp(p.Version,'2.1.0'));
        assert(numel(mpmlist('operations'))==1);
        rejected=false;
        try
            mpmcreate('example','work');
        catch
            rejected=true;
        end
        assert(rejected);
    "#,
    )
    .unwrap();
    let activate = runmat(base, &cache, &["run", "activate.m"]);
    assert!(activate.status.success(), "{activate:?}");
    let project = base.join("installed");
    assert!(!runmat(
        base,
        &cache,
        &["package", "install", "geometry", "--output", "installed"]
    )
    .status
    .success());
    assert!(!project.exists());
    let args = [
        "package",
        "install",
        "geometry",
        "--dependency",
        "vectors",
        "--output",
        "installed",
    ];
    let installed = runmat(base, &cache, &args);
    assert!(installed.status.success(), "{installed:?}");
    assert!(!runmat(base, &cache, &args).status.success());
    let list = runmat(&project, &cache, &["package", "list"]);
    assert!(
        list.status.success() && String::from_utf8_lossy(&list.stdout).contains("geometry 1.0.0"),
        "{list:?}"
    );
    fs::write(project.join("checkPackage.m"), "assert(geoAnswer()==42); assert(numel(mpmlist())==2); p=mpmlist('Name','vectors'); assert(strcmp(p.Name,'vectors'));\n").unwrap();
    let check = runmat(&project, &cache, &["run", "checkPackage.m"]);
    assert!(check.status.success(), "{check:?}");
}
