use super::*;

fn parse(text: &str) -> RemoteLocation {
    RemoteLocation::parse(text).unwrap().unwrap()
}

#[test]
fn parses_every_documented_form() {
    let s3 = parse("s3://bucketname/path_to_file/my.csv");
    assert_eq!(s3.scheme, RemoteScheme::S3);
    assert_eq!(s3.authority, "bucketname");
    assert_eq!(s3.key, "path_to_file/my.csv");

    let wasbs = parse("wasbs://container@account.blob.core.windows.net/path_to_file/file.ext");
    assert_eq!(wasbs.scheme, RemoteScheme::Wasbs { secure: true });
    assert_eq!(wasbs.authority, "container@account.blob.core.windows.net");
    assert_eq!(wasbs.key, "path_to_file/file.ext");

    for (text, authority) in [
        ("hdfs:/path_to_file", ""),
        ("hdfs:///path_to_file", ""),
        ("hdfs://hostname/path_to_file", "hdfs_host"),
        ("hdfs://myserver:7867/path_to_file", "myserver:7867"),
    ] {
        let hdfs = parse(text);
        assert_eq!(hdfs.scheme, RemoteScheme::Hdfs);
        let expected = if authority == "hdfs_host" {
            "hostname"
        } else {
            authority
        };
        assert_eq!(hdfs.authority, expected, "{text}");
        assert_eq!(hdfs.key, "path_to_file");
    }

    let gs = parse("gs://bucket/a/b/");
    assert_eq!((gs.authority.as_str(), gs.key.as_str()), ("bucket", "a/b"));

    let server = parse("runmat-server://acme/wing/data/run1.csv");
    assert_eq!(server.scheme, RemoteScheme::RunmatServer);
    assert_eq!(server.authority, "acme/wing");
    assert_eq!(server.key, "data/run1.csv");
    assert_eq!(
        server.to_string(),
        "runmat-server://acme/wing/data/run1.csv"
    );
}

#[test]
fn normalizes_dot_segments_and_rejects_escapes() {
    assert_eq!(parse("s3://b/x/./y/../z.csv").key, "x/z.csv");
    assert!(RemoteLocation::parse("s3://b/../z").is_err());
    assert!(RemoteLocation::parse("s3:///key").is_err());
    assert!(RemoteLocation::parse("s3://b/a?b").is_err());
    assert!(RemoteLocation::parse("wasbs://container/path").is_err());
    assert!(RemoteLocation::parse("runmat-server://org").is_err());
}

#[test]
fn local_paths_and_other_urls_are_not_remote_locations() {
    for text in [
        "/tmp/a.csv",
        "C:\\data\\a.csv",
        "a.csv",
        "file:///a",
        "ftp://x/y",
    ] {
        assert!(RemoteLocation::parse(text).unwrap().is_none(), "{text}");
        assert!(!is_remote_location(Path::new(text)), "{text}");
    }
    assert!(is_remote_location(Path::new("S3://b/k")));
    // Internet and object URLs are remote locations (see web.rs).
    assert!(is_remote_location(Path::new("https://x/y")));
}

#[test]
fn remote_locations_are_absolute_in_every_namespace() {
    use crate::FsPathNamespace;
    let path = Path::new("s3://bucket/a.csv");
    assert!(FsPathNamespace::NativeOs.is_absolute(path));
    assert!(FsPathNamespace::VirtualRooted.is_absolute(path));
}

#[test]
fn routing_can_be_turned_off() {
    let _guard = crate::provider_override_lock();
    set_remote_locations_enabled(false);
    let error = route(Path::new("s3://bucket/a.csv"))
        .unwrap()
        .err()
        .unwrap();
    set_remote_locations_enabled(true);
    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied);
    assert!(route(Path::new("/local/a.csv")).is_none());
}
