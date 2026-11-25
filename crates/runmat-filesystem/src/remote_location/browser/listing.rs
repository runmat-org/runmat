//! Listing responses of the storage REST APIs: `ListBucketResult` (S3
//! ListObjectsV2, Cloud Storage XML API) and `EnumerationResults` (Azure List
//! Blobs). The responses are flat and machine-written, so a small scanner over
//! the needed elements is enough.

use super::ListPage;

/// The inner text of every `<tag>…</tag>` (or empty `<tag/>`) in `xml`, in
/// order. Elements of this name must not nest.
fn elements<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(start) = rest.find(&open) {
        let after = &rest[start + open.len()..];
        let Some(end_of_open) = after.find('>') else {
            break;
        };
        let attributes = &after[..end_of_open];
        // `<Blobs>` is not `<Blob>`: the name must end here.
        if !(attributes.is_empty() || attributes.starts_with(' ') || attributes.starts_with('/')) {
            rest = after;
            continue;
        }
        if attributes.ends_with('/') {
            out.push("");
            rest = &after[end_of_open + 1..];
            continue;
        }
        let body = &after[end_of_open + 1..];
        let Some(end) = body.find(&close) else {
            break;
        };
        out.push(&body[..end]);
        rest = &body[end + close.len()..];
    }
    out
}

fn unescape(text: &str) -> String {
    if !text.contains('&') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(index) = rest.find('&') {
        out.push_str(&rest[..index]);
        let after = &rest[index..];
        let Some(end) = after.find(';') else {
            out.push_str(after);
            return out;
        };
        let entity = &after[1..end];
        let decoded = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => entity
                .strip_prefix("#x")
                .and_then(|hex| u32::from_str_radix(hex, 16).ok())
                .or_else(|| entity.strip_prefix('#').and_then(|dec| dec.parse().ok()))
                .and_then(char::from_u32),
        };
        match decoded {
            Some(ch) => {
                out.push(ch);
                rest = &after[end + 1..];
            }
            None => {
                out.push('&');
                rest = &after[1..];
            }
        }
    }
    out.push_str(rest);
    out
}

fn first(xml: &str, tag: &str) -> Option<String> {
    elements(xml, tag).first().map(|text| unescape(text))
}

/// S3 ListObjectsV2 or the Cloud Storage XML API (`NextMarker` paging).
pub(crate) fn parse_list_bucket(xml: &str) -> ListPage {
    let objects = elements(xml, "Contents")
        .into_iter()
        .filter_map(|entry| {
            let key = first(entry, "Key")?;
            let size = first(entry, "Size")
                .and_then(|size| size.trim().parse().ok())
                .unwrap_or(0);
            Some((key, size))
        })
        .collect();
    let prefixes = elements(xml, "CommonPrefixes")
        .into_iter()
        .flat_map(|block| elements(block, "Prefix"))
        .map(unescape)
        .collect();
    let truncated = first(xml, "IsTruncated").is_some_and(|value| value.trim() == "true");
    let next = first(xml, "NextContinuationToken")
        .or_else(|| first(xml, "NextMarker"))
        .filter(|token| !token.is_empty())
        .filter(|_| truncated);
    ListPage {
        objects,
        prefixes,
        next,
    }
}

/// Azure List Blobs (`EnumerationResults`).
pub(crate) fn parse_enumeration(xml: &str) -> ListPage {
    let objects = elements(xml, "Blob")
        .into_iter()
        .filter_map(|blob| {
            let name = first(blob, "Name")?;
            let size = first(blob, "Content-Length")
                .and_then(|size| size.trim().parse().ok())
                .unwrap_or(0);
            Some((name, size))
        })
        .collect();
    let prefixes = elements(xml, "BlobPrefix")
        .into_iter()
        .filter_map(|block| first(block, "Name"))
        .collect();
    let next = first(xml, "NextMarker").filter(|marker| !marker.is_empty());
    ListPage {
        objects,
        prefixes,
        next,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_bucket_v2_with_prefixes_and_token() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/"><Name>b</Name><Prefix>d/</Prefix>
<KeyCount>3</KeyCount><IsTruncated>true</IsTruncated><NextContinuationToken>tok+1</NextContinuationToken>
<Contents><Key>d/a&amp;b.csv</Key><ETag>&quot;x&quot;</ETag><Size>12</Size></Contents>
<Contents><Key>d/</Key><Size>0</Size></Contents>
<CommonPrefixes><Prefix>d/sub/</Prefix></CommonPrefixes></ListBucketResult>"#;
        let page = parse_list_bucket(xml);
        assert_eq!(
            page.objects,
            vec![("d/a&b.csv".to_string(), 12), ("d/".to_string(), 0)]
        );
        assert_eq!(page.prefixes, vec!["d/sub/".to_string()]);
        assert_eq!(page.next.as_deref(), Some("tok+1"));
    }

    #[test]
    fn list_bucket_gcs_marker_and_untruncated() {
        let xml = "<ListBucketResult><Name>rmtest</Name><CommonPrefixes><Prefix>x/</Prefix></CommonPrefixes><Delimiter>/</Delimiter><Prefix></Prefix><KeyCount>0</KeyCount></ListBucketResult>";
        let page = parse_list_bucket(xml);
        assert!(page.objects.is_empty());
        assert_eq!(page.prefixes, vec!["x/".to_string()]);
        assert_eq!(page.next, None);
        let paged = "<ListBucketResult><IsTruncated>true</IsTruncated><NextMarker>x/b</NextMarker><Contents><Key>x/a</Key><Size>1</Size></Contents></ListBucketResult>";
        assert_eq!(parse_list_bucket(paged).next.as_deref(), Some("x/b"));
    }

    #[test]
    fn azure_enumeration() {
        let xml = r#"<?xml version="1.0" encoding="utf-8"?><EnumerationResults ServiceEndpoint="http://h/" ContainerName="c"><Prefix>d/</Prefix><Delimiter>/</Delimiter><Blobs><Blob><Name>d/a.csv</Name><Properties><Content-Length>7</Content-Length><Etag>0x8D</Etag></Properties></Blob><BlobPrefix><Name>d/sub/</Name></BlobPrefix></Blobs><NextMarker /></EnumerationResults>"#;
        let page = parse_enumeration(xml);
        assert_eq!(page.objects, vec![("d/a.csv".to_string(), 7)]);
        assert_eq!(page.prefixes, vec!["d/sub/".to_string()]);
        assert_eq!(page.next, None);
    }
}
