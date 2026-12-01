//! A small HTTP/1.1 file server for internet-location tests: `HEAD` and
//! `GET` (with one `bytes=a-b` range) of the files in a map, with `ETag`,
//! `Last-Modified` and `Content-Length`. Every other method answers 405.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};

pub type Files = Arc<Mutex<HashMap<String, Vec<u8>>>>;

/// Serve `files` (keyed by URL path, e.g. `/data/a.parquet`) on
/// `127.0.0.1`; returns the base URL (`http://127.0.0.1:port`).
pub fn serve(files: Files) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
    let url = format!("http://{}", listener.local_addr().expect("address"));
    std::thread::spawn(move || {
        for stream in listener.incoming().flatten() {
            let files = Arc::clone(&files);
            std::thread::spawn(move || {
                let _ = answer(stream, &files);
            });
        }
    });
    url
}

fn answer(mut stream: TcpStream, files: &Files) -> std::io::Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);
    loop {
        let mut request = String::new();
        if reader.read_line(&mut request)? == 0 {
            return Ok(());
        }
        let mut parts = request.split_whitespace();
        let (method, path) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        let mut range = None;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line)?;
            let line = line.trim_end();
            if line.is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':') {
                if name.eq_ignore_ascii_case("range") {
                    range = value.trim().strip_prefix("bytes=").and_then(|spec| {
                        let (start, end) = spec.split_once('-')?;
                        Some((start.parse::<usize>().ok()?, end.parse::<usize>().ok()?))
                    });
                }
            }
        }
        let body = files.lock().unwrap().get(path).cloned();
        let response = match (method, body) {
            ("GET" | "HEAD", Some(body)) => {
                let etag = format!("\"{:x}-{}\"", fnv(&body), body.len());
                let (status, slice, extra) = match range {
                    Some((start, end)) if start < body.len() => {
                        let end = end.min(body.len() - 1);
                        (
                            "206 Partial Content",
                            body[start..=end].to_vec(),
                            format!("Content-Range: bytes {start}-{end}/{}\r\n", body.len()),
                        )
                    }
                    _ => ("200 OK", body, String::new()),
                };
                let mut head = format!(
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nETag: {etag}\r\n\
Last-Modified: Wed, 25 Nov 2026 00:00:00 GMT\r\nAccept-Ranges: bytes\r\n{extra}\r\n",
                    slice.len()
                )
                .into_bytes();
                if method == "GET" {
                    head.extend_from_slice(&slice);
                }
                head
            }
            ("GET" | "HEAD", None) => {
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec()
            }
            _ => b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n".to_vec(),
        };
        stream.write_all(&response)?;
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf29ce484222325, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x100000001b3)
    })
}
