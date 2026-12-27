//! The error of the main program, as the person who sent the run may read it.

const MAX_CHARACTERS: usize = 500;

/// The error in one short line, without addresses, home folders and anything like a credential.
/// Empty if the error is.
pub(super) fn one_line(error: &str) -> String {
    let mut words = Vec::new();
    let mut after_secret_name = false;
    for word in error.split_whitespace() {
        let secret = std::mem::replace(&mut after_secret_name, announces_a_secret(word));
        if secret || is_credential(word) {
            if words.last().map(String::as_str) != Some("[removed]") {
                words.push("[removed]".to_owned());
            }
        } else if is_address(word) {
            words.push("[address]".to_owned());
        } else {
            words.push(without_home_folder(word));
        }
    }
    let line = words.join(" ");
    match line.char_indices().nth(MAX_CHARACTERS) {
        Some((end, _)) => format!("{}…", &line[..end]),
        None => line,
    }
}

const SECRET_NAMES: [&str; 8] = [
    "authorization",
    "bearer",
    "credential",
    "passwd",
    "password",
    "secret",
    "signature",
    "token",
];

fn names_a_secret(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    SECRET_NAMES.iter().any(|secret| name.ends_with(secret))
        || name.ends_with("api_key")
        || name.ends_with("apikey")
}

/// `password:` and `token=` announce the next word, and so does `Bearer`.
fn announces_a_secret(word: &str) -> bool {
    word.strip_suffix([':', '=']).is_some_and(names_a_secret) || word.eq_ignore_ascii_case("bearer")
}

fn is_credential(word: &str) -> bool {
    let named = word
        .split_once(['=', ':'])
        .is_some_and(|(name, value)| !value.is_empty() && names_a_secret(name.trim_matches('"')));
    // Names in an error are words joined by separators. A long run of letters and digits
    // together is a key, a token or a digest.
    let random = word
        .split(|character: char| !character.is_ascii_alphanumeric())
        .any(|part| {
            part.len() >= 20
                && part.contains(|character: char| character.is_ascii_digit())
                && part.contains(|character: char| character.is_ascii_alphabetic())
        });
    named || random
}

fn is_address(word: &str) -> bool {
    word.contains("://")
        || word.contains('@')
        || word
            .trim_matches(|character: char| !character.is_ascii_alphanumeric())
            .parse::<std::net::SocketAddr>()
            .is_ok()
        || word
            .trim_matches(|character: char| !character.is_ascii_alphanumeric())
            .parse::<std::net::IpAddr>()
            .is_ok()
}

/// Replace `/home/NAME`, `/Users/NAME`, `C:\Users\NAME` and `/root` by `~`.
fn without_home_folder(word: &str) -> String {
    for parent in ["/home/", "/Users/", "\\Users\\"] {
        if let Some(at) = word.find(parent) {
            let before = &word[..at];
            let before = match before.strip_suffix(':') {
                Some(path) if parent.starts_with('\\') => {
                    path.trim_end_matches(|character: char| character.is_ascii_alphabetic())
                }
                _ => before,
            };
            let rest = &word[at + parent.len()..];
            let folder = rest
                .find(|character: char| !(character.is_alphanumeric() || "._-".contains(character)))
                .unwrap_or(rest.len());
            return format!("{}~{}", before, &rest[folder..]);
        }
    }
    match word.find("/root/") {
        Some(at) if !word[..at].ends_with(|character: char| character.is_alphanumeric()) => {
            format!("{}~{}", &word[..at], &word[at + "/root".len()..])
        }
        _ => word.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_ordinary_message_stays_as_it_is() {
        for message in [
            "native execution protocol failed: closed wave has no signed node clock end",
            "native execution protocol failed: meshing DAG stage execution failed: remote \
             SurfaceMesh partition 1/4 failed after 0 progress records: execution failed: face \
             face_000012 has 3 self-intersections near [0.25, -1.5e-3, 0] m",
            "study.pull: the static solve of analysis.solve did not converge after 25 iterations \
             (residual 3.2e-4, limit 1e-8); see src/main.fea:41:3",
            "the node test-machine_2 lost its connection",
        ] {
            assert_eq!(one_line(message), message);
        }
    }

    #[test]
    fn credentials_and_addresses_are_removed() {
        for (message, line) in [
            (
                "request to https://person:hunter2@files.example.com/a?sig=abc failed",
                "request to [address] failed",
            ),
            (
                "Authorization: Bearer abc.def refused",
                "Authorization: [removed] refused",
            ),
            ("password: hunter2 refused", "password: [removed] refused"),
            ("token=hunter2, state 3", "[removed] state 3"),
            (
                "the key rmk_live_9f8e7d6c5b4a39281706f5e4 is unknown",
                "the key [removed] is unknown",
            ),
            ("cannot reach 10.1.2.3:8443.", "cannot reach [address]"),
            ("mail to person@example.com", "mail to [address]"),
        ] {
            assert_eq!(one_line(message), line);
        }
    }

    #[test]
    fn home_folders_are_removed_and_project_paths_stay() {
        for (message, line) in [
            (
                "cannot read '/home/person/project/src/box.brep'",
                "cannot read '~/project/src/box.brep'",
            ),
            ("cannot read /Users/person", "cannot read ~"),
            (
                "cannot read C:\\Users\\person\\box.brep",
                "cannot read ~\\box.brep",
            ),
            ("cannot read /root/box.brep", "cannot read ~/box.brep"),
            ("cannot read src/box.brep", "cannot read src/box.brep"),
        ] {
            assert_eq!(one_line(message), line);
        }
    }

    #[test]
    fn the_reason_is_one_short_line() {
        assert_eq!(one_line("first\n  second\r\nthird"), "first second third");
        assert_eq!(one_line(" \n"), "");
        let line = one_line(&"größer ".repeat(200));
        assert_eq!(line.chars().count(), MAX_CHARACTERS + 1);
    }
}
