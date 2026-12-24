//! The limits refuse sources that nest too deep and pass long flat ones. A source that passes
//! parses on a thread with an ordinary 2 MiB stack; unoptimized code uses many times that.

fn parse(source: String) -> Result<(), String> {
    std::thread::Builder::new()
        .stack_size(if cfg!(debug_assertions) {
            64 << 20
        } else {
            2 << 20
        })
        .spawn(move || {
            runmat_parser::check_nesting(&source)
                .and_then(|()| runmat_parser::parse(&source))
                .map(drop)
                .map_err(|error| error.message)
        })
        .unwrap()
        .join()
        .expect("the parser must return")
}

fn repeat(text: &str, count: usize) -> String {
    text.repeat(count)
}

#[test]
fn deep_sources_are_refused() {
    for (source, says) in [
        (
            format!("x = {}1{};", repeat("(", 200_000), repeat(")", 200_000)),
            "brackets",
        ),
        (
            format!("x = {}1{};", repeat("[", 200_000), repeat("]", 200_000)),
            "brackets",
        ),
        (
            format!("x = {}1{};", repeat("{", 20), repeat("}", 20)),
            "cells and anonymous",
        ),
        (
            format!("x = {}1{};", repeat("f(", 200_000), repeat(")", 200_000)),
            "brackets",
        ),
        (format!("x = {}1;", repeat("-", 200_000)), "operators"),
        (format!("x = {}1;", repeat("~", 200_000)), "operators"),
        (format!("x = {}1;", repeat("1+", 200_000)), "operators"),
        (format!("x = {}1;", repeat("2^", 200_000)), "operators"),
        (format!("x = a{};", repeat(".b", 200_000)), "operators"),
        (format!("x = a{};", repeat(".'", 200_000)), "operators"),
        (
            format!("x = {}1;", repeat("@() ", 200_000)),
            "cells and anonymous",
        ),
        (
            format!(
                "{}x = 1;\n{}",
                repeat("if 1\n", 2_000),
                repeat("end\n", 2_000)
            ),
            "blocks",
        ),
        (
            format!(
                "{}x = 1;\n{}",
                repeat("for i = 1\n", 2_000),
                repeat("end\n", 2_000)
            ),
            "blocks",
        ),
        (
            format!("x = {}1{};", repeat("@() f(", 20), repeat(")", 20)),
            "cells and anonymous",
        ),
        (format!("x = '{}';", repeat("a", 2 << 20)), "longer than"),
        (repeat("function f\n", 5_000), "functions"),
        // Long chains inside brackets inside long chains.
        (
            {
                let chain = repeat("1+", 100);
                (0..90).fold("1".to_owned(), |inner, _| format!("{chain}({inner})"))
            },
            "operators",
        ),
    ] {
        let shown: String = source.chars().take(12).collect();
        let error = parse(source).expect_err(&shown);
        assert!(error.contains(says), "{shown}: {error}");
    }
}

#[test]
fn long_sources_that_are_not_deep_parse() {
    for source in [
        format!("x = [{}];", repeat("1 -2 ", 50_000)),
        format!("x = [{}];", repeat("1-2, ", 50_000)),
        format!("x = [{}];", repeat("a' b.c d(1) ", 20_000)),
        format!("x = [{}];", repeat("1.5e-3 -2\n", 50_000)),
        format!("x = {{{}}};", repeat("'a', -1;\n", 50_000)),
        repeat("if a.b(1), x = y(end); end\n", 20_000),
        repeat("function f\nif 1, end\nend\n", 490),
        format!("x = {{{}}};", repeat("@(x) x, ", 5_000)),
        format!("x = {{{}}};", repeat("@(x) x + 1 ", 5_000)),
        repeat("f = @() 1;\n", 5_000),
        format!("x = {}1;", repeat("@() ", 8)),
        format!("x = {}1;", repeat("-", 190)),
        format!("x = {}1;", repeat("2^", 190)),
        format!("x = {}1;", repeat("-a.^2 + ", 300)),
        format!(
            "x = {}{}1{};",
            repeat("2^", 100),
            repeat("f(", 95),
            repeat(")", 95)
        ),
        format!("x = {}1;", repeat("1+", 990)),
        format!("x = {}1{};", repeat("(", 95), repeat(")", 95)),
        format!("{}x = 1;\n{}", repeat("if 1\n", 95), repeat("end\n", 95)),
    ] {
        let shown: String = source.chars().take(24).collect();
        assert_eq!(parse(source), Ok(()), "{shown}");
    }
}
