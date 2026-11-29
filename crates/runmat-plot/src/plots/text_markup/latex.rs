//! Interpreter 'latex': LaTeX text and math mode rewritten into the TeX
//! markup dialect, then parsed by the TeX parser.
//!
//! Text mode prints characters as written, except the LaTeX text commands
//! (`\textbf`, `\textit`, `\emph`, `\textrm`, `\text`) and escapes (`\%`,
//! `\&`, `\#`, `\$`, `\_`, `\{`, `\}`). Math mode (`$...$`, `$$...$$`,
//! `\(...\)`, `\[...\]`) sets letters in italics, takes `^` and `_` scripts,
//! the TeX symbol names, `\frac`, `\sqrt`, `\mathrm`, `\mathbf`, `\mathit`,
//! `\operatorname`, function names such as `\sin` upright, `\left`/`\right`
//! delimiters and the spacing commands. `\\` breaks the line.

/// Deepest nesting of command arguments rewritten; deeper text is kept.
const MAX_DEPTH: usize = 32;

/// Upright function names in math mode.
const FUNCTIONS: &[&str] = &[
    "sin", "cos", "tan", "cot", "sec", "csc", "arcsin", "arccos", "arctan", "sinh", "cosh", "tanh",
    "coth", "log", "ln", "lg", "exp", "max", "min", "sup", "inf", "lim", "det", "dim", "ker",
    "deg", "gcd", "arg", "Pr",
];

/// Symbols LaTeX names that the TeX table spells differently or lacks.
fn latex_symbol(name: &str) -> Option<&'static str> {
    Some(match name {
        "le" => "≤",
        "ge" => "≥",
        "ne" => "≠",
        "to" => "→",
        "gets" => "←",
        "mapsto" => "↦",
        "cdots" => "⋯",
        "dots" | "ldots" => "…",
        "vdots" => "⋮",
        "sum" => "∑",
        "prod" => "∏",
        "iint" => "∬",
        "oint" => "∮",
        "hbar" => "ℏ",
        "ell" => "ℓ",
        "emptyset" | "varnothing" => "∅",
        "setminus" => "∖",
        "mp" => "∓",
        "star" => "⋆",
        "varepsilon" => "ε",
        "varphi" => "φ",
        "varrho" => "ϱ",
        "ll" => "≪",
        "gg" => "≫",
        "simeq" => "≃",
        "iff" => "⟺",
        "implies" => "⟹",
        "lbrace" => "{",
        "rbrace" => "}",
        "|" => "‖",
        _ => return None,
    })
}

struct Rewriter<'a> {
    chars: &'a [char],
    at: usize,
    out: String,
    /// Emit fractions and roots as structure marks ([`super::math`]) for
    /// the stacked layout, not in their linear form.
    structured: bool,
    /// Whether a structure mark was emitted.
    marked: bool,
}

/// Rewrite LaTeX into the TeX markup dialect.
pub(super) fn to_tex(text: &str) -> String {
    rewrite(text, false).0
}

/// Rewrite LaTeX into the TeX markup dialect with fractions and roots as
/// structure marks; `None` when the text has neither.
pub(super) fn to_structured_tex(text: &str) -> Option<String> {
    let (out, marked) = rewrite(text, true);
    marked.then_some(out)
}

fn rewrite(text: &str, structured: bool) -> (String, bool) {
    // Typed structure-mark characters print as the replacement character.
    let chars: Vec<char> = text
        .chars()
        .map(|ch| {
            if super::math::is_mark(ch) {
                '\u{fffd}'
            } else {
                ch
            }
        })
        .collect();
    let mut rewriter = Rewriter {
        chars: &chars,
        at: 0,
        out: String::with_capacity(text.len()),
        structured,
        marked: false,
    };
    rewriter.text_until(None, 0);
    (rewriter.out, rewriter.marked)
}

impl Rewriter<'_> {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn starts_with(&self, pattern: &str) -> bool {
        pattern
            .chars()
            .enumerate()
            .all(|(offset, ch)| self.chars.get(self.at + offset) == Some(&ch))
    }

    /// A character the TeX parser would interpret, escaped.
    fn literal(&mut self, ch: char) {
        if matches!(ch, '\\' | '{' | '}' | '^' | '_') {
            self.out.push('\\');
        }
        self.out.push(ch);
    }

    /// The command name after a `\` at the cursor; the cursor moves past it.
    fn command_name(&mut self) -> String {
        self.at += 1;
        let start = self.at;
        match self.peek() {
            Some(ch) if ch.is_ascii_alphabetic() => {
                while self.peek().is_some_and(|ch| ch.is_ascii_alphabetic()) {
                    self.at += 1;
                }
            }
            Some(_) => self.at += 1,
            None => {}
        }
        self.chars[start..self.at].iter().collect()
    }

    fn skip_spaces(&mut self) {
        while self.peek() == Some(' ') {
            self.at += 1;
        }
    }

    /// The end of the balanced `{...}` group opening at the cursor.
    fn group_end(&self) -> Option<usize> {
        if self.peek() != Some('{') {
            return None;
        }
        let mut depth = 0usize;
        let mut index = self.at;
        while let Some(&ch) = self.chars.get(index) {
            match ch {
                '\\' => index += 1,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(index);
                    }
                }
                _ => {}
            }
            index += 1;
        }
        None
    }

    /// Rewrite one argument (a `{}` group or a single character) in text or
    /// math mode into its own string.
    fn argument(&mut self, math: bool, depth: usize) -> String {
        self.skip_spaces();
        let saved = std::mem::take(&mut self.out);
        match self.group_end() {
            Some(end) if depth < MAX_DEPTH => {
                self.at += 1;
                if math {
                    self.math_until(Some(end), depth + 1);
                } else {
                    self.text_until(Some(end), depth + 1);
                }
                self.at = end + 1;
            }
            _ => match self.peek() {
                Some('\\') => {
                    let name = self.command_name();
                    if math {
                        self.math_command(&name, depth + 1);
                    } else {
                        self.text_command(&name, depth + 1);
                    }
                }
                Some(ch) => {
                    self.at += 1;
                    if math {
                        self.math_char(ch);
                    } else {
                        self.literal(ch);
                    }
                }
                None => {}
            },
        }
        std::mem::replace(&mut self.out, saved)
    }

    /// An optional `[...]` argument at the cursor, as raw text.
    fn optional(&mut self) -> Option<String> {
        if self.peek() != Some('[') {
            return None;
        }
        let close = (self.at..self.chars.len()).find(|&index| self.chars[index] == ']')?;
        let inner = self.chars[self.at + 1..close].iter().collect();
        self.at = close + 1;
        Some(inner)
    }

    fn text_until(&mut self, end: Option<usize>, depth: usize) {
        while let Some(ch) = self.peek() {
            if Some(self.at) == end {
                return;
            }
            if self.starts_with("$$") {
                self.at += 2;
                self.math_delimited("$$", depth);
            } else if ch == '$' {
                self.at += 1;
                self.math_delimited("$", depth);
            } else if self.starts_with("\\(") {
                self.at += 2;
                self.math_delimited("\\)", depth);
            } else if self.starts_with("\\[") {
                self.at += 2;
                self.math_delimited("\\]", depth);
            } else if ch == '\\' {
                let name = self.command_name();
                self.text_command(&name, depth);
            } else if ch == '{' && depth < MAX_DEPTH {
                let argument = self.argument(false, depth);
                self.out.push_str(&argument);
            } else if ch == '~' {
                self.at += 1;
                self.out.push('\u{a0}');
            } else {
                self.at += 1;
                self.literal(ch);
            }
        }
    }

    fn text_command(&mut self, name: &str, depth: usize) {
        let styled = |rewriter: &mut Self, switch: &str| {
            let argument = rewriter.argument(false, depth);
            rewriter.out.push('{');
            rewriter.out.push_str(switch);
            rewriter.out.push_str(&argument);
            rewriter.out.push('}');
        };
        match name {
            "textbf" => styled(self, "\\bf "),
            "textit" | "emph" | "textsl" => styled(self, "\\it "),
            "textrm" | "text" | "textnormal" | "texttt" | "textsf" => styled(self, "\\rm "),
            "\\" => self.out.push('\n'),
            "%" | "&" | "#" | "$" | "_" | "{" | "}" | " " => {
                let ch = name.chars().next().unwrap_or(' ');
                self.literal(ch);
            }
            _ => self.symbol_or_literal(name),
        }
    }

    fn symbol_or_literal(&mut self, name: &str) {
        if let Some(symbol) = latex_symbol(name) {
            self.out.push_str(symbol);
        } else if super::tex_symbol(name).is_some() {
            self.out.push('\\');
            self.out.push_str(name);
            // Keep a following letter from joining the command name.
            if self.peek().is_some_and(|ch| ch.is_ascii_alphabetic()) {
                self.out.push_str("{}");
            }
        } else {
            self.literal('\\');
            for ch in name.chars() {
                self.literal(ch);
            }
        }
    }

    /// Math until the closing delimiter (an unclosed `$` prints as typed).
    fn math_delimited(&mut self, close: &str, depth: usize) {
        let pattern: Vec<char> = close.chars().collect();
        let mut index = self.at;
        let mut end = None;
        while index < self.chars.len() {
            if self.chars[index] == '\\' && !close.starts_with('\\') {
                index += 2;
                continue;
            }
            if self.chars[index..].starts_with(&pattern) {
                end = Some(index);
                break;
            }
            index += 1;
        }
        match end {
            Some(end) => {
                self.math_until(Some(end), depth);
                self.at = end + pattern.len();
            }
            None => {
                for ch in close.chars() {
                    self.literal(ch);
                }
            }
        }
    }

    fn math_char(&mut self, ch: char) {
        if ch.is_ascii_alphabetic() {
            self.out.push_str("{\\it ");
            self.out.push(ch);
            self.out.push('}');
        } else if ch == '\'' {
            self.out.push('′');
        } else if ch != ' ' {
            self.out.push(ch);
        }
    }

    fn math_until(&mut self, end: Option<usize>, depth: usize) {
        while let Some(ch) = self.peek() {
            if Some(self.at) == end {
                return;
            }
            match ch {
                '\\' => {
                    let name = self.command_name();
                    self.math_command(&name, depth);
                }
                '^' | '_' => {
                    self.at += 1;
                    let argument = self.argument(true, depth);
                    self.out.push(ch);
                    self.out.push('{');
                    self.out.push_str(&argument);
                    self.out.push('}');
                }
                '{' if depth < MAX_DEPTH => {
                    let argument = self.argument(true, depth);
                    self.out.push('{');
                    self.out.push_str(&argument);
                    self.out.push('}');
                }
                '}' => {
                    self.at += 1;
                }
                _ => {
                    self.at += 1;
                    self.math_char(ch);
                }
            }
        }
    }

    fn math_command(&mut self, name: &str, depth: usize) {
        // A fraction part or radicand longer than one character is set in
        // parentheses, as the linear form of the expression reads.
        let wrap = |text: String| {
            if super::parse_tex(&text).plain_text().chars().count() > 1 {
                format!("({text})")
            } else {
                text
            }
        };
        match name {
            "frac" | "dfrac" | "tfrac" if self.structured => {
                let numerator = self.argument(true, depth);
                let denominator = self.argument(true, depth);
                self.marked = true;
                self.out.push(super::math::FRACTION_OPEN);
                self.out.push('{');
                self.out.push_str(&numerator);
                self.out.push('}');
                self.out.push(super::math::FRACTION_BAR);
                self.out.push('{');
                self.out.push_str(&denominator);
                self.out.push('}');
                self.out.push(super::math::FRACTION_CLOSE);
            }
            "sqrt" if self.structured => {
                let index = self.optional();
                let radicand = self.argument(true, depth);
                self.marked = true;
                self.out.push(super::math::ROOT_OPEN);
                if let Some(index) = index {
                    self.out.push('{');
                    for ch in index.chars() {
                        self.literal(ch);
                    }
                    self.out.push('}');
                }
                self.out.push(super::math::ROOT_RADICAND);
                self.out.push('{');
                self.out.push_str(&radicand);
                self.out.push('}');
                self.out.push(super::math::ROOT_CLOSE);
            }
            "frac" | "dfrac" | "tfrac" => {
                let numerator = self.argument(true, depth);
                let denominator = self.argument(true, depth);
                self.out.push_str(&wrap(numerator));
                self.out.push('/');
                self.out.push_str(&wrap(denominator));
            }
            "sqrt" => {
                let index = self.optional();
                let radicand = self.argument(true, depth);
                if let Some(index) = index {
                    self.out.push_str("^{");
                    for ch in index.chars() {
                        self.literal(ch);
                    }
                    self.out.push('}');
                }
                self.out.push('√');
                self.out.push_str(&wrap(radicand));
            }
            "mathrm" | "text" | "operatorname" | "textrm" | "mbox" => {
                let argument = self.argument(false, depth);
                self.out.push_str("{\\rm ");
                self.out.push_str(&argument);
                self.out.push('}');
            }
            "mathbf" | "textbf" | "boldsymbol" => {
                let argument = self.argument(name == "boldsymbol", depth);
                self.out.push_str("{\\bf ");
                self.out.push_str(&argument);
                self.out.push('}');
            }
            "mathit" | "textit" => {
                let argument = self.argument(false, depth);
                self.out.push_str("{\\it ");
                self.out.push_str(&argument);
                self.out.push('}');
            }
            "left" | "right" | "big" | "Big" | "bigg" | "Bigg" => {
                self.skip_spaces();
                if self.peek() == Some('.') {
                    self.at += 1;
                }
            }
            "," | ":" | ";" | " " => self.out.push(' '),
            "quad" => self.out.push_str("  "),
            "qquad" => self.out.push_str("    "),
            "!" => {}
            "\\" => self.out.push('\n'),
            "{" | "}" | "%" | "&" | "#" | "$" | "_" => {
                let ch = name.chars().next().unwrap_or(' ');
                self.literal(ch);
            }
            _ if FUNCTIONS.contains(&name) => {
                self.out.push_str("{\\rm ");
                self.out.push_str(name);
                self.out.push('}');
            }
            _ => self.symbol_or_literal(name),
        }
    }
}
