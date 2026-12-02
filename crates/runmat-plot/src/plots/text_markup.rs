//! Text markup shared by plot text (titles, labels, `text`, legends, tick
//! labels) and `uilabel`: the R2026a `Interpreter` property.
//!
//! [`MarkupText::parse`] turns a string and its interpreter into styled runs.
//! The runs are plain data; `gui::text_markup` lays them out and paints
//! them. The TeX subset follows the R2026a Text Properties page
//! ("Interpreter — Text interpreter", TeX markup table):
//!
//! - `^` and `_` raise or lower the next character, or a `{...}` group
//!   (groups nest).
//! - `\bf`, `\it`, `\sl` and `\rm` set the weight and angle until the end of
//!   the enclosing group; the space that ends the name is not printed.
//! - `\fontname{name}`, `\fontsize{points}`, `\color{name}` and
//!   `\color[rgb]{r g b}` change the font and color until the end of the
//!   enclosing group.
//! - The documented Greek letters and symbols (`\alpha`, `\leq`, `\infty`,
//!   ...) map to Unicode characters.
//! - `\\`, `\{`, `\}`, `\_` and `\^` print the escaped character.
//!
//! TeX markup never fails: an unknown command, an unmatched brace or a
//! modifier with no argument prints as typed, as MATLAB does.

/// The R2026a text `Interpreter` values.
#[path = "text_markup/html.rs"]
mod html;
#[path = "text_markup/latex.rs"]
mod latex;
#[path = "text_markup/math.rs"]
mod math;
pub use math::{MathLayout, MathNode};

#[derive(
    Clone, Copy, Debug, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "lowercase")]
pub enum TextInterpreter {
    /// Plot text default.
    #[default]
    Tex,
    Latex,
    /// `uilabel` only.
    Html,
    /// Paint the string exactly as written.
    None,
}

impl TextInterpreter {
    /// Parse a stored property value ('tex', 'latex', 'html', 'none').
    /// Case-insensitive; an unknown name reads as `None`.
    pub fn parse(value: &str) -> Option<Self> {
        match value.to_ascii_lowercase().as_str() {
            "tex" => Some(Self::Tex),
            "latex" => Some(Self::Latex),
            "html" => Some(Self::Html),
            "none" => Some(Self::None),
            _ => None,
        }
    }

    /// The interpreter of plot text whose `Interpreter` property holds
    /// `value`; plot text without one uses the MATLAB default, TeX.
    pub fn for_plot_text(value: Option<&str>) -> Self {
        value.and_then(Self::parse).unwrap_or(Self::Tex)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tex => "tex",
            Self::Latex => "latex",
            Self::Html => "html",
            Self::None => "none",
        }
    }
}

/// Font weight of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarkupWeight {
    /// The weight of the text object (its FontWeight).
    #[default]
    Inherit,
    Bold,
    Normal,
}

/// Font angle of a run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MarkupAngle {
    /// The angle of the text object (its FontAngle).
    #[default]
    Inherit,
    Italic,
    Normal,
}

/// Style of one run. Fields left at their defaults take the text object's
/// own FontName, FontSize, FontWeight, FontAngle and Color.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkupStyle {
    pub weight: MarkupWeight,
    pub angle: MarkupAngle,
    pub font_name: Option<String>,
    /// `\fontsize{n}`: points, before any script scaling.
    pub font_size: Option<f32>,
    /// sRGB in 0..=1.
    pub color: Option<[f32; 3]>,
    /// Superscript (> 0) or subscript (< 0) nesting level.
    pub script: i8,
    pub underline: bool,
    /// HTML `<a href>`: painted as a link.
    pub link: Option<String>,
}

/// A run of characters with one style. A `'\n'` in `text` breaks the line.
#[derive(Clone, Debug, PartialEq)]
pub struct MarkupRun {
    pub text: String,
    pub style: MarkupStyle,
}

/// Styled runs of one text string.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct MarkupText {
    pub runs: Vec<MarkupRun>,
    /// LaTeX with `\frac` or `\sqrt`: the stacked layout. `runs` then hold
    /// the linear reading (`a/b`, `√x`).
    pub math: Option<std::sync::Arc<MathLayout>>,
}

/// Most runs a parsed string keeps; the rest of the string stays in the last
/// run's style. Bounds layout work for adversarial markup.
pub const MAX_MARKUP_RUNS: usize = 1_024;
/// Deepest `{` group nesting interpreted; deeper braces print as typed.
const MAX_GROUP_DEPTH: usize = 32;
/// Deepest script nesting; deeper scripts keep the last level.
const MAX_SCRIPT_LEVEL: i8 = 4;

impl MarkupText {
    /// Plain text in one run.
    pub fn plain(text: &str) -> Self {
        Self {
            runs: vec![MarkupRun {
                text: text.to_owned(),
                style: MarkupStyle::default(),
            }],
            math: None,
        }
    }

    /// Parse `text` under `interpreter`. LaTeX fractions and roots also get
    /// the stacked [`MathLayout`]; the runs keep their linear reading.
    pub fn parse(text: &str, interpreter: TextInterpreter) -> Self {
        match interpreter {
            TextInterpreter::Tex => parse_tex(text),
            TextInterpreter::Latex => {
                let mut markup = parse_tex(&latex::to_tex(text));
                markup.math = latex::to_structured_tex(text).map(|structured| {
                    std::sync::Arc::new(MathLayout::from_runs(&parse_tex(&structured).runs))
                });
                markup
            }
            TextInterpreter::Html => html::parse(text),
            TextInterpreter::None => Self::plain(text),
        }
    }

    /// The characters the runs paint, without markup.
    pub fn plain_text(&self) -> String {
        self.runs.iter().map(|run| run.text.as_str()).collect()
    }

    /// Whether every run has the default style, so the text paints as one
    /// plain string.
    pub fn is_plain(&self) -> bool {
        self.runs
            .iter()
            .all(|run| run.style == MarkupStyle::default())
    }

    pub(crate) fn push(&mut self, text: &str, style: &MarkupStyle) {
        if text.is_empty() {
            return;
        }
        let full = self.runs.len() >= MAX_MARKUP_RUNS;
        if let Some(last) = self.runs.last_mut() {
            if last.style == *style || full {
                last.text.push_str(text);
                return;
            }
        }
        self.runs.push(MarkupRun {
            text: text.to_owned(),
            style: style.clone(),
        });
    }
}

/// The R2026a TeX character sequences (Text Properties, "Interpreter"
/// table), mapped to Unicode.
pub fn tex_symbol(name: &str) -> Option<char> {
    Some(match name {
        "alpha" => 'α',
        "beta" => 'β',
        "gamma" => 'γ',
        "delta" => 'δ',
        "epsilon" => 'ϵ',
        "zeta" => 'ζ',
        "eta" => 'η',
        "theta" => 'θ',
        "vartheta" => 'ϑ',
        "iota" => 'ι',
        "kappa" => 'κ',
        "lambda" => 'λ',
        "mu" => 'µ',
        "nu" => 'ν',
        "xi" => 'ξ',
        "pi" => 'π',
        "rho" => 'ρ',
        "sigma" => 'σ',
        "varsigma" => 'ς',
        "tau" => 'τ',
        "upsilon" => 'υ',
        "phi" => 'φ',
        "chi" => 'χ',
        "psi" => 'ψ',
        "omega" => 'ω',
        "Gamma" => 'Γ',
        "Delta" => 'Δ',
        "Theta" => 'Θ',
        "Lambda" => 'Λ',
        "Xi" => 'Ξ',
        "Pi" => 'Π',
        "Sigma" => 'Σ',
        "Upsilon" => 'ϒ',
        "Phi" => 'Φ',
        "Psi" => 'Ψ',
        "Omega" => 'Ω',
        "varpi" => 'ϖ',
        "o" => 'ο',
        "sim" => '∼',
        "leq" => '≤',
        "infty" => '∞',
        "clubsuit" => '♣',
        "diamondsuit" => '♦',
        "heartsuit" => '♥',
        "spadesuit" => '♠',
        "leftrightarrow" => '↔',
        "leftarrow" => '←',
        "Leftarrow" => '⇐',
        "uparrow" => '↑',
        "rightarrow" => '→',
        "Rightarrow" => '⇒',
        "downarrow" => '↓',
        "circ" => 'º',
        "pm" => '±',
        "geq" => '≥',
        "propto" => '∝',
        "partial" => '∂',
        "bullet" => '•',
        "div" => '÷',
        "neq" => '≠',
        "equiv" => '≡',
        "approx" => '≈',
        "aleph" => 'ℵ',
        "Im" => 'ℑ',
        "Re" => 'ℜ',
        "wp" => '℘',
        "otimes" => '⊗',
        "oplus" => '⊕',
        "oslash" => '∅',
        "cap" => '∩',
        "cup" => '∪',
        "supseteq" => '⊇',
        "supset" => '⊃',
        "subseteq" => '⊆',
        "subset" => '⊂',
        "int" => '∫',
        "in" => '∈',
        "angle" => '∠',
        "nabla" => '∇',
        "forall" => '∀',
        "exists" => '∃',
        "ni" => '∍',
        "cong" => '≅',
        "rfloor" => '⌋',
        "lfloor" => '⌊',
        "rceil" => '⌉',
        "lceil" => '⌈',
        "neg" => '¬',
        "cdot" => '·',
        "times" => '×',
        "surd" => '√',
        "ldots" => '…',
        "perp" => '⊥',
        "prime" => '′',
        "wedge" => '∧',
        "vee" => '∨',
        "0" => '∅',
        "rangle" => '⟩',
        "langle" => '⟨',
        "mid" => '|',
        "copyright" => '©',
        "ast" => '∗',
        _ => return None,
    })
}

/// Every TeX symbol name, for glyph coverage checks.
pub const TEX_SYMBOL_NAMES: &[&str] = &[
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "eta",
    "theta",
    "vartheta",
    "iota",
    "kappa",
    "lambda",
    "mu",
    "nu",
    "xi",
    "pi",
    "rho",
    "sigma",
    "varsigma",
    "tau",
    "upsilon",
    "phi",
    "chi",
    "psi",
    "omega",
    "Gamma",
    "Delta",
    "Theta",
    "Lambda",
    "Xi",
    "Pi",
    "Sigma",
    "Upsilon",
    "Phi",
    "Psi",
    "Omega",
    "varpi",
    "o",
    "sim",
    "leq",
    "infty",
    "clubsuit",
    "diamondsuit",
    "heartsuit",
    "spadesuit",
    "leftrightarrow",
    "leftarrow",
    "Leftarrow",
    "uparrow",
    "rightarrow",
    "Rightarrow",
    "downarrow",
    "circ",
    "pm",
    "geq",
    "propto",
    "partial",
    "bullet",
    "div",
    "neq",
    "equiv",
    "approx",
    "aleph",
    "Im",
    "Re",
    "wp",
    "otimes",
    "oplus",
    "oslash",
    "cap",
    "cup",
    "supseteq",
    "supset",
    "subseteq",
    "subset",
    "int",
    "in",
    "angle",
    "nabla",
    "forall",
    "exists",
    "ni",
    "cong",
    "rfloor",
    "lfloor",
    "rceil",
    "lceil",
    "neg",
    "cdot",
    "times",
    "surd",
    "ldots",
    "perp",
    "prime",
    "wedge",
    "vee",
    "0",
    "rangle",
    "langle",
    "mid",
    "copyright",
    "ast",
];

/// The MATLAB short color names `\color{name}` accepts (R2026a TeX table:
/// red, green, yellow, magenta, blue, black, white, gray, darkGreen,
/// orange, lightBlue), plus cyan.
fn tex_color(name: &str) -> Option<[f32; 3]> {
    Some(match name {
        "red" => [1.0, 0.0, 0.0],
        "green" => [0.0, 1.0, 0.0],
        "yellow" => [1.0, 1.0, 0.0],
        "magenta" => [1.0, 0.0, 1.0],
        "cyan" => [0.0, 1.0, 1.0],
        "blue" => [0.0, 0.0, 1.0],
        "black" => [0.0, 0.0, 0.0],
        "white" => [1.0, 1.0, 1.0],
        "gray" => [0.5, 0.5, 0.5],
        "darkGreen" => [0.0, 0.5, 0.0],
        "orange" => [1.0, 0.5, 0.0],
        "lightBlue" => [0.3, 0.8, 0.9],
        _ => return None,
    })
}

struct TexParser {
    chars: Vec<char>,
    at: usize,
    out: MarkupText,
}

fn parse_tex(text: &str) -> MarkupText {
    let mut parser = TexParser {
        chars: text.chars().collect(),
        at: 0,
        out: MarkupText::default(),
    };
    let mut style = MarkupStyle::default();
    parser.sequence(&mut style, 0, false);
    if parser.out.runs.is_empty() {
        parser.out.runs.push(MarkupRun {
            text: String::new(),
            style: MarkupStyle::default(),
        });
    }
    parser.out
}

impl TexParser {
    fn peek(&self) -> Option<char> {
        self.chars.get(self.at).copied()
    }

    fn emit(&mut self, ch: char, style: &MarkupStyle) {
        let mut buffer = [0u8; 4];
        self.out.push(ch.encode_utf8(&mut buffer), style);
    }

    fn emit_str(&mut self, text: &str, style: &MarkupStyle) {
        self.out.push(text, style);
    }

    /// Parse until the end of the string, or the `}` closing this group
    /// when `in_group`. Style changes stay inside the group.
    fn sequence(&mut self, style: &mut MarkupStyle, depth: usize, in_group: bool) {
        while let Some(ch) = self.peek() {
            match ch {
                '}' if in_group => {
                    self.at += 1;
                    return;
                }
                '{' if depth < MAX_GROUP_DEPTH && self.closes(self.at) => {
                    self.at += 1;
                    let mut inner = style.clone();
                    self.sequence(&mut inner, depth + 1, true);
                }
                '^' | '_' => {
                    self.at += 1;
                    let level = if ch == '^' { 1 } else { -1 };
                    let mut inner = style.clone();
                    inner.script =
                        (style.script + level).clamp(-MAX_SCRIPT_LEVEL, MAX_SCRIPT_LEVEL);
                    match self.peek() {
                        Some('{') if depth < MAX_GROUP_DEPTH && self.closes(self.at) => {
                            self.at += 1;
                            self.sequence(&mut inner, depth + 1, true);
                        }
                        Some('\\') => self.command(&mut inner, true),
                        Some(next) if next != '}' || !in_group => {
                            self.at += 1;
                            self.emit(next, &inner);
                        }
                        // A trailing `^` or `_` prints as typed.
                        _ => self.emit(ch, style),
                    }
                }
                '\\' => self.command(style, false),
                _ => {
                    self.at += 1;
                    self.emit(ch, style);
                }
            }
        }
    }

    /// Whether the `{` at `open` has a matching `}`.
    fn closes(&self, open: usize) -> bool {
        let mut depth = 0usize;
        let mut index = open;
        while let Some(&ch) = self.chars.get(index) {
            match ch {
                '\\' => index += 1,
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        return true;
                    }
                }
                _ => {}
            }
            index += 1;
        }
        false
    }

    /// The `{...}` argument starting at the cursor, without interpreting
    /// markup inside it.
    fn braced_argument(&mut self) -> Option<String> {
        if self.peek() != Some('{') || !self.closes(self.at) {
            return None;
        }
        let start = self.at + 1;
        let end = (start..self.chars.len()).find(|&index| self.chars[index] == '}')?;
        self.at = end + 1;
        Some(self.chars[start..end].iter().collect())
    }

    /// A command at the cursor (`\`). `single` parses only one symbol, as
    /// a script argument.
    fn command(&mut self, style: &mut MarkupStyle, single: bool) {
        let start = self.at;
        self.at += 1;
        let Some(next) = self.peek() else {
            self.emit('\\', style);
            return;
        };
        if matches!(next, '\\' | '{' | '}' | '_' | '^') {
            self.at += 1;
            self.emit(next, style);
            return;
        }
        let name_start = self.at;
        if next.is_ascii_digit() {
            self.at += 1;
        } else {
            while self.peek().is_some_and(|ch| ch.is_ascii_alphabetic()) {
                self.at += 1;
            }
        }
        let name: String = self.chars[name_start..self.at].iter().collect();
        if let Some(symbol) = tex_symbol(&name) {
            self.emit(symbol, style);
            return;
        }
        let literal = |parser: &mut Self, style: &MarkupStyle| {
            let typed: String = parser.chars[start..parser.at].iter().collect();
            parser.emit_str(&typed, style);
        };
        if single {
            // A modifier is not a script argument: print it as typed.
            literal(self, style);
            return;
        }
        // A style switch takes the one space that ends its name, as in
        // `{\bf bold}`.
        let switch = |parser: &mut Self, style: &mut MarkupStyle, apply: fn(&mut MarkupStyle)| {
            apply(style);
            if parser.peek() == Some(' ') {
                parser.at += 1;
            }
        };
        match name.as_str() {
            "bf" => switch(self, style, |style| style.weight = MarkupWeight::Bold),
            "it" | "sl" => switch(self, style, |style| style.angle = MarkupAngle::Italic),
            "rm" => switch(self, style, |style| {
                style.weight = MarkupWeight::Normal;
                style.angle = MarkupAngle::Normal;
            }),
            "fontname" => match self.braced_argument() {
                Some(font) if !font.trim().is_empty() => {
                    style.font_name = Some(font.trim().to_owned())
                }
                _ => literal(self, style),
            },
            "fontsize" => match self
                .braced_argument()
                .and_then(|size| size.trim().parse::<f32>().ok())
                .filter(|size| size.is_finite() && *size > 0.0)
            {
                Some(size) => style.font_size = Some(size.min(512.0)),
                None => literal(self, style),
            },
            "color" => {
                let rgb = if self.peek() == Some('[') {
                    let close = (self.at..self.chars.len()).find(|&i| self.chars[i] == ']');
                    let model: Option<String> =
                        close.map(|close| self.chars[self.at + 1..close].iter().collect());
                    match (close, model.as_deref()) {
                        (Some(close), Some("rgb")) => {
                            self.at = close + 1;
                            self.braced_argument().and_then(|values| {
                                let parts: Vec<f32> = values
                                    .split(|c: char| c.is_whitespace() || c == ',')
                                    .filter(|part| !part.is_empty())
                                    .map(str::parse::<f32>)
                                    .collect::<Result<_, _>>()
                                    .ok()?;
                                (parts.len() == 3 && parts.iter().all(|c| (0.0..=1.0).contains(c)))
                                    .then(|| [parts[0], parts[1], parts[2]])
                            })
                        }
                        _ => None,
                    }
                } else {
                    self.braced_argument()
                        .and_then(|name| tex_color(name.trim()))
                };
                match rgb {
                    Some(rgb) => style.color = Some(rgb),
                    None => literal(self, style),
                }
            }
            _ => literal(self, style),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn runs(text: &str) -> Vec<(String, MarkupStyle)> {
        MarkupText::parse(text, TextInterpreter::Tex)
            .runs
            .into_iter()
            .map(|run| (run.text, run.style))
            .collect()
    }

    fn script(level: i8) -> MarkupStyle {
        MarkupStyle {
            script: level,
            ..MarkupStyle::default()
        }
    }

    #[test]
    fn scripts_take_one_character_or_a_group() {
        assert_eq!(
            runs("x^2 + y_{ij}^{n+1}"),
            vec![
                ("x".into(), MarkupStyle::default()),
                ("2".into(), script(1)),
                (" + y".into(), MarkupStyle::default()),
                ("ij".into(), script(-1)),
                ("n+1".into(), script(1)),
            ]
        );
        // Nested scripts.
        assert_eq!(
            runs("e^{x^2}"),
            vec![
                ("e".into(), MarkupStyle::default()),
                ("x".into(), script(1)),
                ("2".into(), script(2)),
            ]
        );
        // A symbol as the script argument.
        assert_eq!(
            runs("x^\\alpha"),
            vec![
                ("x".into(), MarkupStyle::default()),
                ("α".into(), script(1))
            ]
        );
    }

    #[test]
    fn symbols_escapes_and_unknown_commands() {
        assert_eq!(
            MarkupText::parse("\\alpha\\leq\\infty \\Omega", TextInterpreter::Tex).plain_text(),
            "α≤∞ Ω"
        );
        assert_eq!(
            MarkupText::parse("a\\_b \\{c\\} \\\\ \\^", TextInterpreter::Tex).plain_text(),
            "a_b {c} \\ ^"
        );
        assert_eq!(
            MarkupText::parse("\\unknown x", TextInterpreter::Tex).plain_text(),
            "\\unknown x"
        );
        // Unmatched braces and trailing scripts print as typed.
        assert_eq!(
            MarkupText::parse("a{b x^", TextInterpreter::Tex).plain_text(),
            "a{b x^"
        );
        for name in TEX_SYMBOL_NAMES {
            assert!(tex_symbol(name).is_some(), "{name}");
        }
    }

    #[test]
    fn modifiers_stay_inside_their_group() {
        let parsed = runs("a{\\bf b\\it c}d \\rm e");
        assert_eq!(parsed[0], ("a".into(), MarkupStyle::default()));
        assert_eq!(parsed[1].0, "b");
        assert_eq!(parsed[1].1.weight, MarkupWeight::Bold);
        assert_eq!(parsed[2].0, "c");
        assert_eq!(parsed[2].1.angle, MarkupAngle::Italic);
        assert_eq!(parsed[3], ("d ".into(), MarkupStyle::default()));
        assert_eq!(parsed[4].1.weight, MarkupWeight::Normal);
    }

    #[test]
    fn font_and_color_commands() {
        let parsed = runs("\\fontname{Courier}\\fontsize{20}\\color{red}A\\color[rgb]{0 0.5 0.5}B");
        assert_eq!(parsed[0].0, "A");
        assert_eq!(parsed[0].1.font_name.as_deref(), Some("Courier"));
        assert_eq!(parsed[0].1.font_size, Some(20.0));
        assert_eq!(parsed[0].1.color, Some([1.0, 0.0, 0.0]));
        assert_eq!(parsed[1].1.color, Some([0.0, 0.5, 0.5]));
        // A bad argument prints as typed.
        assert_eq!(
            MarkupText::parse("\\color{nope}x", TextInterpreter::Tex).plain_text(),
            "\\color{nope}x"
        );
    }

    #[test]
    fn none_paints_as_written() {
        let parsed = MarkupText::parse("x^2_\\alpha", TextInterpreter::None);
        assert!(parsed.is_plain());
        assert_eq!(parsed.plain_text(), "x^2_\\alpha");
        assert_eq!(TextInterpreter::for_plot_text(None), TextInterpreter::Tex);
        assert_eq!(
            TextInterpreter::for_plot_text(Some("None")),
            TextInterpreter::None
        );
    }

    #[test]
    fn latex_text_and_math_modes() {
        let parsed = MarkupText::parse(
            "Gain $k_p = \\frac{1}{2}x^2 + \\alpha$ 50\\%",
            TextInterpreter::Latex,
        );
        assert_eq!(parsed.plain_text(), "Gain kp=1/2x2+α 50%");
        let parsed = MarkupText::parse("$x^{2}$", TextInterpreter::Latex);
        assert_eq!(parsed.runs[0].text, "x");
        assert_eq!(parsed.runs[0].style.angle, MarkupAngle::Italic);
        assert_eq!(parsed.runs[1].text, "2");
        assert_eq!(parsed.runs[1].style.script, 1);
        // Text mode prints ^ and _ as typed; \textbf sets bold.
        let parsed = MarkupText::parse("a_b \\textbf{bold}", TextInterpreter::Latex);
        assert_eq!(parsed.plain_text(), "a_b bold");
        assert_eq!(parsed.runs.last().unwrap().style.weight, MarkupWeight::Bold);
        let parsed = MarkupText::parse(
            "$\\sqrt{x+1} \\le \\sin\\theta$ \\\\ next",
            TextInterpreter::Latex,
        );
        assert_eq!(parsed.plain_text(), "√(x+1)≤sinθ \n next");
        // An unclosed $ prints as typed.
        assert_eq!(
            MarkupText::parse("costs $5", TextInterpreter::Latex).plain_text(),
            "costs $5"
        );
    }

    #[test]
    fn latex_fractions_and_roots_get_the_stacked_layout() {
        let parsed = MarkupText::parse(
            "$\\frac{a}{b+1} + \\sqrt[3]{x^2}$ and \\\\ $\\alpha$",
            TextInterpreter::Latex,
        );
        // The runs keep the linear reading.
        assert_eq!(parsed.plain_text(), "a/(b+1)+3√(x2) and \n α");
        let math = parsed.math.as_ref().expect("stacked layout");
        assert_eq!(math.lines.len(), 2);
        let MathNode::Fraction {
            numerator,
            denominator,
            ..
        } = &math.lines[0][0]
        else {
            panic!("a fraction first: {:?}", math.lines[0]);
        };
        assert!(matches!(&numerator[..], [MathNode::Run(run)] if run.text == "a"));
        let denominator: String = denominator
            .iter()
            .map(|node| match node {
                MathNode::Run(run) => run.text.clone(),
                _ => panic!("text denominator"),
            })
            .collect();
        assert_eq!(denominator, "b+1");
        let root = math.lines[0]
            .iter()
            .find_map(|node| match node {
                MathNode::Root {
                    index, radicand, ..
                } => Some((index, radicand)),
                _ => None,
            })
            .expect("a root");
        assert!(matches!(&root.0[..], [MathNode::Run(run)] if run.text == "3"));
        assert!(root.1.iter().any(
            |node| matches!(node, MathNode::Run(run) if run.text == "2" && run.style.script == 1)
        ));
        assert_eq!(math.plain_text(), "a/b+1+3√x2 and \n α");
        // Without fractions or roots, LaTeX stays one line of runs.
        assert!(MarkupText::parse("$x^2$", TextInterpreter::Latex)
            .math
            .is_none());
        // Typed mark characters print as the replacement character.
        let typed = MarkupText::parse("$\u{e000}x$", TextInterpreter::Latex);
        assert!(typed.math.is_none());
        assert_eq!(typed.plain_text(), "\u{fffd}x");
    }

    #[test]
    fn html_tags_entities_and_white_space() {
        let parsed = MarkupText::parse(
            "<b>Bold</b>  and <i>italic</i>&nbsp;&lt;x&gt; H<sub>2</sub>O<br>line <font color=\"#ff0000\">red</font>",
            TextInterpreter::Html,
        );
        assert_eq!(
            parsed.plain_text(),
            "Bold and italic\u{a0}<x> H2O\nline red"
        );
        assert_eq!(parsed.runs[0].style.weight, MarkupWeight::Bold);
        let red = parsed.runs.last().unwrap();
        assert_eq!(red.text, "red");
        assert_eq!(red.style.color, Some([1.0, 0.0, 0.0]));
        let sub = parsed.runs.iter().find(|run| run.text == "2").unwrap();
        assert_eq!(sub.style.script, -1);
        let parsed = MarkupText::parse(
            "<p style=\"color: rgb(0,0,255); font-weight: bold\">Title</p><ul><li>one</li><li>two</li></ul><a href='https://example.com'>link</a>",
            TextInterpreter::Html,
        );
        assert_eq!(parsed.plain_text(), "Title\n• one\n• two\nlink");
        assert_eq!(parsed.runs[0].style.color, Some([0.0, 0.0, 1.0]));
        assert_eq!(
            parsed.runs.last().unwrap().style.link.as_deref(),
            Some("https://example.com")
        );
        // Multi-byte text and stray brackets never split a character.
        assert_eq!(
            MarkupText::parse("é < ü & ß", TextInterpreter::Html).plain_text(),
            "é < ü & ß"
        );
    }

    #[test]
    fn runs_are_bounded() {
        let text = "x^1".repeat(5_000);
        let parsed = MarkupText::parse(&text, TextInterpreter::Tex);
        assert!(parsed.runs.len() <= MAX_MARKUP_RUNS);
        assert_eq!(parsed.plain_text().len(), 10_000);
    }
}
