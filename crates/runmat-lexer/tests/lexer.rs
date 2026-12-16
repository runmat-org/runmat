use runmat_lexer::{tokenize, tokenize_detailed, Token};

#[test]
fn keywords() {
    let src = "function if else elseif for parfor spmd while break continue return end";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Function,
            Token::If,
            Token::Else,
            Token::ElseIf,
            Token::For,
            Token::ParFor,
            Token::Spmd,
            Token::While,
            Token::Break,
            Token::Continue,
            Token::Return,
            Token::End,
        ]
    );
}

#[test]
fn identifiers_and_numbers() {
    let src = "foo bar123 42 3.14";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![Token::Ident, Token::Ident, Token::Integer, Token::Float]
    );
}

#[test]
fn string_literal() {
    let src = "'hello world'";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Str]);
}

#[test]
fn operators() {
    let src = "+ - * / \\ ^ .* ./ .\\ .^ && || & | ~ == ~= <= >= < > = . ; , : ( ) [ ] { } ...";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Plus,
            Token::Minus,
            Token::Star,
            Token::Slash,
            Token::Backslash,
            Token::Caret,
            Token::DotStar,
            Token::DotSlash,
            Token::DotBackslash,
            Token::DotCaret,
            Token::AndAnd,
            Token::OrOr,
            Token::And,
            Token::Or,
            Token::Tilde,
            Token::Equal,
            Token::NotEqual,
            Token::LessEqual,
            Token::GreaterEqual,
            Token::Less,
            Token::Greater,
            Token::Assign,
            Token::Dot,
            Token::Semicolon,
            Token::Comma,
            Token::Colon,
            Token::LParen,
            Token::RParen,
            Token::LBracket,
            Token::RBracket,
            Token::LBrace,
            Token::RBrace,
            Token::Ellipsis,
        ]
    );
}

#[test]
fn comments_and_whitespace() {
    let src = "foo % comment\n+";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Ident, Token::Plus]);
}

#[test]
fn uppercase_keywords_are_identifiers() {
    let src = "IF ELSE";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Ident, Token::Ident]);
}

#[test]
fn unknown_character_yields_error() {
    let src = "$";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Error]);
}

#[test]
fn unterminated_string_produces_error() {
    let src = "'oops";
    let tokens = tokenize(src);
    // println!("unterminated tokens: {:?}", tokens);
    assert!(tokens.contains(&Token::Error));
}

#[test]
fn whitespace_variations_are_ignored() {
    let src = "  foo\t\n\r  +\t  bar  ";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Ident, Token::Plus, Token::Ident]);
}

#[test]
fn percent_in_string_is_not_comment() {
    let src = "'100% legit' + 1";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Str, Token::Plus, Token::Integer]);
}

#[test]
fn comments_until_end_of_line() {
    let src = "foo % comment here\n+ bar % another\n- baz";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Ident,
            Token::Plus,
            Token::Ident,
            Token::Minus,
            Token::Ident
        ]
    );
}

#[test]
fn ellipsis_line_continuation() {
    let src = "1 + ...\n  2";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![Token::Integer, Token::Plus, Token::Ellipsis, Token::Integer]
    );
}

#[test]
fn ellipsis_inside_string_is_string() {
    let src = "'...'";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Str]);
}

#[test]
fn two_dots_are_two_dots_not_ellipsis() {
    let src = "1..3";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Float, Token::Dot, Token::Integer]);
}

#[test]
fn adjacent_numeric_dot_operators_keep_their_own_spans() {
    for (source, operator) in [
        ("1./2", Token::DotSlash),
        ("2.^3", Token::DotCaret),
        ("1.*2", Token::DotStar),
        ("1.\\2", Token::DotBackslash),
    ] {
        let tokens = tokenize_detailed(source);
        assert_eq!(tokens.len(), 3, "{source}");
        assert_eq!(
            (
                tokens[0].token.clone(),
                tokens[0].lexeme.as_str(),
                tokens[0].start,
                tokens[0].end
            ),
            (Token::Integer, &source[..1], 0, 1),
            "{source}"
        );
        assert_eq!(
            (tokens[1].token.clone(), tokens[1].start, tokens[1].end),
            (operator, 1, 3),
            "{source}"
        );
        assert_eq!(
            (tokens[2].token.clone(), tokens[2].start, tokens[2].end),
            (Token::Integer, 3, 4),
            "{source}"
        );
    }
    assert_eq!(
        tokenize("1.'"),
        vec![Token::Integer, Token::Dot, Token::Transpose]
    );
    assert_eq!(
        tokenize("1...\n2"),
        vec![Token::Integer, Token::Ellipsis, Token::Integer]
    );
}

#[test]
fn trailing_decimal_and_exponent_forms_remain_float_literals() {
    for (source, lexeme) in [
        ("1.", "1."),
        ("1.e3", "1.e3"),
        ("1.d3", "1.e3"),
        ("1.5d-2", "1.5e-2"),
        ("1_0.", "10."),
        (".25", ".25"),
    ] {
        let tokens = tokenize_detailed(source);
        assert_eq!(tokens.len(), 1, "{source}");
        assert_eq!(tokens[0].token, Token::Float, "{source}");
        assert_eq!(tokens[0].lexeme, lexeme, "{source}");
        assert_eq!(
            (tokens[0].start, tokens[0].end),
            (0, source.len()),
            "{source}"
        );
    }
    for (source, following) in [
        ("1.:3", Token::Colon),
        ("1.<2", Token::Less),
        ("1.==2", Token::Equal),
        ("1.~=2", Token::NotEqual),
        ("1.&2", Token::And),
        ("1.|2", Token::Or),
    ] {
        let tokens = tokenize_detailed(source);
        assert_eq!(tokens[0].token, Token::Float, "{source}");
        assert_eq!(tokens[0].lexeme, "1.", "{source}");
        assert_eq!(tokens[1].token, following, "{source}");
    }
}

#[test]
fn leading_dot_literals_tokenize_as_floats() {
    let src = ".1 .25e-2";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Float, Token::Float]);
}

#[test]
fn leading_dot_imaginary_literals_tokenize_as_float_plus_ident() {
    let src = ".1i .5e-2j";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![Token::Float, Token::Ident, Token::Float, Token::Ident]
    );
}

#[test]
fn leading_dot_range_step_tokenizes_as_float() {
    let src = "0:.1:10";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Integer,
            Token::Colon,
            Token::Float,
            Token::Colon,
            Token::Integer,
        ]
    );
}

#[test]
fn leading_dot_float_does_not_break_property_access() {
    let src = "obj.field";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Ident, Token::Dot, Token::Ident]);
}

#[test]
fn unknown_character_mixed_with_idents() {
    let src = "a!b";
    let tokens = tokenize(src);
    assert_eq!(tokens, vec![Token::Ident, Token::Error, Token::Ident]);
}

#[test]
fn numeric_exponent_forms() {
    // Integer with exponent and float with exponent
    let src = "1e3 2.0e-2 3E+5 4.5E2";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![Token::Float, Token::Float, Token::Float, Token::Float]
    );
}

#[test]
fn indexing_parentheses_and_braces() {
    let src = "A(1,2) A{3} A{1, 2}(3)";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Ident,
            Token::LParen,
            Token::Integer,
            Token::Comma,
            Token::Integer,
            Token::RParen,
            Token::Ident,
            Token::LBrace,
            Token::Integer,
            Token::RBrace,
            Token::Ident,
            Token::LBrace,
            Token::Integer,
            Token::Comma,
            Token::Integer,
            Token::RBrace,
            Token::LParen,
            Token::Integer,
            Token::RParen,
        ]
    );
}

#[test]
fn matrix_literal_tokens() {
    let src = "[1, 2; 3, 4]";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::LBracket,
            Token::Integer,
            Token::Comma,
            Token::Integer,
            Token::Semicolon,
            Token::Integer,
            Token::Comma,
            Token::Integer,
            Token::RBracket,
        ]
    );
}

#[test]
fn transpose_vs_string_disambiguation() {
    // An adjacent apostrophe transposes a string scalar. After a separator
    // the same character starts a character vector.
    assert_eq!(
        tokenize(r#""abc"'; 'text'"#),
        vec![Token::Str, Token::Transpose, Token::Semicolon, Token::Str]
    );
}

#[test]
fn fprintf_with_string_then_transpose_usage() {
    let src = "fprintf('done'); B = A'";
    let tokens = tokenize(src);
    assert_eq!(
        tokens,
        vec![
            Token::Ident,
            Token::LParen,
            Token::Str,
            Token::RParen,
            Token::Semicolon,
            Token::Ident,
            Token::Assign,
            Token::Ident,
            Token::Transpose,
        ]
    );
}

#[test]
fn unterminated_string_in_assignment_produces_error() {
    let src = "A = 'oops";
    let tokens = tokenize(src);
    // println!("unterminated assignment tokens: {:?}", tokens);
    assert!(tokens.contains(&Token::Error));
}

#[test]
fn empty_and_whitespace_only_inputs_produce_no_tokens() {
    let tokens = tokenize("");
    assert!(tokens.is_empty());
    let tokens_ws = tokenize("   \t\n\r  ");
    assert!(tokens_ws.is_empty());
}
