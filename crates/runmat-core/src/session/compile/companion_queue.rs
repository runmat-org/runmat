use std::collections::{BTreeSet, HashMap};

/// Limit ordinary preparation to candidate files named by the current
/// source closure. The full symbol inventory still owns resolution. Keep
/// every same-leaf candidate for package, private and class precedence.
pub(super) struct CompanionQueue<'a> {
    by_name: HashMap<&'a str, Vec<usize>>,
    pending: BTreeSet<usize>,
    pub(super) refreshes_path: bool,
}

impl<'a> CompanionQueue<'a> {
    pub(super) fn new(names: impl Iterator<Item = &'a str>, primary: Option<&str>) -> Self {
        let mut queue = Self {
            by_name: HashMap::new(),
            pending: BTreeSet::new(),
            refreshes_path: false,
        };
        for (index, name) in names.enumerate() {
            if primary.is_some() {
                queue
                    .by_name
                    .entry(super::function_leaf_name(name))
                    .or_default()
                    .push(index);
            } else {
                queue.pending.insert(index);
            }
        }
        if let Some(text) = primary {
            queue.observe(text);
        }
        queue
    }

    pub(super) fn observe(&mut self, text: &str) {
        if self.by_name.is_empty() {
            return;
        }
        let tokens = runmat_lexer::tokenize_detailed(text);
        // A live script can refresh the directory inventory before invoking
        // a sibling. Quoted text and comments are not refresh requests.
        self.refreshes_path |= tokens
            .iter()
            .any(|t| t.token.can_be_identifier() && t.lexeme == "rehash");
        for (i, token) in tokens.iter().enumerate() {
            if !token.token.can_be_identifier() {
                continue;
            }
            // A literal metadata query names its dependency just as a
            // constructor call does. Pulling every sibling into the unit
            // would report compile errors from unrelated functions.
            if matches!(
                token.lexeme.as_str(),
                "methods" | "properties" | "enumeration" | "superclasses"
            ) {
                use runmat_lexer::Token;
                if let [open, arg, end, ..] = &tokens[i + 1..] {
                    if open.token == Token::LParen
                        && arg.token == Token::Str
                        && matches!(end.token, Token::RParen | Token::Comma)
                    {
                        let name = arg.lexeme.trim_matches(['\'', '"']);
                        if let Some(indices) = self.by_name.remove(super::function_leaf_name(name))
                        {
                            self.pending.extend(indices);
                        }
                        continue;
                    }
                }
            }
            // Dynamic names can select a file absent from the lexical set.
            if matches!(
                token.lexeme.as_str(),
                "eval" | "evalin" | "feval" | "str2func" | "run" | "load" | "superclasses" | "meta"
            ) || (matches!(
                token.lexeme.as_str(),
                "methods" | "properties" | "enumeration"
            ) && tokens
                .get(i + 1)
                .is_some_and(|next| next.token == runmat_lexer::Token::LParen))
            {
                for indices in self.by_name.drain().map(|(_, indices)| indices) {
                    self.pending.extend(indices);
                }
                break;
            }
            if let Some(indices) = self.by_name.remove(token.lexeme.as_str()) {
                self.pending.extend(indices);
            }
        }
    }

    pub(super) fn next(&mut self) -> Option<usize> {
        self.pending.pop_first()
    }
}
