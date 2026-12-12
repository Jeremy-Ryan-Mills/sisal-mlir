use lalrpop_util::{ParseError, lexer::Token};
use std::path::Path;

#[derive(Debug)]
pub(crate) struct Diagnostic {
    pub start: usize,
    pub message: String,
}

impl Diagnostic {
    pub fn new(start: usize, message: impl Into<String>) -> Self {
        Self {
            start,
            message: message.into(),
        }
    }

    pub fn from_parse(error: ParseError<usize, Token<'_>, Self>, source: &str) -> Self {
        match error {
            ParseError::InvalidToken { location } => Self::new(location, "invalid character"),
            ParseError::UnrecognizedEof { expected, .. } => Self::new(
                source.len(),
                format!("unexpected end of file, expected {}", expected.join(" or ")),
            ),
            ParseError::UnrecognizedToken {
                token: (start, _, end),
                expected,
            } => Self::new(
                start,
                format!(
                    "unexpected '{}', expected {}",
                    &source[start..end],
                    expected.join(" or ")
                ),
            ),
            ParseError::ExtraToken {
                token: (start, _, end),
            } => Self::new(start, format!("extra token '{}'", &source[start..end])),
            ParseError::User { error } => error,
        }
    }

    pub fn render(&self, path: &Path, source: &str) -> String {
        let prefix = &source[..self.start];
        let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
        let column = prefix.rsplit('\n').next().unwrap_or("").chars().count() + 1;
        format!(
            "{}:{line}:{column}: error: {}",
            path.display(),
            self.message
        )
    }
}
