use serde_json::Value;

/// Maximum token length (matches Tantivy's default).
const MAX_TOKEN_LENGTH: usize = 40;

/// Trait for types that can be tokenized into terms for BM25 indexing.
pub trait Tokenize {
    /// Returns an iterator over the tokens (terms) in this value.
    fn tokenize(&self) -> impl Iterator<Item = String>;
}

impl Tokenize for String {
    fn tokenize(&self) -> impl Iterator<Item = String> {
        tokenize_str(self)
    }
}

impl Tokenize for &str {
    fn tokenize(&self) -> impl Iterator<Item = String> {
        tokenize_str(self)
    }
}

impl Tokenize for Value {
    fn tokenize(&self) -> impl Iterator<Item = String> {
        let mut strings = Vec::new();
        collect_strings(self, &mut strings);
        strings
            .into_iter()
            .flat_map(|s| tokenize_str_owned(&s).collect::<Vec<_>>())
    }
}

/// Recursively collects all string values from a JSON value.
fn collect_strings(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::String(s) => out.push(s.clone()),
        Value::Array(arr) => {
            for item in arr {
                collect_strings(item, out);
            }
        }
        Value::Object(obj) => {
            for (_, v) in obj {
                collect_strings(v, out);
            }
        }
        _ => {}
    }
}

/// Tokenizes a string, returning owned strings.
fn tokenize_str_owned(text: &str) -> impl Iterator<Item = String> + '_ {
    AlphanumericTokens::new(text)
        .filter(|t| t.len() <= MAX_TOKEN_LENGTH)
        .map(|t| t.to_lowercase())
}

fn tokenize_str(text: &str) -> impl Iterator<Item = String> + '_ {
    AlphanumericTokens::new(text)
        .filter(|t| t.len() <= MAX_TOKEN_LENGTH)
        .map(|t| t.to_lowercase())
}

/// Iterator that yields contiguous alphanumeric spans from text.
struct AlphanumericTokens<'a> {
    text: &'a str,
    pos: usize,
}

impl<'a> AlphanumericTokens<'a> {
    fn new(text: &'a str) -> Self {
        AlphanumericTokens { text, pos: 0 }
    }
}

impl<'a> Iterator for AlphanumericTokens<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<Self::Item> {
        let bytes = self.text.as_bytes();

        // Skip non-alphanumeric characters
        while self.pos < bytes.len() && !bytes[self.pos].is_ascii_alphanumeric() {
            self.pos += 1;
        }

        if self.pos >= bytes.len() {
            return None;
        }

        let start = self.pos;

        // Consume alphanumeric characters
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_alphanumeric() {
            self.pos += 1;
        }

        Some(&self.text[start..self.pos])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_string_tokenize() {
        let s = String::from("hello world foo bar");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["hello", "world", "foo", "bar"]);
    }

    #[test]
    fn test_empty_string() {
        let s = String::new();
        let tokens: Vec<_> = s.tokenize().collect();
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_whitespace_handling() {
        let s = String::from("  hello   world  ");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_punctuation_splitting() {
        let s = String::from("Hello, world!");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_delimiter_splitting() {
        let s = String::from("foo-bar_baz");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["foo", "bar", "baz"]);
    }

    #[test]
    fn test_alphanumeric_preserved() {
        let s = String::from("test123");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["test123"]);
    }

    #[test]
    fn test_lowercase() {
        let s = String::from("HELLO World MiXeD");
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["hello", "world", "mixed"]);
    }

    #[test]
    fn test_long_token_filtered() {
        let long_token = "a".repeat(41);
        let s = format!("hello {} world", long_token);
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_max_length_token_included() {
        let max_token = "a".repeat(40);
        let s = format!("hello {} world", max_token);
        let tokens: Vec<_> = s.tokenize().collect();
        assert_eq!(
            tokens,
            vec!["hello".to_string(), max_token, "world".to_string()]
        );
    }
}
