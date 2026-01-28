/// Trait for types that can be tokenized into terms for BM25 indexing.
pub trait Tokenize {
    /// Returns an iterator over the tokens (terms) in this value.
    fn tokenize(&self) -> impl Iterator<Item = &str>;
}

impl Tokenize for String {
    fn tokenize(&self) -> impl Iterator<Item = &str> {
        self.split_whitespace()
    }
}

impl Tokenize for str {
    fn tokenize(&self) -> impl Iterator<Item = &str> {
        self.split_whitespace()
    }
}

impl Tokenize for &str {
    fn tokenize(&self) -> impl Iterator<Item = &str> {
        self.split_whitespace()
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
}
