/// Maximum token length (matches Tantivy's default).
const MAX_TOKEN_LENGTH: usize = 40;

/// Trait for types that can tokenize text into terms for BM25 indexing.
///
/// Tokenizers must be `Clone` (containers need to be cloned in differential dataflow),
/// `Send + Sync` (for thread safety in timely/differential), and `'static`.
pub trait Tokenizer: Clone + Send + Sync + 'static {
    /// Tokenizes the given text and returns an iterator over the tokens.
    fn tokenize<'a>(&self, text: &'a str) -> Box<dyn Iterator<Item = String> + 'a>;
}

/// Default tokenizer that splits on non-alphanumeric characters, lowercases,
/// and filters tokens longer than 40 characters.
#[derive(Debug, Clone, Default)]
pub struct DefaultTokenizer;

impl Tokenizer for DefaultTokenizer {
    fn tokenize<'a>(&self, text: &'a str) -> Box<dyn Iterator<Item = String> + 'a> {
        Box::new(
            AlphanumericTokens::new(text)
                .filter(|t| t.len() <= MAX_TOKEN_LENGTH)
                .map(|t| t.to_lowercase()),
        )
    }
}

/// Simple tokenizer that splits on whitespace and lowercases.
#[derive(Debug, Clone, Default)]
pub struct SimpleTokenizer;

impl Tokenizer for SimpleTokenizer {
    fn tokenize<'a>(&self, text: &'a str) -> Box<dyn Iterator<Item = String> + 'a> {
        Box::new(text.split_whitespace().map(|t| t.to_lowercase()))
    }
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
    fn test_default_tokenizer() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("hello world foo bar").collect();
        assert_eq!(tokens, vec!["hello", "world", "foo", "bar"]);
    }

    #[test]
    fn test_empty_string() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("").collect();
        assert!(tokens.is_empty());
    }

    #[test]
    fn test_whitespace_handling() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("  hello   world  ").collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_punctuation_splitting() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("Hello, world!").collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_delimiter_splitting() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("foo-bar_baz").collect();
        assert_eq!(tokens, vec!["foo", "bar", "baz"]);
    }

    #[test]
    fn test_alphanumeric_preserved() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("test123").collect();
        assert_eq!(tokens, vec!["test123"]);
    }

    #[test]
    fn test_lowercase() {
        let tokenizer = DefaultTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("HELLO World MiXeD").collect();
        assert_eq!(tokens, vec!["hello", "world", "mixed"]);
    }

    #[test]
    fn test_long_token_filtered() {
        let tokenizer = DefaultTokenizer;
        let long_token = "a".repeat(41);
        let s = format!("hello {} world", long_token);
        let tokens: Vec<_> = tokenizer.tokenize(&s).collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }

    #[test]
    fn test_max_length_token_included() {
        let tokenizer = DefaultTokenizer;
        let max_token = "a".repeat(40);
        let s = format!("hello {} world", max_token);
        let tokens: Vec<_> = tokenizer.tokenize(&s).collect();
        assert_eq!(
            tokens,
            vec!["hello".to_string(), max_token, "world".to_string()]
        );
    }

    #[test]
    fn test_simple_tokenizer() {
        let tokenizer = SimpleTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("Hello, World!").collect();
        // Simple tokenizer preserves punctuation, just splits on whitespace
        assert_eq!(tokens, vec!["hello,", "world!"]);
    }

    #[test]
    fn test_simple_tokenizer_multiple_spaces() {
        let tokenizer = SimpleTokenizer;
        let tokens: Vec<_> = tokenizer.tokenize("  hello   world  ").collect();
        assert_eq!(tokens, vec!["hello", "world"]);
    }
}
