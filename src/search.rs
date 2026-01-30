use std::cmp::Ordering;

use crate::tokenize::Tokenize;

/// BM25 score wrapper that implements Ord for use in differential dataflow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Score(pub f32);

impl Eq for Score {}

impl PartialOrd for Score {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Score {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or_else(|| match (self.0.is_nan(), other.0.is_nan()) {
                (true, true) => Ordering::Equal,
                (true, false) => Ordering::Less,
                (false, true) => Ordering::Greater,
                _ => unreachable!(),
            })
    }
}

/// A search query containing tokenized terms.
#[derive(Debug, Clone)]
pub struct Query {
    /// The search terms
    terms: Vec<String>,
}

impl Query {
    /// Creates a new query from a string.
    pub fn new(query: &str) -> Self {
        let terms: Vec<String> = query.tokenize().collect();
        Query { terms }
    }

    /// Creates a query from pre-tokenized terms.
    pub fn from_terms(terms: Vec<String>) -> Self {
        Query {
            terms: terms.into_iter().map(|t| t.to_lowercase()).collect(),
        }
    }

    /// Returns the query terms.
    pub fn terms(&self) -> &[String] {
        &self.terms
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_query_creation() {
        let query = Query::new("Hello World");
        assert_eq!(query.terms(), &["hello", "world"]);
    }

    #[test]
    fn test_score_ordering() {
        let a = Score(1.5);
        let b = Score(2.0);
        assert!(a < b);
        assert!(b > a);
        assert_eq!(Score(1.0), Score(1.0));
    }
}
