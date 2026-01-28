use std::collections::HashMap;

use crate::container::Bm25Container;
use crate::tokenize::Tokenize;

/// A search query containing tokenized terms.
#[derive(Debug, Clone)]
pub struct Query {
    /// The search terms
    terms: Vec<String>,
}

impl Query {
    /// Creates a new query from a string.
    pub fn new(query: &str) -> Self {
        let terms: Vec<String> = query
            .split_whitespace()
            .map(|s| s.to_lowercase())
            .collect();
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

/// A search result containing a document reference and its BM25 score.
#[derive(Debug, Clone)]
pub struct SearchResult<K> {
    /// Reference to the document
    pub doc: K,
    /// BM25 score for this document
    pub score: f32,
    /// Document ID in the container
    pub doc_id: u32,
}

impl<K> SearchResult<K> {
    /// Creates a new search result.
    pub fn new(doc: K, score: f32, doc_id: u32) -> Self {
        SearchResult { doc, score, doc_id }
    }
}

/// Calculates the IDF (Inverse Document Frequency) component of BM25.
/// Formula: ln((N - df + 0.5) / (df + 0.5) + 1)
fn calculate_idf(num_docs: u32, doc_freq: u32) -> f32 {
    let n = num_docs as f32;
    let df = doc_freq as f32;
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// Calculates the TF (Term Frequency) component of BM25.
/// Formula: (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))
fn calculate_tf(term_freq: u32, doc_length: u32, avg_doc_length: f32, k1: f32, b: f32) -> f32 {
    let tf = term_freq as f32;
    let dl = doc_length as f32;
    (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_doc_length))
}

/// Searches the container and returns top-k results ranked by BM25 score.
pub fn search<'a, K: Tokenize + Ord + Clone + 'static>(
    container: &'a Bm25Container<K>,
    query: &Query,
    top_k: usize,
) -> Vec<SearchResult<&'a K>> {
    use differential_dataflow::trace::implementations::BatchContainer;
    let index = container.bm25_index();

    if index.num_docs == 0 || query.terms.is_empty() {
        return Vec::new();
    }

    // Accumulate scores for each document
    let mut doc_scores: HashMap<u32, f32> = HashMap::new();

    for term in query.terms() {
        let doc_freq = index.doc_frequency(term);
        if doc_freq == 0 {
            continue;
        }

        let idf = calculate_idf(index.num_docs, doc_freq);

        if let Some(postings) = index.get_postings(term) {
            for posting in postings {
                let doc_length = index.doc_length(posting.doc_id).unwrap_or(0);
                let tf = calculate_tf(
                    posting.term_freq,
                    doc_length,
                    index.avg_doc_length,
                    container.k1(),
                    container.b(),
                );

                *doc_scores.entry(posting.doc_id).or_insert(0.0) += idf * tf;
            }
        }
    }

    // Sort by score descending
    let mut results: Vec<_> = doc_scores.into_iter().collect();
    results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    // Take top-k and create SearchResult objects
    results
        .into_iter()
        .take(top_k)
        .map(|(doc_id, score)| {
            SearchResult::new(BatchContainer::index(container, doc_id as usize), score, doc_id)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::container::Bm25Container;
    use differential_dataflow::trace::implementations::BatchContainer;

    #[test]
    fn test_query_creation() {
        let query = Query::new("Hello World");
        assert_eq!(query.terms(), &["hello", "world"]);
    }

    #[test]
    fn test_idf_calculation() {
        // With N=10, df=2: ln((10 - 2 + 0.5) / (2 + 0.5) + 1) = ln(8.5/2.5 + 1) = ln(4.4)
        let idf = calculate_idf(10, 2);
        assert!((idf - 1.4816).abs() < 0.001);
    }

    #[test]
    fn test_search_basic() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("rust programming language"));
        container.push_own(&String::from("python programming language"));
        container.push_own(&String::from("rust is fast"));
        container.build_index();

        let query = Query::new("rust");
        let results = container.search(&query, 10);

        // Should find 2 documents containing "rust"
        assert_eq!(results.len(), 2);

        // Verify doc_ids
        let doc_ids: Vec<u32> = results.iter().map(|r| r.doc_id).collect();
        assert!(doc_ids.contains(&0));
        assert!(doc_ids.contains(&2));
    }

    #[test]
    fn test_search_ranking() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("rust"));
        container.push_own(&String::from("rust rust rust")); // Higher TF
        container.push_own(&String::from("python"));
        container.build_index();

        let query = Query::new("rust");
        let results = container.search(&query, 10);

        assert_eq!(results.len(), 2);
        // Document with more "rust" occurrences should rank higher
        assert_eq!(results[0].doc_id, 1);
        assert_eq!(results[1].doc_id, 0);
    }

    #[test]
    fn test_search_multi_term() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("rust programming"));
        container.push_own(&String::from("rust language"));
        container.push_own(&String::from("rust programming language")); // Contains both search terms
        container.build_index();

        let query = Query::new("programming language");
        let results = container.search(&query, 10);

        // Document 2 should rank highest (contains both terms)
        assert!(!results.is_empty());
        assert_eq!(results[0].doc_id, 2);
    }

    #[test]
    fn test_search_empty_query() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("hello world"));
        container.build_index();

        let query = Query::new("");
        let results = container.search(&query, 10);

        assert!(results.is_empty());
    }

    #[test]
    fn test_search_no_matches() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("hello world"));
        container.build_index();

        let query = Query::new("notfound");
        let results = container.search(&query, 10);

        assert!(results.is_empty());
    }

    #[test]
    fn test_search_top_k() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        for i in 0..10 {
            container.push_own(&format!("document {} with rust", i));
        }
        container.build_index();

        let query = Query::new("rust");
        let results = container.search(&query, 3);

        assert_eq!(results.len(), 3);
    }
}
