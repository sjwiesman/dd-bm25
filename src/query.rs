use std::collections::{BTreeSet, HashMap, HashSet};

use fst::automaton::Levenshtein;
use fst::IntoStreamer;
use serde::Deserialize;

use crate::index::Bm25Index;
use crate::search::{calculate_idf, calculate_tf};
use crate::tokenize::Tokenizer;

/// Elasticsearch-style query enum supporting term and boolean queries.
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Query {
    Term {
        term: String,
        edit_distance: u32,
    },
    Bool {
        #[serde(default)]
        must: Vec<Query>,
        #[serde(default)]
        should: Vec<Query>,
        #[serde(default)]
        must_not: Vec<Query>,
    },
}

impl Query {
    /// Creates a term query.
    pub fn term(term: &str, edit_distance: u32) -> Query {
        Query::Term {
            term: term.to_string(),
            edit_distance,
        }
    }

    /// Creates a builder for boolean queries.
    pub fn bool_query() -> BoolQueryBuilder {
        BoolQueryBuilder {
            must: Vec::new(),
            should: Vec::new(),
            must_not: Vec::new(),
        }
    }

    /// Evaluates this query against the given index, returning a map of doc_id -> score.
    pub fn evaluate<Tok: Tokenizer>(
        &self,
        index: &Bm25Index,
        tokenizer: &Tok,
        k1: f32,
        b: f32,
    ) -> HashMap<u32, f32> {
        match self {
            Query::Term {
                term,
                edit_distance,
            } => evaluate_term(term, *edit_distance, index, tokenizer, k1, b),
            Query::Bool {
                must,
                should,
                must_not,
            } => evaluate_bool(must, should, must_not, index, tokenizer, k1, b),
        }
    }
}

/// Builder for constructing boolean queries.
pub struct BoolQueryBuilder {
    must: Vec<Query>,
    should: Vec<Query>,
    must_not: Vec<Query>,
}

impl BoolQueryBuilder {
    pub fn must(mut self, query: Query) -> Self {
        self.must.push(query);
        self
    }

    pub fn should(mut self, query: Query) -> Self {
        self.should.push(query);
        self
    }

    pub fn must_not(mut self, query: Query) -> Self {
        self.must_not.push(query);
        self
    }

    pub fn build(self) -> Query {
        Query::Bool {
            must: self.must,
            should: self.should,
            must_not: self.must_not,
        }
    }
}

/// Scores a single term against the index, returning doc_id -> score.
fn evaluate_term<Tok: Tokenizer>(
    term: &str,
    edit_distance: u32,
    index: &Bm25Index,
    tokenizer: &Tok,
    k1: f32,
    b: f32,
) -> HashMap<u32, f32> {
    let query_tokens: Vec<String> = tokenizer.tokenize(term).collect();

    if query_tokens.is_empty() {
        return HashMap::new();
    }

    let search_terms: BTreeSet<String> = if edit_distance == 0 {
        query_tokens.into_iter().collect()
    } else {
        query_tokens
            .iter()
            .flat_map(|t| {
                index
                    .fst
                    .search(Levenshtein::new(t.as_str(), edit_distance).unwrap())
                    .into_stream()
                    .into_strs()
                    .unwrap()
            })
            .collect()
    };

    let mut scores: HashMap<u32, f32> = HashMap::new();

    for search_term in search_terms {
        let Some(postings) = index.get_postings(&search_term) else {
            continue;
        };
        let doc_freq = postings.len() as u32;
        let idf = calculate_idf(index.num_docs, doc_freq);

        for posting in postings {
            let doc_length = index.doc_length(posting.doc_id).unwrap_or(0);
            let tf = calculate_tf(posting.term_freq, doc_length, index.avg_doc_length, k1, b);
            *scores.entry(posting.doc_id).or_insert(0.0) += idf * tf;
        }
    }

    scores
}

/// Combines must/should/must_not clause results using boolean logic.
fn evaluate_bool<Tok: Tokenizer>(
    must: &[Query],
    should: &[Query],
    must_not: &[Query],
    index: &Bm25Index,
    tokenizer: &Tok,
    k1: f32,
    b: f32,
) -> HashMap<u32, f32> {
    let must_results: Vec<HashMap<u32, f32>> = must
        .iter()
        .map(|q| q.evaluate(index, tokenizer, k1, b))
        .collect();

    let should_results: Vec<HashMap<u32, f32>> = should
        .iter()
        .map(|q| q.evaluate(index, tokenizer, k1, b))
        .collect();

    let must_not_results: Vec<HashMap<u32, f32>> = must_not
        .iter()
        .map(|q| q.evaluate(index, tokenizer, k1, b))
        .collect();

    let must_scores = intersect_scores(must_results);
    let should_scores = union_scores(should_results);
    let excluded = collect_excluded(must_not_results);

    let mut combined = if !must.is_empty() {
        let mut result = must_scores;
        // Add should boosts for docs that already matched must
        for (doc_id, score) in &should_scores {
            if let Some(existing) = result.get_mut(doc_id) {
                *existing += score;
            }
        }
        result
    } else {
        should_scores
    };

    // Remove excluded doc_ids
    for doc_id in &excluded {
        combined.remove(doc_id);
    }

    combined
}

/// AND semantics: keep only doc_ids present in ALL input maps, summing scores.
fn intersect_scores(results: Vec<HashMap<u32, f32>>) -> HashMap<u32, f32> {
    if results.is_empty() {
        return HashMap::new();
    }

    let mut iter = results.into_iter();
    let first = iter.next().unwrap();

    let mut combined = first;
    for result in iter {
        combined.retain(|doc_id, _| result.contains_key(doc_id));
        for (doc_id, score) in &result {
            if let Some(existing) = combined.get_mut(doc_id) {
                *existing += score;
            }
        }
    }

    combined
}

/// OR semantics: merge all maps, summing scores for overlapping doc_ids.
fn union_scores(results: Vec<HashMap<u32, f32>>) -> HashMap<u32, f32> {
    let mut combined: HashMap<u32, f32> = HashMap::new();
    for result in results {
        for (doc_id, score) in result {
            *combined.entry(doc_id).or_insert(0.0) += score;
        }
    }
    combined
}

/// NOT semantics: collect all doc_ids matched by any must_not clause.
fn collect_excluded(results: Vec<HashMap<u32, f32>>) -> HashSet<u32> {
    let mut excluded = HashSet::new();
    for result in results {
        excluded.extend(result.keys());
    }
    excluded
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::Bm25Index;
    use crate::tokenize::DefaultTokenizer;

    fn build_test_index() -> Bm25Index {
        let docs = vec![
            String::from("the quick brown fox"),
            String::from("the lazy brown dog"),
            String::from("quick fox jumps high"),
            String::from("the dog runs fast"),
        ];
        let tokenizer = DefaultTokenizer;
        Bm25Index::build(docs.iter(), &tokenizer)
    }

    // --- evaluate_term tests ---

    #[test]
    fn test_evaluate_term_exact() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        let scores = evaluate_term("fox", 0, &index, &tok, 1.2, 0.75);
        // "fox" appears in docs 0 and 2
        assert!(scores.contains_key(&0));
        assert!(scores.contains_key(&2));
        assert!(!scores.contains_key(&1));
        assert!(!scores.contains_key(&3));
    }

    #[test]
    fn test_evaluate_term_fuzzy() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // "fax" with edit distance 1 should match "fox" and "fast"
        let scores = evaluate_term("fax", 1, &index, &tok, 1.2, 0.75);
        assert!(!scores.is_empty());
    }

    #[test]
    fn test_evaluate_term_not_found() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        let scores = evaluate_term("elephant", 0, &index, &tok, 1.2, 0.75);
        assert!(scores.is_empty());
    }

    // --- intersect_scores tests ---

    #[test]
    fn test_intersect_scores_overlapping() {
        let a: HashMap<u32, f32> = [(0, 1.0), (1, 2.0), (2, 3.0)].into();
        let b: HashMap<u32, f32> = [(1, 1.5), (2, 2.5), (3, 3.5)].into();
        let result = intersect_scores(vec![a, b]);
        assert_eq!(result.len(), 2);
        assert!((result[&1] - 3.5).abs() < 0.001);
        assert!((result[&2] - 5.5).abs() < 0.001);
    }

    #[test]
    fn test_intersect_scores_disjoint() {
        let a: HashMap<u32, f32> = [(0, 1.0)].into();
        let b: HashMap<u32, f32> = [(1, 2.0)].into();
        let result = intersect_scores(vec![a, b]);
        assert!(result.is_empty());
    }

    #[test]
    fn test_intersect_scores_empty() {
        let result = intersect_scores(vec![]);
        assert!(result.is_empty());
    }

    // --- union_scores tests ---

    #[test]
    fn test_union_scores_overlapping() {
        let a: HashMap<u32, f32> = [(0, 1.0), (1, 2.0)].into();
        let b: HashMap<u32, f32> = [(1, 1.5), (2, 3.0)].into();
        let result = union_scores(vec![a, b]);
        assert_eq!(result.len(), 3);
        assert!((result[&0] - 1.0).abs() < 0.001);
        assert!((result[&1] - 3.5).abs() < 0.001);
        assert!((result[&2] - 3.0).abs() < 0.001);
    }

    #[test]
    fn test_union_scores_disjoint() {
        let a: HashMap<u32, f32> = [(0, 1.0)].into();
        let b: HashMap<u32, f32> = [(1, 2.0)].into();
        let result = union_scores(vec![a, b]);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_union_scores_empty() {
        let result = union_scores(vec![]);
        assert!(result.is_empty());
    }

    // --- collect_excluded tests ---

    #[test]
    fn test_collect_excluded() {
        let a: HashMap<u32, f32> = [(0, 1.0), (1, 2.0)].into();
        let b: HashMap<u32, f32> = [(1, 1.5), (2, 3.0)].into();
        let result = collect_excluded(vec![a, b]);
        assert_eq!(result, HashSet::from([0, 1, 2]));
    }

    // --- evaluate_bool tests ---

    #[test]
    fn test_evaluate_bool_must_only() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // must: "brown" AND "fox" -> only doc 0 has both
        let query = Query::bool_query()
            .must(Query::term("brown", 0))
            .must(Query::term("fox", 0))
            .build();
        let scores = query.evaluate(&index, &tok, 1.2, 0.75);
        assert_eq!(scores.len(), 1);
        assert!(scores.contains_key(&0));
    }

    #[test]
    fn test_evaluate_bool_should_only() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // should: "fox" OR "dog" -> docs 0, 1, 2, 3
        let query = Query::bool_query()
            .should(Query::term("fox", 0))
            .should(Query::term("dog", 0))
            .build();
        let scores = query.evaluate(&index, &tok, 1.2, 0.75);
        // fox in 0,2; dog in 1,3
        assert!(scores.contains_key(&0));
        assert!(scores.contains_key(&1));
        assert!(scores.contains_key(&2));
        assert!(scores.contains_key(&3));
    }

    #[test]
    fn test_evaluate_bool_must_with_must_not() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // must: "brown", must_not: "fox" -> doc 1 only (has brown but not fox)
        let query = Query::bool_query()
            .must(Query::term("brown", 0))
            .must_not(Query::term("fox", 0))
            .build();
        let scores = query.evaluate(&index, &tok, 1.2, 0.75);
        assert_eq!(scores.len(), 1);
        assert!(scores.contains_key(&1));
    }

    #[test]
    fn test_evaluate_bool_must_should_must_not() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // must: "the", should: "fox", must_not: "dog"
        // "the" in 0,1,3; exclude dog (1,3); leaves 0; fox boosts 0
        let query = Query::bool_query()
            .must(Query::term("the", 0))
            .should(Query::term("fox", 0))
            .must_not(Query::term("dog", 0))
            .build();
        let scores = query.evaluate(&index, &tok, 1.2, 0.75);
        assert_eq!(scores.len(), 1);
        assert!(scores.contains_key(&0));
    }

    #[test]
    fn test_evaluate_bool_nested() {
        let index = build_test_index();
        let tok = DefaultTokenizer;
        // Nested: must: [bool { should: ["fox", "dog"] }], must_not: ["quick"]
        let inner = Query::bool_query()
            .should(Query::term("fox", 0))
            .should(Query::term("dog", 0))
            .build();
        let outer = Query::bool_query()
            .must(inner)
            .must_not(Query::term("quick", 0))
            .build();
        let scores = outer.evaluate(&index, &tok, 1.2, 0.75);
        // fox in 0,2; dog in 1,3; quick in 0,2 -> exclude 0,2 -> leaves 1,3
        assert!(scores.contains_key(&1));
        assert!(scores.contains_key(&3));
        assert!(!scores.contains_key(&0));
        assert!(!scores.contains_key(&2));
    }

    // --- serde tests ---

    #[test]
    fn test_deserialize_term_query() {
        let json = r#"{"term": {"term": "fox", "edit_distance": 0}}"#;
        let query: Query = serde_json::from_str(json).unwrap();
        match query {
            Query::Term {
                term,
                edit_distance,
            } => {
                assert_eq!(term, "fox");
                assert_eq!(edit_distance, 0);
            }
            _ => panic!("expected Term query"),
        }
    }

    #[test]
    fn test_deserialize_bool_query() {
        let json = r#"{
            "bool": {
                "must": [{"term": {"term": "fox", "edit_distance": 0}}],
                "should": [{"term": {"term": "dog", "edit_distance": 1}}],
                "must_not": [{"term": {"term": "cat", "edit_distance": 0}}]
            }
        }"#;
        let query: Query = serde_json::from_str(json).unwrap();
        match query {
            Query::Bool {
                must,
                should,
                must_not,
            } => {
                assert_eq!(must.len(), 1);
                assert_eq!(should.len(), 1);
                assert_eq!(must_not.len(), 1);
            }
            _ => panic!("expected Bool query"),
        }
    }

    #[test]
    fn test_deserialize_bool_defaults() {
        // Only must specified, should and must_not default to empty
        let json = r#"{"bool": {"must": [{"term": {"term": "fox", "edit_distance": 0}}]}}"#;
        let query: Query = serde_json::from_str(json).unwrap();
        match query {
            Query::Bool {
                must,
                should,
                must_not,
            } => {
                assert_eq!(must.len(), 1);
                assert!(should.is_empty());
                assert!(must_not.is_empty());
            }
            _ => panic!("expected Bool query"),
        }
    }
}
