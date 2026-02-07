use crate::tokenize::Tokenizer;
use fst::Set;
use std::collections::HashMap;

/// A posting entry representing a document and its term frequency.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Posting {
    /// Document ID (index into the container's key storage)
    pub doc_id: u32,
    /// Number of times the term appears in this document
    pub term_freq: u32,
}

/// BM25 inverted index structure.
#[derive(Debug, Clone)]
pub struct Bm25Index {
    /// Mapping from terms to their posting lists
    pub postings: HashMap<String, Vec<Posting>>,
    /// Length (term count) of each document
    pub doc_lengths: Vec<u32>,
    /// Total number of documents in the index
    pub num_docs: u32,
    /// Average document length for BM25 normalization
    pub avg_doc_length: f32,

    pub fst: Set<Vec<u8>>,
}

impl Default for Bm25Index {
    fn default() -> Self {
        Self::new()
    }
}

impl Bm25Index {
    /// Creates an empty BM25 index.
    pub fn new() -> Self {
        Bm25Index {
            postings: HashMap::new(),
            doc_lengths: Vec::new(),
            num_docs: 0,
            avg_doc_length: 0.0,
            fst: Set::default(),
        }
    }

    /// Builds a BM25 index from an iterator of keys that can be converted to strings.
    pub fn build<'a, K, I, T>(keys: I, tokenizer: &T) -> Self
    where
        K: AsRef<str> + 'a,
        I: Iterator<Item = &'a K>,
        T: Tokenizer,
    {
        let mut postings: HashMap<String, Vec<Posting>> = HashMap::new();
        let mut doc_lengths: Vec<u32> = Vec::new();
        let mut total_length: u64 = 0;

        for (doc_id, key) in keys.enumerate() {
            // Count term frequencies for this document
            let mut term_freqs: HashMap<String, u32> = HashMap::new();
            let mut doc_length: u32 = 0;

            for term in tokenizer.tokenize(key.as_ref()) {
                *term_freqs.entry(term).or_insert(0) += 1;
                doc_length += 1;
            }

            doc_lengths.push(doc_length);
            total_length += doc_length as u64;

            // Add postings for each term
            for (term, freq) in term_freqs {
                let posting = Posting {
                    doc_id: doc_id as u32,
                    term_freq: freq,
                };
                postings.entry(term).or_default().push(posting);
            }
        }

        let num_docs = doc_lengths.len() as u32;
        let avg_doc_length = if num_docs > 0 {
            total_length as f32 / num_docs as f32
        } else {
            0.0
        };

        // FST requires sorted keys, so collect and sort them
        let mut sorted_keys: Vec<_> = postings.keys().cloned().collect();
        sorted_keys.sort();
        let fst = Set::from_iter(sorted_keys).unwrap();

        Bm25Index {
            postings,
            doc_lengths,
            num_docs,
            avg_doc_length,
            fst,
        }
    }

    /// Returns the document frequency (number of documents containing the term).
    /// Note: Term must be pre-normalized (lowercased) - use tokenizer for normalization.
    pub fn doc_frequency(&self, term: &str) -> u32 {
        self.postings
            .get(term)
            .map(|p| p.len() as u32)
            .unwrap_or(0)
    }

    /// Returns the posting list for a term.
    /// Note: Term must be pre-normalized (lowercased) - use tokenizer for normalization.
    pub fn get_postings(&self, term: &str) -> Option<&Vec<Posting>> {
        self.postings.get(term)
    }

    /// Returns the length of a document.
    pub fn doc_length(&self, doc_id: u32) -> Option<u32> {
        self.doc_lengths.get(doc_id as usize).copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenize::DefaultTokenizer;

    #[test]
    fn test_build_index() {
        let docs = vec![
            String::from("hello world"),
            String::from("hello foo"),
            String::from("bar baz"),
        ];

        let tokenizer = DefaultTokenizer;
        let index = Bm25Index::build(docs.iter(), &tokenizer);

        assert_eq!(index.num_docs, 3);
        assert_eq!(index.doc_lengths, vec![2, 2, 2]);
        assert_eq!(index.avg_doc_length, 2.0);

        // Check postings for "hello" (appears in docs 0 and 1)
        let hello_postings = index.get_postings("hello").unwrap();
        assert_eq!(hello_postings.len(), 2);
        assert_eq!(hello_postings[0].doc_id, 0);
        assert_eq!(hello_postings[1].doc_id, 1);

        // Check doc frequency
        assert_eq!(index.doc_frequency("hello"), 2);
        assert_eq!(index.doc_frequency("world"), 1);
        assert_eq!(index.doc_frequency("notfound"), 0);
    }

    #[test]
    fn test_empty_index() {
        let docs: Vec<String> = vec![];
        let tokenizer = DefaultTokenizer;
        let index = Bm25Index::build(docs.iter(), &tokenizer);

        assert_eq!(index.num_docs, 0);
        assert_eq!(index.avg_doc_length, 0.0);
        assert!(index.postings.is_empty());
    }

    #[test]
    fn test_case_insensitive() {
        let docs = vec![String::from("Hello WORLD"), String::from("hello world")];
        let tokenizer = DefaultTokenizer;
        let index = Bm25Index::build(docs.iter(), &tokenizer);

        // Tokenizer normalizes to lowercase during indexing, so queries must also be lowercase
        let hello_postings = index.get_postings("hello").unwrap();
        assert_eq!(hello_postings.len(), 2);
    }
}
