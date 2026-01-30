use std::marker::PhantomData;
use std::rc::Rc;

use differential_dataflow::collection::AsCollection;
use differential_dataflow::difference::Semigroup;
use differential_dataflow::lattice::Lattice;
use differential_dataflow::operators::arrange::{Arranged, TraceAgent};
use differential_dataflow::trace::description::Description;
use differential_dataflow::trace::implementations::chunker::VecChunker;
use differential_dataflow::trace::implementations::merge_batcher::{MergeBatcher, VecMerger};
use differential_dataflow::trace::implementations::ord_neu::{OrdValBatch, OrdValBuilder};
use differential_dataflow::trace::implementations::spine_fueled::Spine;
use differential_dataflow::trace::implementations::{BatchContainer, Layout, OffsetList};
use differential_dataflow::trace::rc_blanket_impls::RcBuilder;
use differential_dataflow::trace::{BatchReader, Builder, Cursor};
use differential_dataflow::Collection;
use fst::automaton::Levenshtein;
use fst::IntoStreamer;
use timely::dataflow::operators::Map;
use timely::dataflow::Scope;
use timely::progress::Timestamp;

use crate::container::Bm25Container;
use crate::search::{Query, Score};
use crate::tokenize::Tokenize;

/// A layout that uses Bm25Container for keys, enabling BM25 search on arranged data.
pub struct Bm25Layout<U>(PhantomData<U>);

/// A builder wrapper that builds the BM25 index when the batch is finalized.
pub struct Bm25IndexBuilder<B>(B);

impl<K, V, T, R> Builder
    for Bm25IndexBuilder<OrdValBuilder<Bm25Layout<((K, V), T, R)>, Vec<((K, V), T, R)>>>
where
    K: Clone + Ord + Tokenize + 'static,
    V: Clone + Ord + 'static,
    T: Lattice + Timestamp + Clone + Ord,
    R: Semigroup + Clone + Ord + 'static,
{
    type Input = Vec<((K, V), T, R)>;
    type Time = T;
    type Output = OrdValBatch<Bm25Layout<((K, V), T, R)>>;

    fn with_capacity(keys: usize, vals: usize, upds: usize) -> Self {
        Bm25IndexBuilder(OrdValBuilder::with_capacity(keys, vals, upds))
    }

    fn push(&mut self, chunk: &mut Self::Input) {
        self.0.push(chunk);
    }

    fn done(self, description: Description<Self::Time>) -> Self::Output {
        let mut batch = self.0.done(description);
        batch.storage.keys.build_index();
        batch
    }

    fn seal(chain: &mut Vec<Self::Input>, description: Description<Self::Time>) -> Self::Output {
        let mut batch = OrdValBuilder::<Bm25Layout<((K, V), T, R)>, Vec<((K, V), T, R)>>::seal(
            chain,
            description,
        );
        batch.storage.keys.build_index();
        batch
    }
}

impl<K, V, T, R> Layout for Bm25Layout<((K, V), T, R)>
where
    K: Clone + Ord + Tokenize + 'static,
    V: Clone + Ord + 'static,
    T: Lattice + Timestamp + Clone + Ord,
    R: Semigroup + Clone + Ord + 'static,
{
    type KeyContainer = Bm25Container<K>;
    type ValContainer = Vec<V>;
    type TimeContainer = Vec<T>;
    type DiffContainer = Vec<R>;
    type OffsetContainer = OffsetList;
}

/// Type alias for a BM25-enabled batch.
pub type Bm25Batch<K, V, T, R> = OrdValBatch<Bm25Layout<((K, V), T, R)>>;

/// Type alias for the batcher used with BM25 arrangements.
pub type Bm25Batcher<K, V, T, R> =
    MergeBatcher<Vec<((K, V), T, R)>, VecChunker<((K, V), T, R)>, VecMerger<(K, V), T, R>>;

/// Type alias for the builder used with BM25 arrangements.
pub type Bm25Builder<K, V, T, R> =
    RcBuilder<Bm25IndexBuilder<OrdValBuilder<Bm25Layout<((K, V), T, R)>, Vec<((K, V), T, R)>>>>;

/// Type alias for the spine used with BM25 arrangements.
pub type Bm25Spine<K, V, T, R> = Spine<Rc<Bm25Batch<K, V, T, R>>>;

/// Extension trait for performing BM25 searches on arranged data.
pub trait Bm25Search<G, K, V, T, R>
where
    G: Scope<Timestamp = T>,
    K: Tokenize + Clone + Ord + 'static,
    V: Clone + Ord + 'static,
    T: Lattice + Timestamp + Clone + Ord,
    R: Semigroup + Clone + Ord + 'static,
{
    /// Searches the arranged data using BM25 and returns matching (key, value, score) tuples.
    ///
    /// Note: This operates on the batch stream, processing each batch as it arrives.
    /// Results reflect incremental updates, not a point-in-time snapshot of the trace.
    /// For snapshot queries, use a trace cursor directly.
    fn bm25_search(
        &self,
        query: &Query,
        edit_distance: u32,
    ) -> Collection<G, Vec<((K, V, Score), T, R)>>;
}

impl<G, K, V, T, R> Bm25Search<G, K, V, T, R> for Arranged<G, TraceAgent<Bm25Spine<K, V, T, R>>>
where
    G: Scope<Timestamp = T>,
    K: Tokenize + Clone + Ord + 'static,
    V: Clone + Ord + 'static,
    T: Lattice + Timestamp + Clone + Ord,
    R: Semigroup + Clone + Ord + 'static,
{
    fn bm25_search(
        &self,
        query: &Query,
        edit_distance: u32,
    ) -> Collection<G, Vec<((K, V, Score), T, R)>> {
        let query = query.clone();

        self.stream
            .flat_map(move |batch| search_batch(&batch, &query, edit_distance))
            .as_collection()
    }
}

/// Searches a single batch and returns matching results.
fn search_batch<K, V, T, R>(
    batch: &Rc<Bm25Batch<K, V, T, R>>,
    query: &Query,
    edit_distance: u32,
) -> Vec<((K, V, Score), T, R)>
where
    K: Tokenize + Clone + Ord + 'static,
    V: Clone + Ord + 'static,
    T: Lattice + Timestamp + Clone + Ord,
    R: Semigroup + Clone + Ord + 'static,
{
    let keys = &batch.storage.keys;
    let index = keys.bm25_index();

    if keys.is_empty() || query.terms().is_empty() {
        return Vec::new();
    }

    // Calculate BM25 scores for matching documents
    // Use Vec instead of HashMap since doc_ids are dense integers 0..num_docs
    let mut doc_scores: Vec<f32> = vec![0.0; index.num_docs as usize];

    let search_terms = query.terms().iter().flat_map(|term| {
        index
            .fst
            .search(Levenshtein::new(term.as_str(), edit_distance).unwrap())
            .into_stream()
            .into_strs()
            .unwrap()
            .into_iter()
    });

    for term in search_terms {
        // Single lookup: get postings and derive doc_freq from length
        let Some(postings) = index.get_postings(&term) else {
            continue;
        };
        let doc_freq = postings.len() as u32;
        let idf = calculate_idf(index.num_docs, doc_freq);

        for posting in postings {
            let doc_length = index.doc_length(posting.doc_id).unwrap_or(0);
            let tf = calculate_tf(
                posting.term_freq,
                doc_length,
                index.avg_doc_length,
                keys.k1(),
                keys.b(),
            );

            doc_scores[posting.doc_id as usize] += idf * tf;
        }
    }

    let mut results = Vec::new();
    let mut cursor = batch.cursor();
    let mut doc_id: u32 = 0;

    // Invariant: cursor iterates keys in sorted order, matching doc_id order
    // because OrdValBuilder pushes keys in sorted order during batch construction.
    cursor.rewind_keys(batch);
    while cursor.key_valid(batch) {
        let score = doc_scores[doc_id as usize];
        if score > 0.0 {
            let key: K = cursor.key(batch).clone();

            while cursor.val_valid(batch) {
                let val: V = cursor.val(batch).clone();

                cursor.map_times(batch, |time, diff| {
                    results.push((
                        (key.clone(), val.clone(), Score(score)),
                        time.clone(),
                        diff.clone(),
                    ));
                });

                cursor.step_val(batch);
            }
        }
        cursor.step_key(batch);
        doc_id += 1;
    }

    results
}

/// Calculates the IDF (Inverse Document Frequency) component of BM25.
fn calculate_idf(num_docs: u32, doc_freq: u32) -> f32 {
    let n = num_docs as f32;
    let df = doc_freq as f32;
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// Calculates the TF (Term Frequency) component of BM25.
fn calculate_tf(term_freq: u32, doc_length: u32, avg_doc_length: f32, k1: f32, b: f32) -> f32 {
    if avg_doc_length == 0.0 {
        return 0.0;
    }
    let tf = term_freq as f32;
    let dl = doc_length as f32;
    (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avg_doc_length))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_idf_calculation() {
        // With N=10, df=2: ln((10 - 2 + 0.5) / (2 + 0.5) + 1) = ln(8.5/2.5 + 1) = ln(4.4)
        let idf = calculate_idf(10, 2);
        assert!((idf - 1.4816).abs() < 0.001);
    }
}
