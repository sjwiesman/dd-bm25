use std::ops::Deref;

use differential_dataflow::trace::implementations::BatchContainer;

use crate::index::Bm25Index;
use crate::search::{Query, SearchResult};
use crate::tokenize::Tokenize;

/// A batch container that maintains a BM25 inverted index over its keys.
#[derive(Debug, Clone)]
pub struct Bm25Container<K> {
    /// Standard key storage
    inner: Vec<K>,
    /// BM25 inverted index for full-text search
    index: Bm25Index,
    /// BM25 k1 parameter (term frequency saturation)
    k1: f32,
    /// BM25 b parameter (document length normalization)
    b: f32,
}

impl<K> Default for Bm25Container<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> Bm25Container<K> {
    /// Creates a new empty container with default BM25 parameters.
    pub fn new() -> Self {
        Self::with_params(1.2, 0.75)
    }

    /// Creates a new empty container with custom BM25 parameters.
    pub fn with_params(k1: f32, b: f32) -> Self {
        Bm25Container {
            inner: Vec::new(),
            index: Bm25Index::new(),
            k1,
            b,
        }
    }

    /// Returns the BM25 k1 parameter.
    pub fn k1(&self) -> f32 {
        self.k1
    }

    /// Returns the BM25 b parameter.
    pub fn b(&self) -> f32 {
        self.b
    }

    /// Returns a reference to the BM25 index.
    pub fn bm25_index(&self) -> &Bm25Index {
        &self.index
    }

    /// Returns the number of documents in the container.
    pub fn num_docs(&self) -> u32 {
        self.index.num_docs
    }
}

impl<K: Tokenize> Bm25Container<K> {
    /// Builds the BM25 index from the current keys.
    /// Call this after all keys have been added.
    pub fn build_index(&mut self) {
        self.index = Bm25Index::build(self.inner.iter());
    }
}

impl<K: Tokenize + Clone + Ord + 'static> Bm25Container<K> {
    /// Searches the index and returns the top-k results.
    pub fn search(&self, query: &Query, top_k: usize) -> Vec<SearchResult<&K>> {
        crate::search::search(self, query, top_k)
    }
}

impl<K> Deref for Bm25Container<K> {
    type Target = Vec<K>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<K: Clone + Ord + Tokenize + 'static> BatchContainer for Bm25Container<K> {
    type Owned = K;
    type ReadItem<'a> = &'a K;

    #[inline(always)]
    fn into_owned<'a>(item: Self::ReadItem<'a>) -> Self::Owned {
        item.clone()
    }

    #[inline(always)]
    fn clone_onto<'a>(item: Self::ReadItem<'a>, other: &mut Self::Owned) {
        other.clone_from(item);
    }

    fn reborrow<'b, 'a: 'b>(item: Self::ReadItem<'a>) -> Self::ReadItem<'b> {
        item
    }

    fn push_ref(&mut self, item: Self::ReadItem<'_>) {
        self.inner.push(item.clone());
    }

    fn push_own(&mut self, item: &Self::Owned) {
        self.inner.push(item.clone());
    }

    fn clear(&mut self) {
        self.inner.clear();
        self.index = Bm25Index::new();
    }

    fn with_capacity(size: usize) -> Self {
        let mut container = Self::new();
        container.inner.reserve(size);
        container
    }

    fn merge_capacity(cont1: &Self, cont2: &Self) -> Self {
        let mut result = Self::with_params(cont1.k1, cont1.b);
        result.inner.reserve(cont1.inner.len() + cont2.inner.len());

        // Copy all keys from both containers
        result.inner.extend(cont1.inner.iter().cloned());
        result.inner.extend(cont2.inner.iter().cloned());

        // Merge the indexes with proper doc_id offset
        result.index = cont1.index.merge(&cont2.index);

        result
    }

    fn index(&self, index: usize) -> Self::ReadItem<'_> {
        &self.inner[index]
    }

    fn len(&self) -> usize {
        self.inner.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_container_basic() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("hello world"));
        container.push_own(&String::from("foo bar"));
        container.build_index();

        assert_eq!(container.len(), 2);
        assert_eq!(container.num_docs(), 2);
        assert_eq!(container.index(0), "hello world");
        assert_eq!(container.index(1), "foo bar");
    }

    #[test]
    fn test_container_with_capacity() {
        let container: Bm25Container<String> = Bm25Container::with_capacity(100);
        assert_eq!(container.len(), 0);
    }

    #[test]
    fn test_container_merge() {
        let mut cont1: Bm25Container<String> = Bm25Container::new();
        cont1.push_own(&String::from("hello world"));
        cont1.push_own(&String::from("foo bar"));
        cont1.build_index();

        let mut cont2: Bm25Container<String> = Bm25Container::new();
        cont2.push_own(&String::from("hello baz"));
        cont2.push_own(&String::from("qux quux"));
        cont2.build_index();

        let merged = Bm25Container::merge_capacity(&cont1, &cont2);

        assert_eq!(merged.len(), 4);
        assert_eq!(merged.num_docs(), 4);

        // Verify keys
        assert_eq!(merged.index(0), "hello world");
        assert_eq!(merged.index(1), "foo bar");
        assert_eq!(merged.index(2), "hello baz");
        assert_eq!(merged.index(3), "qux quux");

        // Verify index merged correctly
        assert_eq!(merged.bm25_index().doc_frequency("hello"), 2);
    }

    #[test]
    fn test_bm25_params() {
        let container: Bm25Container<String> = Bm25Container::with_params(1.5, 0.8);
        assert_eq!(container.k1(), 1.5);
        assert_eq!(container.b(), 0.8);
    }

    #[test]
    fn test_clear() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        container.push_own(&String::from("hello world"));
        container.build_index();

        assert_eq!(container.len(), 1);
        assert_eq!(container.num_docs(), 1);

        container.clear();

        assert_eq!(container.len(), 0);
        assert_eq!(container.num_docs(), 0);
    }
}
