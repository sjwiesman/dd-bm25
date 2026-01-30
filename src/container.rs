use std::ops::Deref;

use differential_dataflow::trace::implementations::BatchContainer;
use timely::container::PushInto;

use crate::index::Bm25Index;
use crate::tokenize::Tokenize;

/// A batch container that maintains a BM25 inverted index over its keys.
#[derive(Debug, Clone)]
pub struct Bm25Container<K> {
    /// Standard key storage
    pub(crate) inner: Vec<K>,
    /// BM25 inverted index for full-text search
    pub(crate) index: Bm25Index,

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
            index: Bm25Index::default(),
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
}

impl<K: Tokenize> Bm25Container<K> {
    /// Builds the BM25 index from the current keys.
    /// Call this after all keys have been added.
    pub fn build_index(&mut self) {
        self.index = Bm25Index::build(self.inner.iter());
    }

    /// Returns a reference to the BM25 index.
    pub fn bm25_index(&self) -> &Bm25Index {
        &self.index
    }
}

impl<K> Deref for Bm25Container<K> {
    type Target = Vec<K>;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

impl<K> PushInto<K> for Bm25Container<K> {
    #[inline]
    fn push_into(&mut self, item: K) {
        self.inner.push(item);
    }
}

impl<K: Clone> PushInto<&K> for Bm25Container<K> {
    #[inline]
    fn push_into(&mut self, item: &K) {
        self.inner.push(item.clone());
    }
}

impl<K: Clone> PushInto<&&K> for Bm25Container<K> {
    #[inline]
    fn push_into(&mut self, item: &&K) {
        self.inner.push((*item).clone());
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
        self.index = Bm25Index::default();
    }

    fn with_capacity(size: usize) -> Self {
        let mut container = Self::new();
        container.inner.reserve(size);
        container
    }

    fn merge_capacity(cont1: &Self, cont2: &Self) -> Self {
        let mut result = Self::with_params(cont1.k1, cont1.b);
        result.inner.reserve(cont1.inner.len() + cont2.inner.len());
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
    use differential_dataflow::trace::implementations::BatchContainer;

    #[test]
    fn test_container_basic() {
        let mut container: Bm25Container<String> = Bm25Container::new();
        BatchContainer::push_own(&mut container, &String::from("hello world"));
        BatchContainer::push_own(&mut container, &String::from("foo bar"));
        container.build_index();

        assert_eq!(BatchContainer::len(&container), 2);
        assert_eq!(container.len(), 2);
        assert_eq!(BatchContainer::index(&container, 0), "hello world");
        assert_eq!(BatchContainer::index(&container, 1), "foo bar");
    }

    #[test]
    fn test_container_with_capacity() {
        let container: Bm25Container<String> = Bm25Container::with_capacity(100);
        assert_eq!(BatchContainer::len(&container), 0);
    }

    #[test]
    fn test_container_merge_capacity() {
        let mut cont1: Bm25Container<String> = Bm25Container::new();
        BatchContainer::push_own(&mut cont1, &String::from("hello world"));
        BatchContainer::push_own(&mut cont1, &String::from("foo bar"));
        cont1.build_index();

        let mut cont2: Bm25Container<String> = Bm25Container::new();
        BatchContainer::push_own(&mut cont2, &String::from("hello baz"));
        BatchContainer::push_own(&mut cont2, &String::from("qux quux"));
        cont2.build_index();

        let merged = Bm25Container::merge_capacity(&cont1, &cont2);

        // merge_capacity should return an empty container with reserved capacity
        assert_eq!(BatchContainer::len(&merged), 0);
        assert_eq!(merged.len(), 0);

        // Verify capacity was reserved (at least enough for both containers)
        assert!(merged.inner.capacity() >= cont1.len() + cont2.len());

        // Verify BM25 parameters are preserved from cont1
        assert_eq!(merged.k1(), cont1.k1());
        assert_eq!(merged.b(), cont1.b());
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
        BatchContainer::push_own(&mut container, &String::from("hello world"));
        container.build_index();

        assert_eq!(BatchContainer::len(&container), 1);
        assert_eq!(container.len(), 1);

        BatchContainer::clear(&mut container);

        assert_eq!(BatchContainer::len(&container), 0);
        assert_eq!(container.len(), 0);
    }
}
