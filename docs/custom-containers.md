# Custom Containers in Differential Dataflow

This document describes the pattern for implementing custom containers in differential dataflow arrangements, using dictionary encoding as a concrete example.

## Overview

Differential dataflow stores indexed data in **arrangements** - persistent, incrementally-maintained indices. The storage layer is fully pluggable through a layered trait system:

```
┌─────────────────────────────────────────────────────┐
│                      Spine                          │  Trace management, batch merging
├─────────────────────────────────────────────────────┤
│              OrdValBatch / OrdKeyBatch              │  Immutable batch of updates
├─────────────────────────────────────────────────────┤
│                      Layout                         │  Strategy: which containers to use
├─────────────────────────────────────────────────────┤
│   KeyContainer │ ValContainer │ TimeContainer │ ... │  BatchContainer implementations
└─────────────────────────────────────────────────────┘
```

This separation allows custom storage formats without modifying arrangement logic.

---

## Core Traits

### 1. `BatchContainer` - The Storage Abstraction

`BatchContainer` is the foundational trait - a specialized `Vec<T>` that supports zero-copy reads:

```rust
pub trait BatchContainer: 'static {
    /// Owned version of stored items (for cloning out)
    type Owned: Clone + Ord;

    /// Zero-copy reference type returned by index()
    type ReadItem<'a>: Copy + Ord where Self: 'a;

    // Construction
    fn with_capacity(size: usize) -> Self;
    fn merge_capacity(cont1: &Self, cont2: &Self) -> Self;

    // Mutation
    fn push_ref(&mut self, item: Self::ReadItem<'_>);
    fn push_own(&mut self, item: &Self::Owned);
    fn clear(&mut self);

    // Access
    fn index(&self, index: usize) -> Self::ReadItem<'_>;
    fn len(&self) -> usize;

    // Conversions
    fn into_owned(item: Self::ReadItem<'_>) -> Self::Owned;
    fn clone_onto(item: Self::ReadItem<'_>, other: &mut Self::Owned);
    fn reborrow<'short, 'long: 'short>(item: Self::ReadItem<'long>) -> Self::ReadItem<'short>;
}
```

**Key design points:**
- `ReadItem<'a>` enables zero-copy access - can return references into compressed data
- `merge_capacity` is called when combining batches, enabling merge-aware optimization
- Separation of `Owned` vs `ReadItem` allows lazy decoding

### 2. `Layout` - The Strategy Pattern

`Layout` specifies which container types to use for each data category:

```rust
pub trait Layout {
    type KeyContainer: BatchContainer;
    type ValContainer: BatchContainer;
    type TimeContainer: BatchContainer;
    type DiffContainer: BatchContainer;
    type OffsetContainer: BatchContainer<ReadItem<'_> = usize>;
}
```

This decouples storage choices from batch logic. You can mix custom and standard containers:

```rust
struct MyLayout;
impl Layout for MyLayout {
    type KeyContainer = DictionaryContainer;  // Custom
    type ValContainer = Vec<Val>;             // Standard
    type TimeContainer = Vec<Time>;           // Standard
    type DiffContainer = Vec<Diff>;           // Standard
    type OffsetContainer = OffsetList;        // Optimized offset storage
}
```

### 3. `Builder` - Batch Construction

Builders construct immutable batches from streams of updates:

```rust
pub trait Builder {
    type Input;                    // Input chunk type
    type Time: Timestamp;          // Timestamp type
    type Output;                   // Resulting batch type

    fn with_capacity(keys: usize, vals: usize, upds: usize) -> Self;
    fn push(&mut self, chunk: &mut Self::Input);
    fn done(self, description: Description<Self::Time>) -> Self::Output;

    /// Seal a chain of update batches into a single immutable batch
    fn seal(
        chain: &mut Vec<Self::Input>,
        description: Description<Self::Time>,
    ) -> Self::Output;
}
```

**`seal()` is the critical hook** - it's called when finalizing a batch, giving you access to all data for analysis and compression before the batch becomes immutable.

### 4. `Batch` - Immutable Update Collections

```rust
pub trait Batch {
    type Merger;  // For incremental merging

    fn empty(lower: Antichain<T>, upper: Antichain<T>) -> Self;
    fn begin_merge(&self, other: &Self) -> Self::Merger;
}
```

Key implementations:
- `OrdValBatch<L>`: Three-level hierarchy (Key → Value → (Time, Diff))
- `OrdKeyBatch<L>`: Two-level hierarchy (Key → (Time, Diff))

---

## Integration Pattern

### Step 1: Implement `BatchContainer`

```rust
pub struct MyContainer {
    // Your storage format
    inner: Vec<u8>,
    // Optional: encoding metadata
    codec: Option<MyCodec>,
}

impl BatchContainer for MyContainer {
    type Owned = MyType;
    type ReadItem<'a> = MyRef<'a>;

    fn with_capacity(size: usize) -> Self {
        Self {
            inner: Vec::with_capacity(size),
            codec: None,
        }
    }

    fn merge_capacity(cont1: &Self, cont2: &Self) -> Self {
        // Opportunity to combine encoding metadata from both inputs
        Self {
            inner: Vec::with_capacity(cont1.len() + cont2.len()),
            codec: MyCodec::merge(&cont1.codec, &cont2.codec),
        }
    }

    fn index(&self, index: usize) -> Self::ReadItem<'_> {
        // Decode on access (can be lazy)
        self.codec.decode(self.inner.get(index))
    }

    fn push_ref(&mut self, item: Self::ReadItem<'_>) {
        // Encode on insert
        self.codec.encode(item, &mut self.inner);
    }

    // ... remaining methods
}
```

### Step 2: Create a Layout

```rust
struct MyLayout<U: Update> {
    _phantom: PhantomData<U>,
}

impl<U: Update> Layout for MyLayout<U> {
    type KeyContainer = MyContainer;
    type ValContainer = MyContainer;
    type TimeContainer = Vec<U::Time>;
    type DiffContainer = Vec<U::Diff>;
    type OffsetContainer = OffsetList;
}
```

### Step 3: Custom Builder (Optional but Powerful)

For compression schemes that need global analysis:

```rust
pub struct MyBuilder<T, R> {
    inner: OrdValBuilder<MyLayout<...>, ...>,
}

impl<T, R> Builder for MyBuilder<T, R> {
    type Input = Vec<((Key, Val), T, R)>;
    type Output = OrdValBatch<MyLayout<...>>;

    fn seal(
        chain: &mut Vec<Self::Input>,
        description: Description<T>,
    ) -> Self::Output {
        // PHASE 1: Analyze all data to build encoding
        let codec = analyze_and_build_codec(chain);

        // PHASE 2: Build with the codec
        let mut builder = Self::with_capacity(...);
        builder.inner.result.keys.codec = Some(codec);

        for chunk in chain.drain(..) {
            builder.push(&mut chunk);
        }

        builder.done(description)
    }
}
```

### Step 4: Wire Up the Spine

```rust
type MySpine<T, R> = Spine<
    Rc<OrdValBatch<MyLayout<((Key, Val), T, R)>>>
>;

type MyBatcher<T, R> = KeyValBatcher<Key, Val, T, R>;
type MyBuilder<T, R> = RcBuilder<MyCustomBuilder<T, R>>;
```

---

## Example: Dictionary Encoding

Dictionary encoding replaces frequently-occurring values with short codes. This is effective when:
- Data has repeated values (low cardinality columns)
- Values are larger than the code size
- Access patterns tolerate decode overhead

### Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DatumContainer                           │
├─────────────────────────────────────────────────────────────────┤
│  codec: Option<ColumnsCodec>   ← Per-column encoding metadata   │
│  inner: BytesContainer         ← Encoded byte storage           │
│  staging: Vec<u8>              ← Temporary encode buffer        │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                        ColumnsCodec                             │
├─────────────────────────────────────────────────────────────────┤
│  columns: Vec<DictionaryCodec>  ← One codec per column          │
└─────────────────────────────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────┐
│                       DictionaryCodec                           │
├─────────────────────────────────────────────────────────────────┤
│  encode: BTreeMap<Vec<u8>, u8>  ← Value → Code mapping          │
│  decode: BytesMap               ← Code → Value mapping          │
│  stats: MisraGries<Vec<u8>>     ← Heavy-hitter tracking         │
└─────────────────────────────────────────────────────────────────┘
```

### Key Insight: Finding Unused Byte Tags

Row-encoded data uses specific byte values as type tags. The dictionary exploits **unused tag values** as dictionary references:

```rust
fn new_from(stats: impl IntoIterator<Item = &Self>) -> Self {
    // Collect observed tags across all data
    let mut tags_used: [u64; 4] = [0; 4];  // Bitmap of used tags
    let mut popular_values = MisraGries::default();

    for stat in stats {
        // Track which byte values appear as type tags
        tags_used[0] |= stat.tags[0];
        tags_used[1] |= stat.tags[1];
        // ...

        // Track popular values
        for (value, count) in stat.heavy_hitters() {
            popular_values.update(value, count);
        }
    }

    // Assign unused tags to popular values
    let mut encode = BTreeMap::new();
    let mut decode = BytesMap::default();

    for tag in 0..=255u8 {
        if is_tag_unused(tag, &tags_used) {
            if let Some((value, _)) = popular_values.next() {
                encode.insert(value.clone(), tag);
                decode.push(Some(&value));
            }
        } else {
            decode.push(None);  // Tag is used for actual data
        }
    }

    Self { encode, decode, ... }
}
```

### Encoding Flow

```rust
fn encode(&mut self, value: &[u8], output: &mut Vec<u8>) {
    // Track statistics for future batches
    self.stats.insert(value.to_owned());
    self.track_tag(value[0]);

    // If value is in dictionary, emit single byte
    if let Some(&code) = self.encode.get(value) {
        output.push(code);
    } else {
        // Otherwise emit verbatim
        output.extend(value);
    }
}
```

### Decoding Flow

```rust
fn decode<'a>(&'a self, data: &'a [u8]) -> DecodeIter<'a> {
    DecodeIter { codec: self, data }
}

impl<'a> Iterator for DecodeIter<'a> {
    type Item = &'a [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.data.is_empty() {
            return None;
        }

        let tag = self.data[0];

        // Check if tag is a dictionary reference
        if let Some(value) = self.codec.decode.get(tag as usize) {
            self.data = &self.data[1..];
            Some(value)
        } else {
            // Parse actual datum to find its extent
            let len = datum_length(self.data);
            let (value, rest) = self.data.split_at(len);
            self.data = rest;
            Some(value)
        }
    }
}
```

### Heavy-Hitter Detection: Misra-Gries Algorithm

To identify popular values without storing all values, use the Misra-Gries streaming algorithm:

```rust
pub struct MisraGries<T> {
    inner: Vec<(T, usize)>,  // (value, count) pairs
}

impl<T: Ord> MisraGries<T> {
    pub fn insert(&mut self, element: T) {
        self.inner.push((element, 1));

        // When buffer is full, consolidate and evict
        if self.inner.len() == self.inner.capacity() {
            self.tidy();
        }
    }

    fn tidy(&mut self) {
        // Sort and consolidate duplicates
        consolidate(&mut self.inner);
        self.inner.sort_by(|a, b| b.1.cmp(&a.1));  // Descending by count

        // Keep top k, subtract minimum count from all
        let k = self.inner.capacity() / 2;
        if self.inner.len() > k {
            let min_count = self.inner[k].1;
            self.inner.truncate(k);
            for (_, count) in &mut self.inner {
                *count = count.saturating_sub(min_count);
            }
            self.inner.retain(|(_, c)| *c > 0);
        }
    }

    pub fn done(self) -> Vec<(T, usize)> {
        // Final consolidation and sort by frequency
        // ...
    }
}
```

**Guarantee**: After n insertions with capacity k, only elements appearing > n/k times are retained.

### Seal: Where It All Comes Together

```rust
fn seal(
    chain: &mut Vec<Self::Input>,
    description: Description<T>,
) -> Self::Output {
    // PHASE 1: Build codec from statistics
    let codec = if DICTIONARY_COMPRESSION.load(Ordering::Relaxed) {
        let mut stats = ColumnsCodec::default();

        // Pass 1: Gather statistics
        for batch in chain.iter() {
            for ((key, val), _, _) in batch.iter() {
                stats.encode(key.columns(), &mut scratch);
                stats.encode(val.columns(), &mut scratch);
            }
        }

        // Build optimized codec from statistics
        Some(ColumnsCodec::new_from([&stats]))
    } else {
        None
    };

    // PHASE 2: Build batch with codec
    let mut builder = Self::with_capacity(...);
    builder.result.keys.codec = codec.clone();
    builder.result.vals.codec = codec;

    for chunk in chain.drain(..) {
        builder.push(&mut chunk);
    }

    builder.done(description)
}
```

### Merge Handling

When merging batches, combine their dictionaries:

```rust
fn merge_capacity(cont1: &Self, cont2: &Self) -> Self {
    let codec = match (&cont1.codec, &cont2.codec) {
        (Some(c1), Some(c2)) => {
            // Build new codec from combined statistics
            Some(ColumnsCodec::new_from([c1, c2]))
        }
        // If either lacks a codec, disable compression
        _ => None,
    };

    Self {
        codec,
        inner: BytesContainer::merge_capacity(&cont1.inner, &cont2.inner),
        staging: Vec::new(),
    }
}
```

---

## What Custom Containers Unlock

| Capability | Description |
|------------|-------------|
| **Memory Compression** | Dictionary, run-length, delta encoding |
| **Zero-Copy Access** | `ReadItem<'a>` can reference into compressed data |
| **Lazy Decoding** | Only decode values that are actually accessed |
| **Merge-Aware Optimization** | `merge_capacity` enables building optimal encodings from combined inputs |
| **Domain-Specific Formats** | Columnar layouts, cache-friendly structures |
| **Pluggable Backends** | Memory-mapped files, GPU-friendly layouts |

---

## Summary

The custom container pattern in differential dataflow provides:

1. **`BatchContainer`** - Define your storage format with zero-copy read support
2. **`Layout`** - Compose containers into a storage strategy
3. **`Builder::seal()`** - Hook for global analysis before batch finalization
4. **`merge_capacity()`** - Opportunity to optimize across batch merges

Dictionary encoding demonstrates the pattern by:
- Using `seal()` to analyze all data and build frequency statistics
- Exploiting unused byte values as compression codes
- Implementing lazy decoding in the `ReadItem` iterator
- Combining dictionaries during batch merges

The key insight is that batches are **immutable once sealed**, so all compression decisions happen at `seal()` time with full visibility into the batch contents.
