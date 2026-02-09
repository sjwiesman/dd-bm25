use std::cmp::Ordering;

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

/// Calculates the IDF (Inverse Document Frequency) component of BM25.
pub(crate) fn calculate_idf(num_docs: u32, doc_freq: u32) -> f32 {
    let n = num_docs as f32;
    let df = doc_freq as f32;
    ((n - df + 0.5) / (df + 0.5) + 1.0).ln()
}

/// Calculates the TF (Term Frequency) component of BM25.
pub(crate) fn calculate_tf(
    term_freq: u32,
    doc_length: u32,
    avg_doc_length: f32,
    k1: f32,
    b: f32,
) -> f32 {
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
    fn test_score_ordering() {
        let a = Score(1.5);
        let b = Score(2.0);
        assert!(a < b);
        assert!(b > a);
        assert_eq!(Score(1.0), Score(1.0));
    }

    #[test]
    fn test_idf_calculation() {
        // With N=10, df=2: ln((10 - 2 + 0.5) / (2 + 0.5) + 1) = ln(8.5/2.5 + 1) = ln(4.4)
        let idf = calculate_idf(10, 2);
        assert!((idf - 1.4816).abs() < 0.001);
    }
}
