//! The merges of `SentencePiece` vocabularies.
//!
//! `SentencePiece` gives every piece a score. It joins two neighbors whenever
//! their union is a piece, beginning with the union of the highest score. GGUF
//! files contain the scores. Hugging Face's tokenizer wants the list of all
//! pairs that may be joined instead, ordered by their priority.
//!
//! [`merges`] derives this list as Transformers 5.2 does
//! (`tokenization_utils_base.py::generate_merges`): the unions with a higher
//! score come first, then those with a longer left part, and then those with a
//! longer right part, where lengths count characters. The list of Gemma 4,
//! which its files contain instead of scores, has the same order.

use tokenizers::models::bpe::Merges;

/// Longest piece, in bytes, that is searched for its parts.
///
/// The effort grows with the square of the length. The longest pieces of
/// published vocabularies are runs of 31 spaces, which take 93 bytes.
const MAX_PIECE_BYTES: usize = 256;

/// Largest number of merges that are derived; Gemma has about half a million.
const MAX_MERGES: usize = 1 << 21;

/// Two neighbors that may be joined.
struct Pair<'a> {
    /// The piece that results.
    union: &'a str,
    /// Length of the left part in bytes.
    split: usize,
    /// Length of the left part in characters.
    left: usize,
    /// Length of the right part in characters.
    right: usize,
    /// Score of the union.
    score: f32,
}

/// Lists all pairs that may be joined, the first of them with priority.
///
/// `pieces` are the possible unions with their scores, in the order of their
/// numbers; an infinite score puts a union before all others. `is_piece` tells
/// whether a text is a piece at all.
///
/// # Errors
///
/// Describes the reason when a piece is too long, there are too many pairs, or
/// the scores define no order. The latter are files whose converter only had
/// the finished `tokenizer.json` and wrote the same score everywhere.
pub(super) fn merges<'a>(
    pieces: impl IntoIterator<Item = (&'a str, f32)>,
    is_piece: impl Fn(&str) -> bool,
) -> Result<Merges, String> {
    let mut pairs = Vec::new();
    for (union, score) in pieces {
        if union.len() > MAX_PIECE_BYTES {
            return Err(format!(
                "a piece has {} bytes, but at most {MAX_PIECE_BYTES} are supported",
                union.len()
            ));
        }
        let characters = union.chars().count();
        for (left, (split, _)) in union.char_indices().enumerate().skip(1) {
            let (first, second) = union.split_at(split);
            if is_piece(first) && is_piece(second) {
                pairs.push(Pair {
                    union,
                    split,
                    left,
                    right: characters - left,
                    score,
                });
            }
        }
        if pairs.len() > MAX_MERGES {
            return Err(format!("it has more than {MAX_MERGES} merges"));
        }
    }
    if unordered(&pairs) {
        return Err("all its scores are equal, so that the order of the merges is lost".into());
    }
    pairs.sort_by(|a, b| {
        let score = b.score.total_cmp(&a.score);
        score.then(b.left.cmp(&a.left)).then(b.right.cmp(&a.right))
    });
    Ok(pairs
        .iter()
        .map(|pair| {
            let (left, right) = pair.union.split_at(pair.split);
            (left.to_owned(), right.to_owned())
        })
        .collect())
}

/// Whether several unions have a finite score, but all of them the same.
fn unordered(pairs: &[Pair]) -> bool {
    let scores = pairs.iter().map(|pair| pair.score);
    let mut finite = scores.filter(|score| score.is_finite());
    let Some(first) = finite.next() else {
        return false;
    };
    let mut others = finite.peekable();
    others.peek().is_some() && others.all(|score| score == first)
}

#[cfg(test)]
#[path = "pieces_tests.rs"]
mod tests;
