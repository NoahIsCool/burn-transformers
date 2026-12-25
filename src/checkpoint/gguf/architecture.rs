//! Import rules: what each GGUF architecture is in this crate's families.
//!
//! llama.cpp's converters translate a Hugging Face checkpoint in three ways.
//! They rename tensors, they rewrite some of them for the runtime (permuted
//! rows, shifted norms, merged experts), and they store the configuration
//! under other names, dropping what the runtime takes for granted. One
//! [`Architecture`] undoes all of that for one value of `general.architecture`:
//!
//! - `configure` reads the metadata through [`Fields`] and writes the text of
//!   the `config.json` that the converter started from, so that the family's
//!   own configuration parser and validation apply. An entry that it does not
//!   read is an error: nothing about the model is dropped silently. A setting
//!   that the converter dropped gets the value that llama.cpp uses, and
//!   [`Fields::assume`] names it for the report.
//! - `rules` say, for every stored tensor, which original tensor(s) it belongs
//!   to and how its elements map there. A stored tensor without a rule keeps
//!   its GGUF name, which the strict load plan then reports as unexpected.
//!
//! # Adding an architecture
//!
//! Write one [`Architecture`] in a module below and list it in
//! [`ARCHITECTURES`]. A [`Rule`] names the stored tensor, the original one, and
//! a builder. The builders in this file cover the usual rewrites; an unusual
//! one is a function from [`Stored`] to [`Piece`]s next to its architecture.
//! Verify the rules against a file written by the official converter
//! (`scripts/generate_gguf_model_goldens.py`). With `--sweep` the same script
//! changes every setting of the original configuration. If the file stays the
//! same, the converter drops the setting. Then the rules must assume it, unless
//! something else in the file reveals it or no model computes with it, and the
//! script fails until the case says which of the three holds.

mod decoder;
mod deepseek2;
mod fields;
mod gemma;
mod gpt_oss;
mod llama;
mod muse_glimmer;
mod nemotron_h;
mod qwen35;
mod qwen3_moe;

pub(super) use fields::Fields;
pub(crate) use fields::shortest_decimal;

use serde_json::{Map, Value};

use super::placement::{Axis, Placement};
use crate::checkpoint::Result;

/// Every architecture that can be imported.
pub(super) const ARCHITECTURES: &[Architecture] = &[
    llama::LLAMA,
    llama::QWEN2,
    llama::QWEN3,
    llama::SMOLLM3,
    llama::OLMO2,
    qwen3_moe::QWEN3_MOE,
    gemma::GEMMA2,
    gemma::GEMMA3,
    gpt_oss::GPT_OSS,
    deepseek2::DEEPSEEK2,
    qwen35::QWEN35,
    nemotron_h::NEMOTRON_H,
    nemotron_h::NEMOTRON_H_MOE,
    muse_glimmer::MUSE_GLIMMER,
];

/// Import rules of one GGUF architecture.
pub(super) struct Architecture {
    /// Value of `general.architecture`.
    pub(super) name: &'static str,
    /// Translates the metadata.
    pub(super) configure: fn(&mut Fields<'_>) -> Result<Configured>,
    /// Rules for the model's tensors, tried in order.
    pub(super) rules: &'static [&'static [Rule]],
    /// Rules for blocks after the model's own, which form a draft head.
    ///
    /// Their block numbers count from the first draft block.
    pub(super) draft_rules: &'static [Rule],
}

impl Architecture {
    /// Finds an architecture by its GGUF name.
    pub(super) fn named(name: &str) -> Option<&'static Self> {
        ARCHITECTURES
            .iter()
            .find(|architecture| architecture.name == name)
    }

    /// Lists the names of all architectures, for diagnostics.
    pub(super) fn names() -> String {
        let names: Vec<_> = ARCHITECTURES.iter().map(|entry| entry.name).collect();
        names.join(", ")
    }

    /// Finds the rule for a stored tensor and what its placeholders stand for.
    pub(super) fn rule<'n>(
        &self,
        geometry: &Geometry,
        stored: &'n str,
    ) -> Option<(&'static Rule, Placeholders<'n>)> {
        let find = |rules: &'static [Rule], first_block: u64, blocks: u64| {
            rules.iter().find_map(|rule| {
                let mut found = match_name(rule.stored, stored)?;
                found.block = found.block.checked_sub(first_block)?;
                (found.block < blocks).then_some((rule, found))
            })
        };
        self.rules
            .iter()
            .find_map(|rules| find(rules, 0, geometry.layers.max(1)))
            .or_else(|| find(self.draft_rules, geometry.layers, geometry.draft_layers))
    }

    /// Whether a rule could produce an original tensor with this name.
    pub(super) fn produces(&self, name: &str) -> bool {
        self.rules
            .iter()
            .copied()
            .chain([self.draft_rules])
            .flatten()
            .flat_map(|rule| rule.original)
            .any(|original| match_name(original, name).is_some())
    }
}

/// Result of translating the metadata.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Configured {
    /// The model's `config.json`, without token IDs.
    pub(super) config: Map<String, Value>,
    /// Sizes that the tensor rules use.
    pub(super) geometry: Geometry,
}

/// Sizes that the tensor rules need; zero where an architecture has none.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct Geometry {
    /// Blocks of the model itself.
    pub(super) layers: u64,
    /// Blocks after them, which form a draft head.
    pub(super) draft_layers: u64,
    /// Query heads.
    pub(super) heads: u64,
    /// Key and value heads.
    pub(super) key_value_heads: u64,
    /// Width of one query head and of one key head.
    pub(super) head_width: u64,
    /// Width of one value head.
    pub(super) value_width: u64,
    /// Leading part of a key head that takes no position information.
    pub(super) unrotated_width: u64,
    /// Routed experts of a mixture layer.
    pub(super) experts: u64,
    /// Query and key heads of linear-attention layers.
    pub(super) linear_heads: u64,
    /// Width of one of them.
    pub(super) linear_head_width: u64,
    /// Value heads of linear-attention layers.
    pub(super) linear_value_heads: u64,
    /// Width of one of them.
    pub(super) linear_value_width: u64,
}

/// How one stored tensor maps to original ones.
pub(super) struct Rule {
    /// Name in the GGUF file. `#` stands for the block number and a final `*`
    /// for `weight` or `bias`.
    pub(super) stored: &'static str,
    /// Original names, in the order that the builder expects. `#` and `*`
    /// repeat what they matched, and `%` stands for the number of an expert.
    pub(super) original: &'static [&'static str],
    /// Computes the pieces of the stored tensor.
    pub(super) build: Build,
}

/// Computes where the elements of a stored tensor belong.
///
/// No pieces means that `configure` consumed the tensor. An error text says
/// which property of the tensor does not fit the metadata.
pub(super) type Build = fn(&Stored<'_>) -> Pieces;

/// Result of a [`Build`] function.
pub(super) type Pieces = std::result::Result<Vec<Piece>, String>;

/// Writes one rule of a table.
const fn rule(stored: &'static str, original: &'static [&'static str], build: Build) -> Rule {
    Rule {
        stored,
        original,
        build,
    }
}

/// A run of a stored tensor's elements that belongs to one original tensor.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct Piece {
    /// Name of the original tensor.
    pub(super) name: String,
    /// Row-major shape of the original tensor.
    pub(super) shape: Vec<u64>,
    /// What the converter did to the values.
    pub(super) change: ValueChange,
    /// Position of the run's first element in the stored tensor.
    pub(super) begin: u64,
    /// Where the run's elements belong in the original tensor.
    pub(super) placement: Placement,
}

/// A change that a converter applied to values, named by its inverse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ValueChange {
    /// The values are those of the original.
    None,
    /// The converter stored `1 + w`.
    ///
    /// `w` is recovered as the F32 difference, which is exact for `1 + w` of
    /// at least one half. Evaluating `1 + w` then gives the stored scale again.
    /// What the converter's own sum rounded away stays lost: the last bits of a
    /// small `w`, and the sign of a zero.
    SubtractOne,
    /// The converter stored `-exp(w)`.
    ///
    /// `w` is recovered as `ln(-x)`, computed in F64 and rounded to F32. The
    /// stored exponential was itself rounded, so `w` can differ from the
    /// original by an amount of that size.
    LogOfNegated,
}

impl ValueChange {
    /// Restores the original value.
    pub(super) fn restore(self, stored: f32) -> f32 {
        match self {
            Self::None => stored,
            Self::SubtractOne => stored - 1.0,
            Self::LogOfNegated => (-f64::from(stored)).ln() as f32,
        }
    }
}

/// What the placeholders of a rule's stored name matched.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct Placeholders<'a> {
    /// Block number, or zero in names without one.
    pub(super) block: u64,
    /// `weight` or `bias`, or empty in names without a final `*`.
    pub(super) suffix: &'a str,
}

/// A stored tensor as a [`Build`] function sees it.
pub(super) struct Stored<'a> {
    /// Row-major shape in the file, without leading dimensions of one.
    pub(super) shape: &'a [u64],
    /// Sizes of the model.
    pub(super) geometry: &'a Geometry,
    /// Original names of the rule, with their placeholders.
    pub(super) original: &'static [&'static str],
    /// What the placeholders matched.
    pub(super) found: Placeholders<'a>,
}

impl Stored<'_> {
    /// Returns the original name with the given index, for the given expert.
    fn name(&self, index: usize, expert: u64) -> String {
        let template = self.original.get(index).copied().unwrap_or_default();
        let parts: Vec<_> = template
            .split('.')
            .map(|part| match part {
                "#" => self.found.block.to_string(),
                "%" => expert.to_string(),
                "*" => self.found.suffix.to_owned(),
                other => other.to_owned(),
            })
            .collect();
        parts.join(".")
    }

    /// Returns the given number of dimensions, the missing leading ones being 1.
    fn dimensions<const RANK: usize>(&self) -> std::result::Result<[u64; RANK], String> {
        let missing = RANK.checked_sub(self.shape.len()).ok_or_else(|| {
            format!(
                "{RANK} dimensions expected, but its shape is {:?}",
                self.shape
            )
        })?;
        let mut dimensions = [1; RANK];
        dimensions[missing..].copy_from_slice(self.shape);
        Ok(dimensions)
    }

    /// Checks the number of rows and returns the shape of one row.
    ///
    /// Of a matrix with a single row, only the shape of that row is known.
    fn row_shape(&self, rows: u64) -> std::result::Result<&[u64], String> {
        match self.shape {
            [first, row @ ..] if *first == rows => Ok(row),
            row if rows == 1 => Ok(row),
            shape => Err(format!(
                "its shape is {shape:?}, but {rows} rows are expected"
            )),
        }
    }

    /// Returns the number of rows and the number of elements in each.
    ///
    /// Everything after the first dimension counts as the row, so weights and
    /// their biases are handled alike.
    fn rows(&self) -> std::result::Result<(u64, u64), String> {
        let (&rows, rest) = self
            .shape
            .split_first()
            .ok_or("it has no dimensions".to_owned())?;
        Ok((rows, rest.iter().product()))
    }

    /// Describes one piece under the original name with the given index.
    fn piece(&self, index: usize, shape: Vec<u64>, begin: u64, axes: &[Axis]) -> Pieces {
        self.piece_at(self.name(index, 0), shape, begin, 0, axes)
            .map(|piece| vec![piece])
    }

    /// Describes one piece whose first element belongs at `offset`.
    fn piece_at(
        &self,
        name: String,
        shape: Vec<u64>,
        begin: u64,
        offset: u64,
        axes: &[Axis],
    ) -> std::result::Result<Piece, String> {
        let placement = Placement::new(offset, axes)
            .ok_or_else(|| format!("its elements cannot be placed in {name} {shape:?}"))?;
        Ok(Piece {
            name,
            shape,
            change: ValueChange::None,
            begin,
            placement,
        })
    }
}

// Builders for the usual rewrites.

/// The converter only renamed the tensor.
fn same(stored: &Stored<'_>) -> Pieces {
    let elements = stored.shape.iter().product();
    stored.piece(0, stored.shape.to_vec(), 0, &[Axis::new(elements, 1)])
}

/// The converter added or removed dimensions of size one or split a vector.
fn vector(stored: &Stored<'_>) -> Pieces {
    let elements = stored.shape.iter().product();
    stored.piece(0, vec![elements], 0, &[Axis::new(elements, 1)])
}

/// The converter dropped the channel dimension of a depthwise convolution.
fn convolution(stored: &Stored<'_>) -> Pieces {
    let [channels, kernel] = stored.dimensions()?;
    let shape = vec![channels, 1, kernel];
    stored.piece(0, shape, 0, &[Axis::new(channels * kernel, 1)])
}

/// The converter stored a zero-centred norm scale `w` as `1 + w`.
fn shifted(stored: &Stored<'_>) -> Pieces {
    changed(same(stored), ValueChange::SubtractOne)
}

/// Sets the value change of every piece.
fn changed(pieces: Pieces, change: ValueChange) -> Pieces {
    let mut pieces = pieces?;
    for piece in &mut pieces {
        piece.change = change;
    }
    Ok(pieces)
}

/// The tensor only carries values that `configure` moved to the configuration.
fn configuration(_: &Stored<'_>) -> Pieces {
    Ok(Vec::new())
}

/// The converter reordered the rows of a query projection for its RoPE.
fn queries(stored: &Stored<'_>) -> Pieces {
    let (rows, _) = stored.rows()?;
    section(stored, 0, 0, rows, Some(stored.geometry.heads))
}

/// The converter reordered the rows of a key projection for its RoPE.
fn keys(stored: &Stored<'_>) -> Pieces {
    let (rows, _) = stored.rows()?;
    section(stored, 0, 0, rows, Some(stored.geometry.key_value_heads))
}

/// The query, key, and value projections, joined after reordering the first two.
fn rotary_query_key_value(stored: &Stored<'_>) -> Pieces {
    let geometry = stored.geometry;
    query_key_value(stored, Some(geometry.heads), Some(geometry.key_value_heads))
}

/// The query, key, and value projections, joined.
fn plain_query_key_value(stored: &Stored<'_>) -> Pieces {
    query_key_value(stored, None, None)
}

/// Separates `attn_qkv`, whose rows are those of the three projections.
fn query_key_value(
    stored: &Stored<'_>,
    query_heads: Option<u64>,
    key_heads: Option<u64>,
) -> Pieces {
    let geometry = stored.geometry;
    let queries = geometry.heads * geometry.head_width;
    let keys = geometry.key_value_heads * geometry.head_width;
    let values = geometry.key_value_heads * geometry.value_width;
    let (rows, _) = stored.rows()?;
    if rows != queries + keys + values {
        return Err(format!(
            "{rows} rows found, but {queries} queries, {keys} keys, and {values} values expected"
        ));
    }
    let mut pieces = section(stored, 0, 0, queries, query_heads)?;
    pieces.extend(section(stored, 1, queries, keys, key_heads)?);
    pieces.extend(section(stored, 2, queries + keys, values, None)?);
    Ok(pieces)
}

/// Assigns consecutive rows to one original tensor, undoing a RoPE reordering.
///
/// Hugging Face rotates the pairs `(x_j, x_(j + d/2))` of a head of width `d`,
/// llama.cpp's Llama graph the pairs `(x_(2j), x_(2j + 1))`. For the latter the
/// converter interleaves the two halves of every head: stored row
/// `h d + 2 j + s` is original row `h d + s d/2 + j`.
fn section(
    stored: &Stored<'_>,
    index: usize,
    first_row: u64,
    rows: u64,
    rotary_heads: Option<u64>,
) -> Pieces {
    let (_, width) = stored.rows()?;
    let mut shape = stored.shape.to_vec();
    shape[0] = rows;
    let axes = match rotary_heads {
        None => vec![Axis::new(rows, width)],
        Some(heads) => {
            let head = rows.checked_div(heads).unwrap_or(0);
            if head == 0 || head * heads != rows || !head.is_multiple_of(2) {
                return Err(format!(
                    "{rows} rows cannot be divided into {heads} heads of even width"
                ));
            }
            vec![
                Axis::new(heads, head * width),
                Axis::new(head / 2, width),
                Axis::new(2, head / 2 * width),
            ]
        }
    };
    let columns = Axis::new(width, 1);
    stored.piece(
        index,
        shape,
        first_row * width,
        &[axes, vec![columns]].concat(),
    )
}

/// Returns the dimensions of one matrix per expert, stacked along the first.
///
/// The number of matrices must be the declared one, which was checked against
/// the limits, before names are made for all of them.
fn stack(stored: &Stored<'_>) -> std::result::Result<[u64; 3], String> {
    let [found, rows, columns] = stored.dimensions()?;
    let experts = stored.geometry.experts;
    if found != experts {
        return Err(format!(
            "it holds {found} matrices, but there are {experts} experts"
        ));
    }
    Ok([experts, rows, columns])
}

/// The converter stacked one matrix of every expert.
fn experts(stored: &Stored<'_>) -> Pieces {
    let [experts, rows, columns] = stack(stored)?;
    let elements = rows * columns;
    (0..experts)
        .map(|expert| {
            stored.piece_at(
                stored.name(0, expert),
                vec![rows, columns],
                expert * elements,
                0,
                &[Axis::new(elements, 1)],
            )
        })
        .collect()
}

/// The converter stacked two joined matrices of every expert.
///
/// `ffn_gate_up_exps` holds the gate rows and then the up rows of expert 0,
/// followed by those of the other experts.
fn expert_pairs(stored: &Stored<'_>) -> Pieces {
    let [experts, rows, columns] = stack(stored)?;
    if !rows.is_multiple_of(2) {
        return Err(format!("{rows} rows cannot hold two matrices"));
    }
    let elements = rows / 2 * columns;
    (0..experts)
        .flat_map(|expert| [(expert, 0), (expert, 1)])
        .map(|(expert, half)| {
            stored.piece_at(
                stored.name(half as usize, expert),
                vec![rows / 2, columns],
                (2 * expert + half) * elements,
                0,
                &[Axis::new(elements, 1)],
            )
        })
        .collect()
}

/// Matches a name against a pattern.
///
/// `#` matches a block number and `%` the number of an expert, both written
/// without leading zeros, so that no two stored names can claim the same block.
/// A final `*` matches `weight` or `bias`. Every other part must be equal.
fn match_name<'n>(pattern: &str, name: &'n str) -> Option<Placeholders<'n>> {
    let mut found = Placeholders {
        block: 0,
        suffix: "",
    };
    let mut parts = name.split('.');
    for expected in pattern.split('.') {
        let part = parts.next()?;
        match expected {
            "#" | "%" => {
                let canonical = part == "0" || !part.starts_with('0');
                let digits = canonical && part.bytes().all(|byte| byte.is_ascii_digit());
                let number = digits.then(|| part.parse().ok())??;
                if expected == "#" {
                    found.block = number;
                }
            }
            "*" if matches!(part, "weight" | "bias") => found.suffix = part,
            _ if part == expected => {}
            _ => return None,
        }
    }
    parts.next().is_none().then_some(found)
}

#[cfg(test)]
#[path = "architecture_tests.rs"]
mod tests;
