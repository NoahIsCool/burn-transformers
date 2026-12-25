//! Tests of the rule table and of the builders that architectures share.
//!
//! The rules of every architecture are also applied to files of the official
//! converter (`tests/gguf_models.rs`). These tests cover what a well-formed
//! file does not show.

use std::collections::BTreeMap;

use super::{fields::Remarks, *};
use crate::checkpoint::gguf::test_support::{GgufBuilder, tiny_decoder};

/// Translates the metadata of a file, refusing unread entries.
fn translated(builder: &GgufBuilder) -> Result<(Configured, Remarks)> {
    let (_folder, model) = builder.open();
    let name = model.metadata().get("general.architecture").unwrap();
    let architecture = Architecture::named(name.as_str().unwrap()).unwrap();
    let mut fields = Fields::new(&model, architecture.name);
    let configured = (architecture.configure)(&mut fields)?;
    Ok((configured, fields.finish()?))
}

/// Returns the configuration and the sizes that the metadata describe.
pub(super) fn configured(builder: &GgufBuilder) -> Result<Configured> {
    translated(builder).map(|(configured, _)| configured)
}

/// Returns the settings that a file leaves open, in alphabetical order.
pub(super) fn assumed(builder: &GgufBuilder) -> Vec<String> {
    let (_, remarks) = translated(builder).unwrap();
    remarks.assumed.into_iter().collect()
}

/// Returns why the metadata of a file are refused.
pub(super) fn refusal(builder: &GgufBuilder) -> String {
    configured(builder)
        .expect_err("the metadata must be refused")
        .to_string()
}

/// Stored positions of all elements of an original tensor, and its shape.
pub(super) type Origin = (Vec<u64>, Vec<u64>);

/// Applies a builder to a stored tensor of block 1.
///
/// The result says for every original tensor at which position of the stored
/// one each of its elements is. An element that no piece or two pieces claim
/// fails the test.
pub(super) fn trace(
    build: Build,
    original: &'static [&'static str],
    geometry: &Geometry,
    shape: &[u64],
) -> std::result::Result<BTreeMap<String, Origin>, String> {
    let mut traced: BTreeMap<String, (Vec<u64>, Vec<Option<u64>>)> = BTreeMap::new();
    for piece in pieces(build, original, geometry, shape)? {
        let elements = piece.shape.iter().product::<u64>() as usize;
        let (shape, origin) = traced
            .entry(piece.name)
            .or_insert_with(|| (piece.shape.clone(), vec![None; elements]));
        assert_eq!(*shape, piece.shape);
        for index in 0..piece.placement.elements() {
            let slot = &mut origin[piece.placement.target(index) as usize];
            assert_eq!(*slot, None);
            *slot = Some(piece.begin + index);
        }
    }
    let complete = |origin: Vec<Option<u64>>| origin.into_iter().map(Option::unwrap).collect();
    Ok(traced
        .into_iter()
        .map(|(name, (shape, origin))| (name, (shape, complete(origin))))
        .collect())
}

/// Applies a builder to a stored weight of block 1.
fn pieces(
    build: Build,
    original: &'static [&'static str],
    geometry: &Geometry,
    shape: &[u64],
) -> Pieces {
    build(&Stored {
        shape,
        geometry,
        original,
        found: Placeholders {
            block: 1,
            suffix: "weight",
        },
    })
}

/// Placeholders match block numbers, expert numbers, and the two suffixes.
#[test]
fn names_match_their_patterns() {
    let found = |block, suffix| Some(Placeholders { block, suffix });
    assert_eq!(match_name("output.weight", "output.weight"), found(0, ""));
    assert_eq!(
        match_name("blk.#.attn_q.*", "blk.12.attn_q.bias"),
        found(12, "bias")
    );
    assert_eq!(
        match_name("blk.#.attn_q.*", "blk.0.attn_q.weight"),
        found(0, "weight")
    );
    assert_eq!(match_name("a.#.b.%.c", "a.3.b.45.c"), found(3, ""));
    for name in [
        "blk.12.attn_q",
        "blk.12.attn_q.weight.x",
        "blk.12.attn_q.scale",
        "blk.012.attn_q.weight",
        "blk.00.attn_q.weight",
        "blk.+1.attn_q.weight",
        "blk.-1.attn_q.weight",
        "blk..attn_q.weight",
        "blk.x.attn_q.weight",
        "blk.18446744073709551616.attn_q.weight",
        "BLK.1.attn_q.weight",
        "",
    ] {
        assert_eq!(match_name("blk.#.attn_q.*", name), None, "{name}");
    }
}

/// Every name in the table is unambiguous and every placeholder has a source.
#[test]
fn the_rule_table_is_consistent() {
    /// Fills in the placeholders of a pattern.
    fn example(pattern: &str, suffix: &str) -> String {
        pattern.replace('#', "1").replace('*', suffix)
    }
    for (index, architecture) in ARCHITECTURES.iter().enumerate() {
        let name = architecture.name;
        let same_name = |other: &Architecture| other.name == name;
        assert_eq!(ARCHITECTURES.iter().position(same_name), Some(index));
        let model: Vec<_> = architecture.rules.iter().copied().flatten().collect();
        let draft: Vec<_> = architecture.draft_rules.iter().collect();
        for rules in [model, draft] {
            for rule in &rules {
                for suffix in ["weight", "bias"] {
                    let stored = example(rule.stored, suffix);
                    let matching = rules
                        .iter()
                        .filter(|rule| match_name(rule.stored, &stored).is_some());
                    assert_eq!(matching.count(), 1, "{name}: {stored}");
                }
                for original in rule.original {
                    for placeholder in ["#", "*"] {
                        let explained =
                            !original.contains(placeholder) || rule.stored.contains(placeholder);
                        assert!(explained, "{name}: {original}");
                    }
                }
            }
        }
    }
    assert!(Architecture::named("llama").is_some());
    assert!(Architecture::named("Llama").is_none());
    assert!(Architecture::names().starts_with("llama, qwen2, "));
}

/// Rules apply to the declared blocks, and draft rules to those after them.
#[test]
fn block_numbers_select_the_rules() {
    let architecture = Architecture::named("qwen35").unwrap();
    let geometry = Geometry {
        layers: 2,
        draft_layers: 1,
        ..Geometry::default()
    };
    let original = |stored| {
        let (rule, found) = architecture.rule(&geometry, stored)?;
        Some((rule.original[0], found.block))
    };
    assert_eq!(
        original("blk.1.ffn_up.weight"),
        Some(("model.layers.#.mlp.up_proj.*", 1))
    );
    assert_eq!(
        original("blk.2.ffn_up.weight"),
        Some(("mtp.layers.#.mlp.up_proj.*", 0))
    );
    assert_eq!(original("blk.3.ffn_up.weight"), None);
    assert_eq!(
        original("output_norm.weight"),
        Some(("model.norm.weight", 0))
    );
    assert!(architecture.produces("model.layers.7.mlp.up_proj.weight"));
    assert!(architecture.produces("mtp.fc.weight"));
    assert!(!architecture.produces("blk.7.ffn_up.weight"));
}

/// Renamed tensors keep their order, whatever dimensions of size one they lose.
#[test]
fn renamed_tensors_keep_their_order() {
    let geometry = Geometry::default();
    let names = &["model.layers.#.x.*"];
    let expected = |shape: &[u64]| {
        let elements = shape.iter().product();
        let origin = (shape.to_vec(), (0..elements).collect());
        BTreeMap::from([("model.layers.1.x.weight".to_owned(), origin)])
    };
    let traced = |build, shape: &[u64]| trace(build, names, &geometry, shape).unwrap();
    assert_eq!(traced(same, &[3, 4]), expected(&[3, 4]));
    assert_eq!(traced(shifted, &[5]), expected(&[5]));
    assert_eq!(traced(vector, &[6, 1]), expected(&[6]));
    assert_eq!(traced(convolution, &[3, 4]), expected(&[3, 1, 4]));
    let changes = |build| {
        let pieces = pieces(build, names, &geometry, &[4]).unwrap();
        pieces.iter().map(|piece| piece.change).collect::<Vec<_>>()
    };
    assert_eq!(changes(same), [ValueChange::None]);
    assert_eq!(changes(shifted), [ValueChange::SubtractOne]);
    assert!(changes(configuration).is_empty());
    let deep = trace(convolution, names, &geometry, &[3, 1, 4]).unwrap_err();
    assert!(deep.contains("2 dimensions expected"), "{deep}");
}

/// Leading dimensions of one, which no header states, are restored.
#[test]
fn missing_leading_dimensions_are_restored() {
    let geometry = Geometry {
        experts: 1,
        ..Geometry::default()
    };
    let names = &["model.layers.#.x.*"];
    let traced = |build, shape: &[u64]| trace(build, names, &geometry, shape).unwrap();
    let expected = |shape: &[u64]| {
        let elements = shape.iter().product();
        let origin = (shape.to_vec(), (0..elements).collect());
        BTreeMap::from([("model.layers.1.x.weight".to_owned(), origin)])
    };
    assert_eq!(traced(convolution, &[4]), expected(&[1, 1, 4]));
    assert_eq!(traced(experts, &[2, 3]), expected(&[2, 3]));
    let row_shape = |shape: &[u64], rows| {
        let stored = Stored {
            shape,
            geometry: &geometry,
            original: names,
            found: Placeholders {
                block: 0,
                suffix: "",
            },
        };
        stored.row_shape(rows).map(<[u64]>::to_vec)
    };
    assert_eq!(row_shape(&[3, 4], 3), Ok(vec![4]));
    assert_eq!(row_shape(&[3], 3), Ok(vec![]));
    assert_eq!(row_shape(&[4], 1), Ok(vec![4]));
    assert_eq!(row_shape(&[1], 1), Ok(vec![]));
    let reason = row_shape(&[4], 3).unwrap_err();
    assert!(reason.contains("[4], but 3 rows"), "{reason}");
}

/// Rows of queries and keys return to the order of Hugging Face's RoPE.
///
/// The converter computes `reshape(heads, 2, d / 2, …).swapaxes(1, 2)`, so the
/// original row `h d + s d/2 + j` is stored as row `h d + 2 j + s`.
#[test]
fn rotary_rows_are_reordered_per_head() {
    let geometry = Geometry {
        heads: 4,
        key_value_heads: 2,
        head_width: 6,
        value_width: 6,
        ..Geometry::default()
    };
    let columns = 3;
    let rotary = |heads: u64, first: u64| -> Vec<u64> {
        let rows = (0..heads).flat_map(|head| {
            (0..2).flat_map(move |half| (0..3).map(move |pair| head * 6 + 2 * pair + half))
        });
        rows.flat_map(|row| (0..columns).map(move |column| (first + row) * columns + column))
            .collect()
    };
    let plain = |heads: u64, first: u64| -> Vec<u64> {
        (first * columns..(first + heads * 6) * columns).collect()
    };
    let names = &["q.#.*", "k.#.*", "v.#.*"];
    let traced = |build, rows| trace(build, names, &geometry, &[rows, columns]).unwrap();
    assert_eq!(
        traced(queries, 24)["q.1.weight"],
        (vec![24, columns], rotary(4, 0))
    );
    assert_eq!(
        traced(keys, 12)["q.1.weight"],
        (vec![12, columns], rotary(2, 0))
    );
    let joined = traced(rotary_query_key_value, 48);
    assert_eq!(joined["q.1.weight"], (vec![24, columns], rotary(4, 0)));
    assert_eq!(joined["k.1.weight"], (vec![12, columns], rotary(2, 24)));
    assert_eq!(joined["v.1.weight"], (vec![12, columns], plain(2, 36)));
    let joined = traced(plain_query_key_value, 48);
    assert_eq!(joined["q.1.weight"], (vec![24, columns], plain(4, 0)));
    assert_eq!(joined["k.1.weight"], (vec![12, columns], plain(2, 24)));
    assert_eq!(joined["v.1.weight"], (vec![12, columns], plain(2, 36)));

    // The rows of a bias are single numbers.
    let bias = trace(queries, names, &geometry, &[24]).unwrap();
    let (shape, origin) = &bias["q.1.weight"];
    assert_eq!(
        (&shape[..], &origin[..6]),
        (&[24][..], &[0, 2, 4, 1, 3, 5][..])
    );
}

/// Projections that do not fit the declared heads are refused.
#[test]
fn projections_must_fit_the_heads() {
    let names = &["q.#.*", "k.#.*", "v.#.*"];
    let refused = |build, heads, shape: &[u64]| {
        let geometry = Geometry {
            heads,
            key_value_heads: heads,
            head_width: 4,
            value_width: 4,
            ..Geometry::default()
        };
        trace(build, names, &geometry, shape).unwrap_err()
    };
    for (heads, rows) in [(3, 8), (0, 8), (8, 8), (16, 8)] {
        let reason = refused(queries, heads, &[rows, 2]);
        assert!(reason.contains("heads of even width"), "{reason}");
    }
    let reason = refused(rotary_query_key_value, 2, &[23, 2]);
    assert!(
        reason.contains("23 rows found, but 8 queries, 8 keys, and 8 values expected"),
        "{reason}"
    );
    let reason = refused(queries, 2, &[]);
    assert!(reason.contains("no dimensions"), "{reason}");
}

/// Stacked matrices are divided among the declared experts.
#[test]
fn stacked_experts_are_separated() {
    let geometry = Geometry {
        experts: 2,
        ..Geometry::default()
    };
    let names = &["layers.#.%.gate", "layers.#.%.up"];
    let slice = |begin: u64| (vec![2, 3], (begin..begin + 6).collect());
    let single = trace(experts, names, &geometry, &[2, 2, 3]).unwrap();
    assert_eq!(
        single,
        BTreeMap::from([
            ("layers.1.0.gate".to_owned(), slice(0)),
            ("layers.1.1.gate".to_owned(), slice(6)),
        ])
    );
    let pairs = trace(expert_pairs, names, &geometry, &[2, 4, 3]).unwrap();
    assert_eq!(
        pairs,
        BTreeMap::from([
            ("layers.1.0.gate".to_owned(), slice(0)),
            ("layers.1.0.up".to_owned(), slice(6)),
            ("layers.1.1.gate".to_owned(), slice(12)),
            ("layers.1.1.up".to_owned(), slice(18)),
        ])
    );
    for (build, shape, expected) in [
        (
            experts as Build,
            &[3, 2, 3][..],
            "3 matrices, but there are 2",
        ),
        (experts, &[2, 6], "1 matrices, but there are 2"),
        (experts, &[2, 2, 3, 1], "3 dimensions expected"),
        (expert_pairs, &[2, 5, 3], "5 rows cannot hold two matrices"),
    ] {
        let reason = trace(build, names, &geometry, shape).unwrap_err();
        assert!(reason.contains(expected), "{reason}");
    }
}

/// Changed values come back exactly, or to the nearest logarithm.
#[test]
fn changed_values_are_restored() {
    for value in [-0.5, -0.25, 0.0, 0.125, 3.0, 1.0 / 1024.0] {
        assert_eq!(ValueChange::None.restore(value), value);
        assert_eq!(ValueChange::SubtractOne.restore(1.0 + value), value);
        let stored = -(f64::from(value).exp() as f32);
        let restored = ValueChange::LogOfNegated.restore(stored);
        assert!((restored - value).abs() <= f32::EPSILON, "{value}");
    }
    assert_eq!(ValueChange::LogOfNegated.restore(-0.0), f32::NEG_INFINITY);
    assert!(ValueChange::LogOfNegated.restore(1.0).is_nan());
}

/// The dense architectures accept the same tiny file and share its sizes.
#[test]
fn dense_architectures_read_the_same_sizes() {
    for name in [
        "llama", "qwen2", "qwen3", "smollm3", "olmo2", "gemma2", "gemma3",
    ] {
        let Configured { config, geometry } = configured(&tiny_decoder(name)).unwrap();
        assert_eq!(
            geometry,
            Geometry {
                layers: 2,
                heads: 2,
                key_value_heads: 1,
                head_width: 4,
                value_width: 4,
                ..Geometry::default()
            },
            "{name}"
        );
        for (key, expected) in [
            ("vocab_size", 16),
            ("hidden_size", 8),
            ("num_hidden_layers", 2),
            ("num_attention_heads", 2),
            ("num_key_value_heads", 1),
            ("head_dim", 4),
            ("intermediate_size", 12),
            ("max_position_embeddings", 64),
        ] {
            assert_eq!(config[key], expected, "{name}: {key}");
        }
        assert_eq!(config["tie_word_embeddings"], true, "{name}");
        assert_eq!(config["rms_norm_eps"], 1e-5, "{name}");
    }
}
