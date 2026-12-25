//! Tests of the accounted access to metadata.

use proptest::prelude::*;

use super::*;
use crate::checkpoint::gguf::test_support::GgufBuilder;

/// Type number of `u64` entries.
const U64: u32 = 10;

/// Type number of `f64` entries.
const F64: u32 = 12;

/// Returns the message of a failed read.
fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
    result.expect_err("the read must fail").to_string()
}

/// Counts are non-negative integers of at most 31 bits.
#[test]
fn counts_are_typed_and_bounded() {
    let (_folder, model) = GgufBuilder::new()
        .u32("x.layers", 7)
        .raw("x.largest", U64, &MAX_COUNT.to_le_bytes())
        .raw("x.excessive", U64, &(MAX_COUNT + 1).to_le_bytes())
        .raw("x.negative", 5, &(-1_i32).to_le_bytes())
        .string("x.text", "7")
        .open();
    let mut fields = Fields::new(&model, "x");
    assert_eq!(fields.count("layers").unwrap(), 7);
    assert_eq!(fields.count("largest").unwrap(), MAX_COUNT);
    assert_eq!(fields.optional_count("absent").unwrap(), None);
    for (key, reason) in [
        ("absent", "`x.absent`"),
        ("excessive", "2147483648 exceeds 2147483647"),
        ("negative", "a non-negative integer"),
        ("text", "a non-negative integer"),
    ] {
        let message = message(fields.count(key));
        assert!(message.contains(reason), "{key}: {message}");
    }
}

/// An entry per block is one number for all blocks or a list of that length.
#[test]
fn per_block_entries_repeat_or_list_their_values() {
    let (_folder, model) = GgufBuilder::new()
        .u32("x.same", 3)
        .i32s("x.listed", &[4, 0, 4])
        .i32s("x.equal", &[5, 5, 5])
        .i32s("x.negative", &[1, -1, 1])
        .open();
    let mut fields = Fields::new(&model, "x");
    assert_eq!(fields.per_block("same", 3).unwrap(), Some(vec![3; 3]));
    assert_eq!(fields.per_block("listed", 3).unwrap(), Some(vec![4, 0, 4]));
    assert_eq!(fields.per_block("absent", 3).unwrap(), None);
    assert_eq!(fields.uniform_count("equal", 3).unwrap(), Some(5));
    assert_eq!(fields.uniform_count("same", 3).unwrap(), Some(3));
    assert_eq!(fields.counts("listed").unwrap(), Some(vec![4, 0, 4]));
    assert!(fields.is_array("listed") && !fields.is_array("same"));

    let short = message(fields.per_block("listed", 4));
    assert!(
        short.contains("3 elements, but there are 4 blocks"),
        "{short}"
    );
    let different = message(fields.uniform_count("listed", 3));
    assert!(different.contains("(4 and 0)"), "{different}");
    let negative = message(fields.per_block("negative", 3));
    assert!(negative.contains("a non-negative integer"), "{negative}");
    let scalar = message(fields.counts("same"));
    assert!(scalar.contains("an array of integers"), "{scalar}");
}

/// Flags per block are Booleans or integers, one for every block.
#[test]
fn flags_accept_booleans_and_integers() {
    let (_folder, model) = GgufBuilder::new()
        .bools("x.booleans", &[true, false])
        .i32s("x.integers", &[0, 2])
        .f32s("x.numbers", &[0.0, 1.0])
        .bool("x.single", true)
        .open();
    let mut fields = Fields::new(&model, "x");
    assert_eq!(
        fields.flags("booleans", 2).unwrap(),
        Some(vec![true, false])
    );
    assert_eq!(
        fields.flags("integers", 2).unwrap(),
        Some(vec![false, true])
    );
    assert_eq!(fields.flags("absent", 2).unwrap(), None);
    assert!(message(fields.flags("booleans", 3)).contains("3 blocks"));
    for key in ["numbers", "single"] {
        assert!(message(fields.flags(key, 2)).contains("an array of Booleans"));
    }
    assert_eq!(fields.optional_flag("single").unwrap(), Some(true));
    assert!(message(fields.optional_flag("integers")).contains("a Boolean"));
}

/// Numbers have the decimal that the original states, and must be finite.
#[test]
fn numbers_have_their_original_decimals() {
    let (_folder, model) = GgufBuilder::new()
        .f32("x.epsilon", 1e-5)
        .raw("x.double", F64, &1e-5_f64.to_le_bytes())
        .u32("x.integer", 3)
        .f32("x.infinite", f32::INFINITY)
        .raw("x.nan", F64, &f64::NAN.to_le_bytes())
        .bool("x.flag", true)
        .open();
    let mut fields = Fields::new(&model, "x");
    assert_eq!(fields.number("epsilon").unwrap(), 1e-5);
    assert_eq!(fields.number("double").unwrap(), 1e-5);
    assert_eq!(fields.optional_number("absent").unwrap(), None);
    assert!(message(fields.number("absent")).contains("`x.absent`"));
    assert!(message(fields.number("infinite")).contains("not finite"));
    assert!(message(fields.number("nan")).contains("not finite"));
    for key in ["flag", "integer"] {
        assert!(message(fields.number(key)).contains("a floating-point number"));
    }
}

/// Texts must be strings.
#[test]
fn texts_are_typed() {
    let (_folder, model) = GgufBuilder::new()
        .string("x.name", "yarn")
        .u32("x.number", 1)
        .open();
    let mut fields = Fields::new(&model, "x");
    assert_eq!(fields.optional_text("name").unwrap(), Some("yarn"));
    assert_eq!(fields.optional_text("absent").unwrap(), None);
    assert!(message(fields.optional_text("number")).contains("a UTF-8 string"));
}

/// A setting without counterpart is accepted only at its neutral value.
#[test]
fn settings_without_counterpart_must_be_neutral() {
    let (_folder, model) = GgufBuilder::new()
        .u32("x.pooling", 1)
        .f32("x.scale", 0.5)
        .open();
    let mut fields = Fields::new(&model, "x");
    fields.only_count("pooling", 1, "pooling").unwrap();
    fields.only_count("absent", 0, "nothing").unwrap();
    fields.only_number("scale", 0.5, "scaling").unwrap();
    fields.only_number("absent", 1.0, "nothing").unwrap();
    let pooling = message(fields.only_count("pooling", 0, "pooled outputs"));
    assert!(
        pooling.contains("pooled outputs (`x.pooling` is 1)"),
        "{pooling}"
    );
    let scale = message(fields.only_number("scale", 1.0, "scaled scores"));
    assert!(
        scale.contains("scaled scores (`x.scale` is 0.5)"),
        "{scale}"
    );
}

/// Entries of the architecture that nothing read are refused by name.
#[test]
fn unread_entries_are_refused() {
    let builder = GgufBuilder::new()
        .u32("x.read", 1)
        .u32("x.remark", 2)
        .bool("x.rope.scaling.finetuned", true)
        .u32("xy.other", 3)
        .u32("general.file_type", 4);
    let read = |fields: &mut Fields<'_>| {
        fields.count("read").unwrap();
        fields.without_effect("remark");
        fields.without_effect("absent");
    };
    let (_folder, model) = builder.clone().open();
    let mut fields = Fields::new(&model, "x");
    read(&mut fields);
    assert_eq!(
        fields.finish().unwrap(),
        Remarks {
            unused: vec!["x.remark".into(), "x.rope.scaling.finetuned".into()],
            assumed: BTreeSet::new(),
        }
    );

    let (_folder, model) = builder.u32("x.new_feature", 1).open();
    let mut fields = Fields::new(&model, "x");
    read(&mut fields);
    let refusal = message(fields.finish());
    assert!(
        refusal.contains("no counterpart for the metadata `x.new_feature`"),
        "{refusal}"
    );
}

/// A setting is an assumption if the file does not state it and nothing else
/// decides it.
#[test]
fn settings_without_a_value_are_assumed() {
    let (_folder, model) = GgufBuilder::new().u32("x.stated", 3).open();
    let mut fields = Fields::new(&model, "x");
    let stated = fields.optional_count("stated").unwrap();
    assert_eq!(fields.or_assume("stated", stated, 5), 3);
    let absent = fields.optional_count("absent").unwrap();
    assert_eq!(fields.or_assume("absent", absent, 5), 5);
    fields.assume("rope.kind");
    fields.assume(String::from("rope.kind"));
    fields.assume("decided");
    fields.settle("decided");
    fields.settle("never assumed");
    let assumed = fields.finish().unwrap().assumed;
    assert_eq!(
        assumed.into_iter().collect::<Vec<_>>(),
        ["absent", "rope.kind"]
    );
}

/// Settings that are stored as tensors need the expected shape.
#[test]
fn small_tensors_are_read_with_their_shape() {
    let (_folder, model) = GgufBuilder::new()
        .tensor_f32("factors", &[3], &[1.0, 2.0, 4.0])
        .open();
    let fields = Fields::new(&model, "x");
    assert!(fields.has("factors") && !fields.has("others"));
    assert_eq!(fields.shape("factors").unwrap(), [3]);
    assert_eq!(fields.values("factors", 3).unwrap(), [1.0, 2.0, 4.0]);
    let shape = message(fields.values("factors", 4));
    assert!(shape.contains("[3], expected [4]"), "{shape}");
    assert!(message(fields.shape("others")).contains("does not contain it"));
}

proptest! {
    /// The shortest decimal of an F32 number reads back as the same number.
    #[test]
    fn shortest_decimals_read_back(bits in any::<u32>()) {
        let value = f32::from_bits(bits);
        prop_assume!(value.is_finite());
        prop_assert_eq!((shortest_decimal(value) as f32).to_bits(), bits);
    }

    /// A decimal of up to six digits survives its conversion to F32.
    #[test]
    fn short_decimals_survive_f32(digits in 1_u32..1_000_000, exponent in -20_i32..20) {
        let original: f64 = format!("{digits}e{exponent}").parse().unwrap();
        prop_assert_eq!(shortest_decimal(original as f32), original);
    }
}
