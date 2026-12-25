//! Projection record tests: compatibility with Burn's `Linear` files, adapted round trips in
//! positional and named formats, and damaged or misread records.

use burn::{
    backend::Flex,
    module::Module,
    nn::{Linear, LinearConfig, LinearLayout, LinearRecord},
    record::{
        BinBytesRecorder, FullPrecisionSettings, HalfPrecisionSettings, NamedMpkBytesRecorder,
        Recorder,
    },
};

use super::{
    super::{
        Projection,
        test_support::{adapter, matrix, plain},
    },
    *,
};

/// Deterministic F32 CPU backend.
type B = Flex<f32, i32>;

/// Stored forms of one record: positional bincode, named MessagePack, and JSON.
fn stored<S: PrecisionSettings, R: Record<B>>(record: impl Fn() -> R) -> [Vec<u8>; 3] {
    let bincode = BinBytesRecorder::<S>::default();
    let message_pack = NamedMpkBytesRecorder::<S>::default();
    [
        Recorder::<B>::record(&bincode, record(), ()).unwrap(),
        Recorder::<B>::record(&message_pack, record(), ()).unwrap(),
        serde_json::to_vec(&record().into_item::<S>()).unwrap(),
    ]
}

/// Reads all three stored forms back.
fn restored<S: PrecisionSettings, R: Record<B>>(
    [bincode, message_pack, json]: [Vec<u8>; 3],
) -> [R; 3] {
    let device = Default::default();
    let item = serde_json::from_slice::<R::Item<S>>(&json).unwrap();
    [
        BinBytesRecorder::<S>::default()
            .load(bincode, &device)
            .unwrap(),
        NamedMpkBytesRecorder::<S>::default()
            .load(message_pack, &device)
            .unwrap(),
        R::from_item::<S>(item, &device),
    ]
}

/// Projection `4 -> 3` with two adapters whose scales have no short decimal form.
fn adapted() -> Projection<B> {
    let mut projection = plain([4, 3], true);
    projection.adapters = vec![
        adapter("style", [4, 2, 3], 1.0 / 3.0, 1.0),
        adapter("tone", [4, 1, 3], -0.1, 2.0),
    ];
    projection
}

/// Requires equal identities, values, scales and names.
fn assert_same(actual: &Projection<B>, expected: &Projection<B>) {
    assert_eq!(actual.weight.id, expected.weight.id);
    assert_eq!(
        actual.weight.val().into_data(),
        expected.weight.val().into_data()
    );
    let bias = |projection: &Projection<B>| {
        let bias = projection.bias.as_ref();
        bias.map(|bias| (bias.id, bias.val().into_data()))
    };
    assert_eq!(bias(actual), bias(expected));
    let adapters = |projection: &Projection<B>| -> Vec<_> {
        projection
            .adapters
            .iter()
            .map(|adapter| {
                (
                    adapter.name.clone(),
                    adapter.scale.to_bits(),
                    [adapter.down.id, adapter.up.id],
                    [adapter.down.val().into_data(), adapter.up.val().into_data()],
                )
            })
            .collect()
    };
    assert_eq!(adapters(actual), adapters(expected));
}

/// Every recorder stores a plain projection exactly as Burn's `Linear`, and each reads the other.
#[test]
fn plain_records_are_byte_identical_to_burn_linear_records() {
    /// Compares and cross-loads both record types at one precision.
    fn check<S: PrecisionSettings>(module: &Linear<B>) {
        let projection = Projection::from(module.clone());
        let bytes = stored::<S, _>(|| module.clone().into_record());
        assert_eq!(stored::<S, _>(|| projection.clone().into_record()), bytes);

        let [input, output] = projection.weight.val().dims();
        let config = LinearConfig::new(input, output).with_layout(LinearLayout::Col);
        let target = || config.clone().with_bias(module.bias.is_some());
        for record in restored::<S, ProjectionRecord<B>>(bytes.clone()) {
            let loaded = Projection::from(target().init::<B>(&Default::default()));
            let reference = target().init::<B>(&Default::default());
            let [reference_record, ..] = restored::<S, LinearRecord<B>>(bytes.clone());
            assert_same(
                &loaded.load_record(record),
                &reference.load_record(reference_record).into(),
            );
        }
    }
    for layout in [LinearLayout::Row, LinearLayout::Col] {
        for bias in [false, true] {
            let mut module = LinearConfig::new(4, 3)
                .with_layout(layout)
                .with_bias(bias)
                .init::<B>(&Default::default());
            // Materialize once: clones of a lazy parameter would draw different values.
            module.weight = module.weight.map(|_| matrix(4, 3, 0.7));
            module.bias = module
                .bias
                .map(|bias| bias.map(|_| matrix(1, 3, 0.9).reshape([3])));
            check::<FullPrecisionSettings>(&module);
            check::<HalfPrecisionSettings>(&module);
        }
    }
}

/// Adapted records restore factors, identities, exact scales, names and order in every format.
#[test]
fn adapted_records_round_trip_in_every_format() {
    let projection = adapted();
    let bytes = stored::<FullPrecisionSettings, _>(|| projection.clone().into_record());
    for record in restored::<FullPrecisionSettings, ProjectionRecord<B>>(bytes) {
        assert_same(&plain([4, 3], true).load_record(record), &projection);
    }
}

/// A positional reader stays aligned when adapted and plain projections alternate.
#[test]
fn positional_records_keep_neighbouring_fields_aligned() {
    /// Fields whose stored forms follow each other without names or lengths.
    #[derive(Module, Debug)]
    struct Neighbours<B: Backend> {
        /// Plain projection in front of an adapted one.
        first: Projection<B>,
        /// Projection with an adapter list.
        second: Projection<B>,
        /// Plain projection without a bias after the adapter list.
        third: Projection<B>,
        /// Ordinary parameter behind a plain projection.
        last: Param<Tensor<B, 1>>,
    }
    let expected = Neighbours {
        first: plain([2, 5], true),
        second: adapted(),
        third: plain([3, 2], false),
        last: Param::from_tensor(matrix::<B>(1, 6, 0.1).reshape([6])),
    };
    let bytes = stored::<FullPrecisionSettings, _>(|| expected.clone().into_record());
    for record in restored::<FullPrecisionSettings, _>(bytes) {
        let target = Neighbours {
            first: plain([2, 5], true),
            second: plain([4, 3], true),
            third: plain([3, 2], false),
            last: Param::from_tensor(matrix::<B>(1, 6, 4.0).reshape([6])),
        };
        let actual = target.load_record(record);
        assert_same(&actual.first, &expected.first);
        assert_same(&actual.second, &expected.second);
        assert_same(&actual.third, &expected.third);
        assert_eq!(
            actual.last.val().into_data(),
            expected.last.val().into_data()
        );
    }
}

/// Records whose marker, list or fields are inconsistent are errors, not silent plain weights.
#[test]
fn damaged_records_are_errors() {
    /// One change to the JSON form of an adapted record.
    type Damage = fn(&mut serde_json::Value);
    let cases: [(Damage, &str); 5] = [
        (
            |item| drop(item.as_object_mut().unwrap().remove("adapters")),
            "disagree about attached adapters",
        ),
        (
            |item| item["adapters"] = serde_json::json!([]),
            "disagree about attached adapters",
        ),
        (
            |item| item["weight"]["id"] = "0000000000000".into(),
            "disagree about attached adapters",
        ),
        (
            |item| drop(item.as_object_mut().unwrap().remove("weight")),
            "missing field `weight`",
        ),
        (|item| *item = "text".into(), "a projection record"),
    ];
    let item = adapted().into_record().into_item::<FullPrecisionSettings>();
    let intact = serde_json::to_value(&item).unwrap();
    /// Item type under test.
    type Item = ProjectionRecordItem<B, FullPrecisionSettings>;
    assert!(serde_json::from_value::<Item>(intact.clone()).is_ok());
    for (damage, expected) in cases {
        let mut damaged = intact.clone();
        damage(&mut damaged);
        let Err(error) = serde_json::from_value::<Item>(damaged) else {
            panic!("a damaged record was accepted: {expected}");
        };
        assert!(error.to_string().contains(expected), "{error}");
    }
    // The unnamed form: a marked record needs its third value, a plain one has only two.
    let fields = |item: &serde_json::Value, names: &[&str]| {
        let values = names.iter().map(|&name| item[name].clone()).collect();
        serde_json::from_value::<Item>(serde_json::Value::Array(values))
    };
    assert!(fields(&intact, &["weight", "bias", "adapters"]).is_ok());
    assert!(fields(&intact, &["weight", "bias"]).is_err());
    assert!(fields(&intact, &["weight"]).is_err());
    let item = plain::<B>([4, 3], true).into_record();
    let intact = serde_json::to_value(item.into_item::<FullPrecisionSettings>()).unwrap();
    assert!(fields(&intact, &["weight", "bias"]).is_ok());
}

/// Burn's own `Linear` refuses an adapted record instead of loading the base weights alone.
#[test]
#[should_panic(expected = "Invalid id.")]
fn readers_without_adapters_reject_adapted_records() {
    let bytes = stored::<FullPrecisionSettings, _>(|| adapted().into_record());
    restored::<FullPrecisionSettings, LinearRecord<B>>(bytes);
}
