//! Checks of the known wrong totals, and of a checkpoint whose index declares one.

use std::fs;

use safetensors::{Dtype, tensor::TensorView};

use super::*;
use crate::checkpoint::{
    CheckpointError, CheckpointManifest, ExpectedTensor, LoadOptions, LoadPlan, MappingPlan,
    Result, build_load_plan,
};

/// An index that declares 4,242 bytes for one tensor.
const INDEX: &str = r#"{"metadata":{"total_size":4242},"weight_map":{"a":"one.safetensors"}}"#;

/// The entry of [`INDEX`], whose tensor occupies eight bytes.
pub(super) const TINY: WrongTotal = WrongTotal {
    bytes: INDEX.len() as u64,
    sha256: "758e0c8d6ed7fea6e0ae618b2c4e53d55d3eb3d27a40e4944b96d8c1ab8cd92b",
    declared: 4242,
    stored: 8,
};

/// Every published total exceeds the stored bytes by rows of two BF16 matrices.
#[test]
fn the_excess_is_that_of_a_larger_vocabulary() {
    // The width of the model, and the rows that the total has too many.
    let published = [(2_560, 128), (4_096, 128), (5_120, 640), (5_120, 640)];
    assert_eq!(WRONG_TOTALS.len(), published.len() + 1);
    for (index, (width, rows)) in WRONG_TOTALS.iter().zip(published) {
        assert_eq!(index.declared - index.stored, 2 * rows * width * 2);
    }
    for (position, index) in WRONG_TOTALS.iter().enumerate() {
        let is_digit = |digit| matches!(digit, b'0'..=b'9' | b'a'..=b'f');
        assert!(index.sha256.len() == 64 && index.sha256.bytes().all(is_digit));
        let known = known_wrong_total("file", index.declared, index.stored).unwrap();
        assert_eq!(
            known,
            PinnedControlFile::new("file", index.bytes, index.sha256),
            "entry {position} is found by its totals"
        );
        for (declared, stored) in [
            (index.declared + 1, index.stored),
            (index.declared, index.stored + 1),
            (index.stored, index.declared),
        ] {
            assert_eq!(known_wrong_total("file", declared, stored), None);
        }
    }
}

/// A folder that holds [`INDEX`] and its shard.
struct Folder(
    /// Removes the files when the test ends.
    tempfile::TempDir,
);

impl Folder {
    /// Writes the index and one shard with `elements` numbers.
    fn new(elements: usize) -> Self {
        let folder = Self(tempfile::tempdir().unwrap());
        folder.write_index(INDEX);
        folder.write_shard("one", elements);
        folder
    }

    /// Replaces the index.
    fn write_index(&self, index: &str) {
        fs::write(self.0.path().join("model.safetensors.index.json"), index).unwrap();
    }

    /// Writes a shard with the tensor `a` of `elements` numbers in F32.
    fn write_shard(&self, name: &str, elements: usize) {
        let data = vec![0; 4 * elements];
        let tensor = TensorView::new(Dtype::F32, vec![elements], &data).unwrap();
        let bytes = safetensors::serialize([("a", tensor)], None).unwrap();
        fs::write(self.0.path().join(format!("{name}.safetensors")), bytes).unwrap();
    }

    /// Reads the index and the header of the shard.
    fn discover(&self) -> Result<CheckpointManifest> {
        CheckpointManifest::discover(self.0.path(), &LoadOptions::default())
    }
}

/// Plans the tensor `a` of a manifest.
fn plan(manifest: &CheckpointManifest) -> Result<LoadPlan> {
    let shape = manifest.tensors["a"].shape.clone();
    let mut mapping = MappingPlan::new();
    mapping.map("a", "a");
    let expected = [ExpectedTensor::new("a", shape)];
    build_load_plan(manifest, &expected, &mapping, &LoadOptions::default())
}

/// Asserts that the total is refused as declared.
#[track_caller]
fn assert_refused<T: std::fmt::Debug>(outcome: Result<T>, observed: u64) {
    match outcome {
        Err(CheckpointError::TotalSizeMismatch {
            declared: 4242,
            observed: found,
        }) => assert_eq!(found, observed),
        other => panic!("{other:?}"),
    }
}

/// A known wrong total passes discovery and planning, but only with the published file.
#[test]
fn only_the_published_index_may_declare_its_wrong_total() {
    let folder = Folder::new(2);
    let manifest = folder.discover().unwrap();
    assert_eq!(manifest.tensor_bytes, 8);
    plan(&manifest).unwrap();

    // The same statement in a longer file, and in another file of the same length.
    folder.write_shard("two", 2);
    for index in [INDEX.replace(':', ": "), INDEX.replace("one", "two")] {
        folder.write_index(&index);
        assert_refused(folder.discover(), 8);
        // A manifest is judged by the file that is there when it is planned.
        assert_refused(plan(&manifest), 8);
    }
    folder.write_index(INDEX);
    plan(&manifest).unwrap();

    // The published index beside a tensor of another size.
    assert_refused(Folder::new(3).discover(), 12);
}
