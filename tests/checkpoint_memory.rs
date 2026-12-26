//! Memory that loading a checkpoint really takes, against the promise of its plan.
//!
//! A plan states how many bytes the loader holds at once
//! (`LoadPlan::required_host_staging_bytes`), and the executor reports the largest sum of the
//! buffers that it knows. Neither can notice a buffer that this crate does not know about. When
//! this test was written, Burn moved every finished tensor to a new allocation, so a matrix
//! that was decoded in place, to save memory, was in memory twice. Therefore the allocator of
//! this program counts as well.
//!
//! The counter sees the whole process, so everything is in one test. The matrices are small,
//! but large compared with names, paths, and other small allocations of a load.

use std::{
    alloc::{GlobalAlloc, Layout, System},
    convert::Infallible,
    fs,
    path::Path,
    sync::atomic::{AtomicUsize, Ordering::SeqCst},
};

use burn::tensor::TensorData;
use safetensors::{Dtype, serialize_to_file, tensor::TensorView};
use serde_json::json;
use tempfile::TempDir;
use transformers::checkpoint::{
    CheckpointManifest, DTypePolicy, ExpectedTensor, IndexTensorAlias, LoadOptions, MappingPlan,
    TensorDType, TensorSink, build_load_plan, execute_local_load_plan,
};

/// The system's allocator, with a count of the bytes in use.
struct Counting;

/// Bytes in use.
static USED: AtomicUsize = AtomicUsize::new(0);
/// Most bytes that were in use at once since the start of the last measurement.
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Both functions pass their arguments to the system's allocator, whose contract is the
// same, and return what it returns. The counters do not allocate.
unsafe impl GlobalAlloc for Counting {
    /// Allocates a block and counts it.
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let used = USED.fetch_add(layout.size(), SeqCst) + layout.size();
        PEAK.fetch_max(used, SeqCst);
        unsafe { System.alloc(layout) }
    }

    /// Frees a block. The default `realloc` allocates, copies, and frees, so it counts both.
    unsafe fn dealloc(&self, block: *mut u8, layout: Layout) {
        USED.fetch_sub(layout.size(), SeqCst);
        unsafe { System.dealloc(block, layout) }
    }
}

/// Takes the place of the system's allocator in this program.
#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// Rows of every matrix.
const ROWS: usize = 512;
/// Columns of every matrix.
const COLUMNS: usize = 1024;
/// More than the names, paths, and records of a load take, and far less than any matrix.
const SMALL_ALLOCATIONS: u64 = 64 << 10;

/// A model that takes no memory: it drops each parameter when it arrives.
struct Discard;

impl TensorSink for Discard {
    /// Dropping a parameter cannot fail.
    type Error = Infallible;

    /// Drops the parameter.
    fn write_tensor(&mut self, _: &str, _: TensorData) -> Result<(), Infallible> {
        Ok(())
    }

    /// Has nothing to share.
    fn alias_tensor(&mut self, _: &str, _: &str) -> Result<(), Infallible> {
        Ok(())
    }
}

/// Writes a checkpoint of tensors that repeat one element.
fn write(root: &Path, tensors: &[(&str, Dtype, Vec<usize>, &[u8])]) {
    let tensors = tensors.iter().map(|(name, dtype, shape, element)| {
        let bytes = element.repeat(shape.iter().product());
        (*name, *dtype, shape.clone(), bytes)
    });
    let tensors: Vec<_> = tensors.collect();
    let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
        let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
        (*name, view)
    });
    serialize_to_file(views, None, &root.join("model.safetensors")).unwrap();
}

/// Checks one mapping of a checkpoint with every dtype policy that changes the buffers.
///
/// `copies` are stored twice, and the loader compares them before it loads anything.
fn check<const D: usize>(
    label: &str,
    root: &Path,
    mapping: &MappingPlan,
    expected: &[(&str, [usize; D])],
    copies: &[IndexTensorAlias],
) {
    let expected: Vec<_> = expected
        .iter()
        .map(|(name, shape)| ExpectedTensor::new(*name, shape.map(|extent| extent as u64)))
        .collect();
    for dtype_policy in [
        DTypePolicy::Auto,
        DTypePolicy::Cast(TensorDType::F16),
        DTypePolicy::Cast(TensorDType::F32),
        DTypePolicy::Cast(TensorDType::F64),
    ] {
        let options = LoadOptions {
            dtype_policy,
            index_aliases: copies.to_vec(),
            ..LoadOptions::default()
        };
        let manifest = CheckpointManifest::discover(root, &options).unwrap();
        let plan = build_load_plan(&manifest, &expected, mapping, &options).unwrap();
        let promised = plan.required_host_staging_bytes().unwrap();

        let before = USED.load(SeqCst);
        PEAK.store(before, SeqCst);
        let outcome = execute_local_load_plan(&manifest, &plan, &mut Discard).unwrap();
        let allocated = (PEAK.load(SeqCst) - before) as u64;
        assert_eq!(outcome.stats.peak_host_staging_bytes, promised);
        assert!(
            (promised..promised + SMALL_ALLOCATIONS).contains(&allocated),
            "{label}, {dtype_policy:?}: {allocated} bytes were allocated, {promised} promised"
        );
    }
}

/// Checks every transformation of the matrices `a` and `b`.
fn check_transformations(label: &str, root: &Path) {
    let check = |operation: &str, mapping: &MappingPlan, expected: &[(&str, [usize; 2])]| {
        let label = format!("{label}, {operation}");
        check(&label, root, mapping, expected, &[]);
    };
    let whole = [("a", [ROWS, COLUMNS]), ("b", [ROWS, COLUMNS])];
    let mut mapping = MappingPlan::new();
    mapping.map("a", "a").map("b", "b");
    check("identity", &mapping, &whole);

    let mut mapping = MappingPlan::new();
    mapping.transpose_2d("a", "a").transpose_2d("b", "b");
    let turned = [("a", [COLUMNS, ROWS]), ("b", [COLUMNS, ROWS])];
    check("transpose", &mapping, &turned);

    for axis in [0, 1] {
        let mut sections = [[ROWS, COLUMNS]; 2];
        sections[0][axis] /= 4;
        sections[1][axis] -= sections[0][axis];
        let targets = [("start", sections[0]), ("end", sections[1])];
        let lengths = targets.map(|(name, shape)| (name.to_owned(), shape[axis] as u64));
        let mut mapping = MappingPlan::new();
        mapping.split("a", axis, lengths).map("b", "b");
        let expected = [targets[0], targets[1], whole[1]];
        check(&format!("split of axis {axis}"), &mapping, &expected);

        let mut joined = [ROWS, COLUMNS];
        joined[axis] *= 2;
        let mut mapping = MappingPlan::new();
        mapping.concatenate(["a".to_owned(), "b".to_owned()], "both", axis);
        let operation = format!("concatenation along axis {axis}");
        check(&operation, &mapping, &[("both", joined)]);
    }
}

/// A load allocates what its plan promises: never more, and never much less.
#[test]
fn loads_allocate_what_their_plans_promise() {
    // Plain matrices, whose transformations start from the stored bytes.
    let shape = vec![ROWS, COLUMNS];
    for (dtype, element) in [
        (Dtype::BF16, &[0x80, 0x3F][..]),
        (Dtype::F32, &[0, 0, 0x80, 0x3F]),
    ] {
        let root = TempDir::new().unwrap();
        let matrix = |name| (name, dtype, shape.clone(), element);
        write(root.path(), &[matrix("a"), matrix("b")]);
        check_transformations(&format!("{dtype:?}"), root.path());
    }

    // FP8 matrices. With a scale for every weight the buffers of the decoding dominate, and
    // with the published blocks those of the transformation.
    for (block, dtype, scale) in [
        ([128, 128], Dtype::F32, &[0, 0, 0x80, 0x3A][..]),
        ([1, 1], Dtype::F8_E8M0, &[120]),
        ([2, 1], Dtype::BF16, &[0x80, 0x3A]),
    ] {
        let root = TempDir::new().unwrap();
        let grid = vec![ROWS.div_ceil(block[0]), COLUMNS.div_ceil(block[1])];
        let codes = |name| (name, Dtype::F8_E4M3, shape.clone(), &[0x3C][..]);
        let scales = |name| (name, dtype, grid.clone(), scale);
        let tensors = [
            codes("a"),
            scales("a_scale_inv"),
            codes("b"),
            scales("b_scale_inv"),
        ];
        write(root.path(), &tensors);
        let settings = json!({"quant_method": "fp8", "weight_block_size": block});
        let config = json!({"quantization_config": settings}).to_string();
        fs::write(root.path().join("config.json"), config).unwrap();
        check_transformations(&format!("FP8 with blocks of {block:?}"), root.path());
    }

    // A matrix that is stored twice, as some checkpoints do with a tied output head.
    let root = TempDir::new().unwrap();
    let matrix = |name| (name, Dtype::BF16, shape.clone(), &[0x80, 0x3F][..]);
    write(root.path(), &[matrix("a"), matrix("copy")]);
    let mut mapping = MappingPlan::new();
    mapping.map("a", "a");
    let copies = [IndexTensorAlias::new("copy", "a")];
    check(
        "copy",
        root.path(),
        &mapping,
        &[("a", [ROWS, COLUMNS])],
        &copies,
    );

    // The experts of gpt-oss: two weights in a byte, and a scale for every 32 weights.
    let root = TempDir::new().unwrap();
    let groups = vec![2, ROWS, COLUMNS / 64];
    let blocks = [groups.as_slice(), &[16]].concat();
    let tensors = [
        ("blocks", Dtype::U8, blocks, &[0x21][..]),
        ("scales", Dtype::U8, groups, &[127]),
    ];
    write(root.path(), &tensors);
    let mut mapping = MappingPlan::new();
    mapping.dequantize_mxfp4("blocks", "scales", "experts");
    let expected = [("experts", [2, COLUMNS / 2, ROWS])];
    check("MXFP4", root.path(), &mapping, &expected, &[]);
}
