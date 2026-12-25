//! Verus harness for the checkpoint loader's pure layout, naming, planning, conversion,
//! packing, and staging logic.
//!
//! Verifies, in place, the specifications attached to these sources.
//!
//! # Layout (`src/checkpoint/layout.rs`)
//!
//! - `element_count` returns the exact mathematical shape product when every
//!   left-to-right prefix product fits in `u64`, and `None` exactly when some
//!   prefix overflows, matching the pinned SafeTensors validator;
//!   `checked_range_product` is the same rule on a subslice;
//! - `storage_bytes` returns `n` with `8 * n == elements * bits`, and rejects
//!   overflow and trailing partial bytes precisely;
//! - `validate_contiguous_tiling` returns `Ok` exactly when the sorted
//!   SafeTensors byte intervals tile the data section (soundness and
//!   completeness): they chain from zero, each beginning where the previous
//!   ended, and the last ends at the data-section size, so every interval lies
//!   inside the section, nonempty intervals are disjoint, and their lengths
//!   sum exactly to the data-section size. Each error names the first
//!   violation, with every earlier interval proved valid;
//! - `tensor_file_offset` computes `8 + header + begin` or reports overflow,
//!   and `data_section` places the data section at `8 + header`, ending
//!   exactly at the end of the file, rejecting an empty or oversized header;
//! - `axis_view` has a complete specification: it succeeds exactly when every
//!   running product before and after the axis fits `u64` (a later zero
//!   cannot hide an overflowing prefix) and the host checks pass, returning
//!   exact `[outer, axis, inner]` products whose `outer * axis` and
//!   `outer * axis * inner` fit `usize` (exactly `slice_block`'s
//!   preconditions) and whose product is the full shape product; each error
//!   names the first failed check, with every earlier check proved to pass;
//!   `axis_elements` and `range_within` decide their products and ranges
//!   exactly;
//! - `check_slice_plan` accepts a planned slice exactly when its axis is below
//!   the source rank, `[start, start + length)` lies inside that axis, and the
//!   target shape is the source shape with the axis replaced by the length,
//!   naming the first failed check otherwise;
//! - `slice_block` keeps every slice and concatenation block inside its tensor
//!   with overflow-free arithmetic (`slice_block_bounds`), and consecutive
//!   target blocks partition the output in order;
//! - `section_starts` returns prefix-sum section starts only when the split
//!   lengths sum exactly to the axis, so every section lies inside the axis,
//!   and reports overflow or the exact mismatching total otherwise;
//! - `extend_concatenation` adds a source's axis length to the running target
//!   shape exactly when the source agrees on every other axis and the sum
//!   fits, and leaves the shape unchanged on either error;
//! - the blocks that the sources of a concatenation write hold every target element
//!   exactly once (`lemma_concatenated_blocks_cover_once`): no two writes overlap and no
//!   element is left unwritten;
//! - `checked_host_product` and `dense_byte_len` compute host element and byte
//!   counts or report the overflowing running product.
//!
//! # Scalar dtypes (`src/checkpoint/dtype/scalar.rs`)
//!
//! - `TensorDType::bits` returns exactly the SafeTensors width of each dtype
//!   (only F4 and the F6 formats are narrower than a byte; every other width
//!   is a whole number of bytes); `is_float` and `is_castable_float` hold for
//!   exactly the floating-point and the F16/BF16/F32/F64 formats;
//!   `holds_fp8_scales` holds exactly for F32, BF16, F16, and F8_E8M0; and
//!   `converts_in_place_to` holds exactly for identity and the BF16 <-> F16
//!   casts, so an in-place conversion never changes the scalar width;
//! - a dtype of at least one byte never leaves a partial last byte
//!   (`lemma_whole_byte_scalars_fill_whole_bytes`).
//!
//! # Untrusted names (`src/checkpoint/lexical.rs`)
//!
//! - `lexical_path_violation` names exactly the first broken rule (empty, NUL,
//!   backslash, Windows drive prefix) and returns `None` exactly when none is
//!   broken;
//! - `normal_components` holds exactly when the path is not rooted, does not
//!   begin with a `.` component, and has no `..` component anywhere (the Unix
//!   `Path::components` rule, cross-checked exhaustively by tests), so an
//!   accepted path cannot climb out of the directory it is joined to;
//!   `canonical_components` additionally rejects empty and `.` components, so
//!   a provenance shard has one key;
//! - `decimal_layer_between` holds exactly when a name is `prefix ++ layer ++
//!   suffix` with a canonical decimal layer (digits, no leading zero except
//!   `0`), with non-overlapping anchors;
//! - `integral_lexeme_digits` accepts exactly the lexemes whose part before
//!   the first `.` is nonempty digits and whose fraction, if any, is nonempty
//!   zeros, returning the integer digits' length; `is_lowercase_sha256`
//!   accepts exactly 64 lowercase hexadecimal bytes, and `spell_lower_hex`
//!   writes two lowercase digits per byte, high nibble first, that decode back
//!   to the byte (so the spelling is injective and every SHA-256 digest the
//!   loader records passes `is_lowercase_sha256`);
//! - `tensor_name_violation` names the first broken rule for the key of an artifact entry
//!   (nonempty, not the artifact's reserved key, within the length limit) and returns
//!   `None` exactly when none is broken;
//! - `comes_before` is the byte order of `str`, which is strict and transitive
//!   (`lemma_byte_order_is_strict`, `lemma_byte_order_is_transitive`);
//! - the byte helpers behind these rules are exact: `contains`,
//!   `is_ascii_letter` (`A..=Z` and `a..=z`), `is_lowercase_hex_digit`,
//!   `lowercase_hex_digit` (the digit whose value is the nibble),
//!   `only_digits`, `only_zeros`, `equals`, `starts_with`, and `equal_at` (an in-bounds
//!   range equal to the expected bytes).
//!
//! # What a checkpoint offers
//!
//! - `src/checkpoint/namespace/sightings.rs`: `layout_of` reads every tensor name and
//!   decides for one of the two language layouts exactly when some name belongs to it and
//!   none to the other, and it tells a checkpoint with neither from one with both;
//! - `src/checkpoint/budget/offer.rs`: `offered_sources` is the number of tensors plus
//!   aliases, limited to `usize::MAX`, and the limit never changes whether a requirement
//!   is met (`lemma_the_limit_never_changes_a_verdict`);
//! - `src/checkpoint/accounting/index_total.rs`: `total_describes` accepts the total that an
//!   index declares exactly when it is the stored bytes or, given the number of elements of a
//!   checkpoint with FP8 matrices, two bytes for each, compared as integers
//!   (`lemma_only_fp8_relaxes_the_total`);
//! - `src/checkpoint/hazard/range.rs`: `range_exceeds` holds exactly when both dtypes are
//!   castable and the first one's largest finite value is strictly larger, which the proof
//!   compares as exact integers `(2^(m+1) - 1) * 2^(bias - m)` (`lemma_ranges_are_ordered`);
//!   `wider_dtypes` offers exactly the wider alternatives in their documented order; and
//!   `first_match` finds a declared hazard exactly when a planned tensor takes its dtype,
//!   with the first such declaration, its first tensor, and the exact number of tensors
//!   (`first_and_count`).
//!
//! # Planning and execution
//!
//! - `src/checkpoint/mapping/aliases.rs`: `walk_alias_chain` always terminates
//!   (each alias is visited at most once) and returns exactly the first event
//!   of the deterministic chain from its start: the aliases before it are
//!   distinct and each links onward, and the reported alias is the first one
//!   that is revisited (a cycle), owned by a primary target, or dangling, so
//!   every resolved alias reaches its storage owner along an acyclic chain;
//!   the caller's visited buffer is all clear again on return
//!   (`mark_alias_chain` marks exactly the walk's distinct prefix and
//!   `clear_alias_chain` clears exactly those marks), so one buffer serves
//!   every walk of a resolution pass;
//! - `src/checkpoint/mapping/ledger.rs`: the target claim ledger starts with
//!   every expected target open (`open_ledger`); `claim` succeeds exactly on
//!   an open target and changes only that entry, so a primary operation and
//!   an alias (or two of either) can never both own one target, whichever is
//!   declared first; `resolve` turns exactly a declared alias into a resolved
//!   one; and `is_produced` holds exactly for primaries and resolved aliases,
//!   the complement being the targets reported missing;
//! - `src/checkpoint/mapping/buffers.rs`: `staged_bytes` is exactly the most that an
//!   operation holds while it reads a source or transforms its payload, for each time at
//!   which the output is allocated, and `decoding_bytes` the exact sum of the four buffers
//!   that decoding an FP8 matrix needs, or they report the overflow; a source that is not
//!   decoded counts once (`lemma_plain_sources_count_once`);
//! - `src/checkpoint/runtime/schedule.rs`: `execution_group_indices` returns
//!   exactly the group of each leader (a classless target, or the first
//!   target of its shared-source class) in index order, and those groups
//!   partition the plan (`lemma_partition`): every target lies in exactly one
//!   group, each group is nonempty and strictly increasing, and a group's
//!   targets share one class, so the executor installs every primary target
//!   exactly once;
//! - `src/checkpoint/runtime/permutation.rs`: `probe_dimension` lengths
//!   strictly increase with the axis (so probe axes are pairwise distinct),
//!   and for distinct input lengths `permutation_of` succeeds exactly when the
//!   mapped shape is a rearrangement of the probe, recovering a bijection
//!   `axes` with `output[k] == input[axes[k]]`; its helper `position` returns
//!   the first index of a value, `None` exactly when the value does not occur;
//! - `src/checkpoint/runtime/rounding.rs`: `round_f64_bits` narrows a binary64 pattern to
//!   BF16 or F16 correctly in every case. It keeps the sign, maps infinity to infinity and
//!   a NaN to the quiet NaN with the same top payload bits, and rounds every finite value
//!   to the pattern of the nearest value, an exact tie to the even pattern, with overflow
//!   to infinity as IEEE 754 defines it. At most one pattern qualifies
//!   (`lemma_nearest_pattern_is_unique`), no other is closer
//!   (`lemma_nearest_pattern_is_closest`), and a representable value is returned unchanged
//!   (`lemma_representable_magnitude_is_exact`). Its rounding step `round_shifted` returns
//!   the integer nearest to `significand / 2^shift` with ties to even;
//! - `src/checkpoint/runtime/convert/pairs.rs`: `conversion` has a kernel exactly for equal
//!   whole-byte dtypes, whose bits it keeps, and for two distinct castable floats, always
//!   with the scalar widths of the two dtypes; `accepts_cast`, the rule of plan validation,
//!   accepts nothing else but equal sub-byte dtypes, which Burn cannot store
//!   (`lemma_validated_pairs_are_convertible`); an in-place conversion keeps the scalar
//!   width (`lemma_in_place_keeps_the_width`); and `decodes_mxfp4` and `decodes_fp8` accept
//!   exactly the dtypes of an MXFP4 or FP8 pair and a castable target;
//! - `src/checkpoint/runtime/transform/checks.rs`: `is_transposed` holds exactly for
//!   exchanged matrix dimensions; `check_concatenation` accepts exactly the sources that
//!   share a dtype and all dimensions but the axis and whose axis lengths sum to the
//!   target's, naming the first broken rule and source otherwise, so that the blocks of the
//!   accepted sources hold every target element exactly once
//!   (`lemma_accepted_sources_write_every_element_once`); `equivalence_pair` gives
//!   the exact size of an alias and its owner within the memory bound; the read counters
//!   and staging peaks (`counters_after_read`, `peak_after_staging`) are exact or name the
//!   first overflow; and `first_invalid_bool` finds the first byte that is no `bool`.
//!
//! # FP8 matrices (`src/checkpoint/fp8.rs`)
//!
//! - `fp8_geometry` accepts exactly the matrices of codes, the grids of scales, and the block
//!   sizes that belong together, and names the first broken rule otherwise. Limiting a block
//!   to the matrix changes nothing (`lemma_larger_blocks_change_nothing`), and every weight
//!   has a scale inside the grid (`lemma_scale_index_in_grid`);
//! - `product_bits` returns, for every code that is a number and every finite nonnegative F32
//!   scale, the F32 pattern nearest to the exact product, an exact tie to the even pattern,
//!   with the code's sign and with overflow to infinity. The exact product and the nearest
//!   pattern are those of `src/checkpoint/runtime/rounding.rs`, whose theory also covers
//!   binary32 for this;
//! - `scale_fault` accepts exactly the scales without a minus sign with which every code has
//!   a finite product: `lemma_usable_scales_keep_every_product_finite` proves that the limit
//!   is safe and `lemma_larger_scales_overflow` that no larger scale is. `first_scale_fault`
//!   and `first_nan` find the first unusable scale and the first NaN code, and `e8m0_scale`
//!   is the exact power of two of its code;
//! - `decode_rows`, the loop of one thread, stores for every row and column an answer of the
//!   dtype encoder to the product of that weight's own code and its own block's scale
//!   (`decode_band`), from a table of all 256 products (`fill_table`, `look_up`) or, for a
//!   part of a block with fewer weights, one product at a time (`compute_each`). With a NaN
//!   code among its rows it returns the position of the first one instead;
//! - `decode_partition` cuts the rows into chunks that are not empty and of which every
//!   thread finds one. Each chunk satisfies what `decode_rows` requires
//!   (`lemma_chunk_has_whole_rows`), and chunks that are decoded this way form the whole
//!   matrix, every weight written once (`lemma_decoded_chunks_form_the_matrix`);
//!   `payload_matches` accepts exactly the lengths of the geometry, and `matrix_position`
//!   gives the row and column that an error names.
//!
//! # Quantized storage
//!
//! - `src/checkpoint/quantization/config/grid.rs`: a `QuantizationGroupSize` is 32, 64, or
//!   128 wherever it exists (a proved invariant of the type), which `group_size` accepts
//!   exactly, and `MAX` is the largest of the three (`lemma_max_is_the_largest_size`);
//!   `qmax`, `code_width`, and `packed_layout` agree, and no code of a grid is the reserved
//!   one (`lemma_grid_avoids_the_reserved_code`); rows of whole groups fill whole `u32`
//!   words (`lemma_whole_groups_fill_words`);
//! - `src/checkpoint/quantization/packing.rs`: Q8/Q4 packed lengths
//!   (`packed_len`: `n` and `ceil(n / 2)`, never above `n`), the
//!   two's-complement nibble and byte encodings and their inverses
//!   (`encode_nibble`, `decode_nibble`, `encode_byte`, `decode_byte`), nibble
//!   joining and splitting (`join_nibbles`, `split_nibbles`), the reserved
//!   most-negative code (`reserved_code`: `-128` or `-8`), and code reads
//!   (`read_code`) that return exactly the stored code (Q8 byte `i`; Q4 low
//!   nibble of byte `i / 2` for even `i`, high nibble for odd `i`) and `None`
//!   exactly past the end; `push_code` preserves the packing invariant (a
//!   buffer holding codes `0..i` becomes one holding `0..=i`, every earlier
//!   code unchanged, the new code readable as pushed, and an unused Q4 high
//!   nibble kept zero), so packing then reading is the identity;
//!   `first_code_violation` returns `None` exactly for canonical buffers and
//!   otherwise names the first short read, reserved code, or dirty Q4 padding;
//! - `src/division.rs` (shared with `verus/perf.rs`, `verus/gpt_oss.rs`, and
//!   `verus/mixers.rs`): `ceil_div_u64` and `ceil_div_usize` return the
//!   exact ceiling without forming `n + d - 1`: the least `q` with
//!   `n <= q · d < n + d`, never above `n` and positive for positive `n`
//!   (`lemma_ceiling_bounds`);
//! - `src/checkpoint/quantization/counts.rs`: `wire_counts` derives the
//!   persisted group (`⌈n / G⌉`), packed-byte, and scale-byte counts exactly,
//!   with the scale length proved never to overflow for `G >= 32`
//!   (`lemma_small_group_count`); `block_scale_count` is the Burn block count
//!   `rows · (columns / G)` or `None` on overflow, proved equal to the flat
//!   group count `⌈rows · columns / G⌉` whenever `G` divides the width;
//!   `group_index` places each element in its group and below the group
//!   count, so dequantization never indexes past a validated scale vector;
//!   `payload_split` accepts a stored payload exactly when its packed and
//!   scale counts fit the host and sum to its length, so the packed prefix and
//!   the scale suffix tile it;
//! - `src/checkpoint/quantization/staging.rs`: `bounded_add` admits exactly
//!   the sums within a limit (so a running total kept below its limit stays
//!   below it, with no wraparound), distinguishing `u64` overflow from an
//!   exceeded limit; `admit_tensor` admits a tensor exactly when the new
//!   count, its payload, and the new staged total are within their limits,
//!   naming the first breached limit otherwise; `first_limit_violation`
//!   accepts session limits exactly when each lies in `[1, cap]` and otherwise
//!   names the first zero or over-cap limit, every earlier one admissible;
//! - `src/checkpoint/quantization/burnpack/spool.rs`: a payload starts exactly at the
//!   committed length of the staging file (`append_offset`) and passes the length check
//!   exactly when the file grew by its length (`check_append`); the length after a commit,
//!   or after truncating the file to the payload's start, is again the committed one
//!   (`lemma_append_settles`), and the ranges of all committed payloads tile that length
//!   (`lemma_commit_extends_tiling`), so no two share a byte (`lemma_ranges_are_disjoint`)
//!   and every byte has one owner (`lemma_byte_has_an_owner`);
//! - `src/checkpoint/quantization/burnpack/totals.rs`: after an admitted append,
//!   `totals_after_append` returns the exact totals, which are within every limit; a
//!   nonempty inventory passes the step-by-step check exactly when its number, largest
//!   payload, and sums fit (`lemma_inventory_fits_by_sums`), and the order of the tensors
//!   never matters (`lemma_inventory_order_is_irrelevant`); `entry_estimate` and
//!   `shard_estimate` are exact sums or name the overflow, and `estimate_after_binding` is
//!   the largest of its three values;
//! - `src/checkpoint/quantization/burnpack/reads.rs`: `byte_vector_fault` accepts exactly a
//!   U8 vector of the expected length whose data, once read, has that many bytes, and
//!   `manifest_length` exactly a U8 vector within the limit; payload lengths, scale counts,
//!   and owned bytes (`payload_length`, `scale_count`, `owned_bytes`) are exact; and one
//!   read or one valid payload changes exactly its own counters of an audit
//!   (`audit_after_read`, `audit_after_validation`), so that counting each complete read
//!   first keeps valid payloads within reads (`lemma_valid_payloads_were_read`);
//! - `src/checkpoint/quantization/burnpack/inventory.rs`: `key_fault` accepts exactly the
//!   files that store every tensor of their manifest and nothing else but the manifest
//!   itself (`lemma_accepted_names_agree`), and reports a missing tensor before an
//!   unexpected one, in one pass over both sorted lists: `seek` finds a name exactly when
//!   it is in the list, although it looks only from the previous name's position on;
//! - `src/checkpoint/quantization/manifest/records.rs`: `metadata_fault` accepts exactly
//!   the entries whose counts and layout are those of the shape, which `canonical_counts`
//!   derives, and names the first field that differs; `block_fault` accepts exactly the
//!   matrices whose rows end on groups and whose blocks are the recorded groups
//!   (`lemma_aligned_blocks_are_the_recorded_groups`), and `group_aligned` its first two
//!   rules; `format_fault` and `digest_fault` give every payload a digest exactly when the
//!   checkpoint is bound (`lemma_digests_follow_provenance`);
//! - `src/checkpoint/quantization/manifest/source.rs`: `source_float_dtype` accepts exactly
//!   the castable dtypes and `source_tensor_dtype` is its inverse, distinct formats keep
//!   distinct names (`lemma_names_are_distinct`), and `byte_width` is the stored width;
//! - `src/checkpoint/quantization/load/overlay.rs`: `recorded_dtype_admitted` accepts a
//!   content-bound entry exactly for the planned dtype and a legacy entry also for the
//!   common dtype of its sources; `staged_payload` admits exactly the payloads within the
//!   plan's memory bound; and the overlay's counters (`counters_after_read`,
//!   `counters_after_install`) are exact or name the first overflow.
//!
//! See `verus/README.md` for the method, toolchain, and command. Tensor copies
//! driven by these plans, file I/O, error mapping, the string-keyed planner
//! bookkeeping around the ledger (name lookups and the consumed-source set), and the
//! link between the integer model of floating-point values and the host's `f32` and `f64`
//! values (checked exhaustively at every 16-bit midpoint, for every FP8 code, and against
//! independent oracles) remain covered by tests rather than proofs, as do the scoped threads
//! that decode the chunks of an FP8 matrix.

// Loop invariants are attributes on `while` expressions, which rustc accepts
// only with this feature; it applies solely under Verus.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]
#![allow(unused)]

#[path = "../src/division.rs"]
pub mod division;

#[path = "../src/checkpoint/dtype/scalar.rs"]
pub mod dtype_scalar;

#[path = "../src/checkpoint/layout.rs"]
pub mod layout;

#[path = "../src/checkpoint/lexical.rs"]
pub mod lexical;

#[path = "../src/checkpoint/namespace/sightings.rs"]
pub mod sightings;

#[path = "../src/checkpoint/budget/offer.rs"]
pub mod offer;

#[path = "../src/checkpoint/accounting/index_total.rs"]
pub mod index_total;

#[path = "../src/checkpoint/hazard/range.rs"]
pub mod range;

#[path = "../src/checkpoint/runtime/permutation.rs"]
pub mod permutation;

#[path = "../src/checkpoint/runtime/schedule.rs"]
pub mod schedule;

#[path = "../src/checkpoint/runtime/rounding.rs"]
pub mod rounding;

#[path = "../src/checkpoint/fp8.rs"]
pub mod fp8;

#[path = "../src/checkpoint/runtime/convert/pairs.rs"]
pub mod pairs;

#[path = "../src/checkpoint/runtime/transform/checks.rs"]
pub mod checks;

#[path = "../src/checkpoint/mapping/aliases.rs"]
pub mod aliases;

#[path = "../src/checkpoint/mapping/ledger.rs"]
pub mod ledger;

#[path = "../src/checkpoint/mapping/buffers.rs"]
pub mod buffers;

#[path = "../src/checkpoint/quantization/packing.rs"]
pub mod packing;

#[path = "../src/checkpoint/quantization/counts.rs"]
pub mod counts;

#[path = "../src/checkpoint/quantization/staging.rs"]
pub mod staging;

#[path = "../src/checkpoint/quantization/burnpack/spool.rs"]
pub mod spool;

#[path = "../src/checkpoint/quantization/burnpack/totals.rs"]
pub mod totals;

#[path = "../src/checkpoint/quantization/burnpack/reads.rs"]
pub mod reads;

#[path = "../src/checkpoint/quantization/burnpack/inventory.rs"]
pub mod inventory;

#[path = "../src/checkpoint/quantization/config/grid.rs"]
pub mod grid;

#[path = "../src/checkpoint/quantization/manifest/records.rs"]
pub mod records;

#[path = "../src/checkpoint/quantization/manifest/source.rs"]
pub mod source;

#[path = "../src/checkpoint/quantization/load/overlay.rs"]
pub mod overlay;

/// The crate paths under which the included sources refer to each other.
pub mod checkpoint {
    pub use crate::{layout, lexical};
    /// Names of `src/checkpoint/dtype.rs`.
    pub mod dtype {
        pub use crate::dtype_scalar::*;
    }
    /// Names of `src/checkpoint/runtime.rs`.
    pub mod runtime {
        pub use crate::rounding;
    }
    /// Names of `src/checkpoint/quantization.rs`.
    pub mod quantization {
        pub use crate::{counts, packing, staging};
        /// Names of `src/checkpoint/quantization/config.rs`.
        pub mod config {
            pub use crate::grid::*;
        }
    }
}
