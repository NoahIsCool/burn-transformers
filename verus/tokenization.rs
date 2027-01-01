//! Verus harness for the tokenizer's pure integer and byte-scanning cores.
//!
//! Verifies, in place, the specifications attached to
//! `src/tokenization/layout.rs`:
//!
//! - `content_token_budget` reserves exactly the post-processor's template
//!   width and rejects limits that cannot hold it;
//! - `padding_split` places all padding on the configured side and widens a
//!   row exactly to its target;
//! - `pad_token_row` keeps every real token at its shifted index and fills
//!   only the padding positions with the pad ID;
//! - `validity_mask` marks exactly the real-token block as valid;
//! - `encoding_limit_violation` reports exactly the first violated rule of
//!   `max_length > 0`, fixed width `> 0`, and `max_length <= width`;
//! - `longest_row` bounds every row and is attained by one;
//! - `pad_batch` returns one row and one mask per input, each exactly the
//!   single-row padding of its input to the target (so the batch is
//!   rectangular), or the index of the first row longer than the target;
//!   `unpadded_masks` marks every token of every unpadded row valid;
//! - `first_ragged_row` finds the first token/mask pair whose width differs
//!   from the batch width, and `flatten_token_rows` / `flatten_mask_rows` lay
//!   rectangular rows out row-major: entry `r * width + c` is row `r`,
//!   column `c`.
//!
//! and to `src/tokenization/calendar.rs`, against a transcription of CPython's
//! `datetime` helpers (`_is_leap`, `_days_before_year`, `_days_in_month`,
//! `_days_before_month`, `_ymd2ord`):
//!
//! - `civil_time` returns a value exactly for the instants of years 1 through
//!   9999, and `civil_time_in_supported_range` computes, without overflow,
//!   Python's UTC reading of the instant: a valid date (`1 <= day <=
//!   days_in_month`) whose proleptic Gregorian ordinal is `floor(t / 86400) +
//!   719163`, the time of day `hour * 3600 + minute * 60 + second == t mod
//!   86400`, Python's `weekday()` `(ordinal + 6) mod 7`, and the day of year
//!   `_days_before_month + day`;
//! - `is_leap_year` equals Python's `_is_leap` on non-negative years, and
//!   `seconds_before_epoch` floors a pre-epoch host clock reading exactly.
//!
//! Hinnant's year-of-era estimate is shown to name the March-based year of
//! every day of an era from its monotonicity plus a `by (compute_only)`
//! evaluation of each of the 400 years' first and last days.
//!
//! and to `src/tokenization/vocabulary.rs`:
//!
//! - `declared_special_id` accepts exactly the declared JSON IDs that fit
//!   `u32`; `reconcile_special_id` returns the vocabulary's own ID, and only
//!   when no ID or the same ID was declared; `id_fits_vocabulary` holds
//!   exactly for IDs below the model's vocabulary size.
//!
//! and to `src/tokenization/pycompat/decimal.rs`, the integer core of
//! Python's `round`:
//!
//! - `checked_power_of_ten` is exactly `10^places`, or `None` exactly when it
//!   exceeds `i128::MAX` (`i128::checked_pow`);
//! - `round_integer_half_even` returns the multiple of `10^places` nearest to
//!   the value, ties to the even quotient (a multiple at most half a unit
//!   away, exactly half only with an even quotient), or `None` exactly when
//!   that multiple lies outside `i128`;
//! - `increment_decimal_digits` adds exactly one to the number its ASCII
//!   digits spell, growing by a digit only when every digit was `9`;
//! - `round_digits_to_tens` (Python's `round(float, -k)` on a float's exact
//!   decimal expansion) returns the digits of the quotient by `10^k` plus
//!   round-half-even's carry, a fraction breaking ties upward; its
//!   comparison of the dropped digits with `50...0`
//!   (`compare_dropped_with_half`) orders twice their value against the unit
//!   exactly.
//!
//! and to `src/tokenization/chat_template/scan.rs`, the tag scanner shared by
//! the chat-template source rewrites, against a step-by-step reference model
//! of MiniJinja 2.19's lexer written as recursive spec functions:
//!
//! - `next_tag` returns exactly the model's next tag (`next_tag_scan`):
//!   template text, comments, and `{% raw %}` sections are skipped exactly as
//!   the model skips them, so no tag MiniJinja would parse escapes the source
//!   rewrites and the operator guard; a returned span starts at or after the
//!   scan position, opens with its kind's delimiter, closes with the matching
//!   one, and ends inside the source, so the rewrite loop makes progress and
//!   slices in bounds;
//! - `next_tag_start` returns exactly where that tag starts, or, after the
//!   last complete tag, where a tag starts that never closes
//!   (`tag_start_scan`, `lemma_next_tag_is_the_started_tag`);
//! - `find_tag_end` returns exactly the first closing delimiter at bracket
//!   depth zero outside string literals (`tag_end_scan`), and `skip_string`
//!   exactly the offset after the first unescaped closing quote, or the end
//!   (`string_skip_end`);
//! - `basic_tag_end` returns exactly `basic_tag_scan`, which is sound and
//!   complete for the declarative `[-+]? ws* name ws* [-+]? %}` grammar
//!   (`is_basic_tag`) for names that start with a non-space byte, and
//!   `raw_section_end` ends at the first such `endraw` tag (`raw_end_scan`);
//! - `next_tag_opening` and `find_pattern` return exactly the first tag
//!   opening or pattern occurrence at or after their start, built on
//!   `starts_with_at` (exactly an in-bounds, byte-for-byte match) and
//!   `is_ascii_space` (exactly space, tab, line feed, form feed, and
//!   carriage return);
//!   `marker_widths` never exceeds the tag body, and `char_boundary_at_most`
//!   returns the largest character boundary at or below its limit (against
//!   vstd's UTF-8 model of `str`); `newlines` counts exactly the line feeds;
//!   `has_line_of` finds exactly a line in which MiniJinja's lexer could not
//!   report a mistake; and `is_identifier`, which picks the namespace
//!   attributes the sandbox clears to break reference cycles, accepts exactly
//!   the ASCII identifiers.
//!
//! and to `src/tokenization/chat_template/guard/lexer.rs`, the operator
//! guard's tag-body lexer:
//!
//! - `lex_spans` decides the body's tokenization: on success its spans are
//!   ordered, disjoint, non-empty tokens separated only by ASCII whitespace,
//!   each of its kind's lexical class (a string closed exactly where the
//!   string scan `string_close` closes it, a number ending exactly where
//!   MiniJinja's number state machine stops, a maximal identifier, or a one-
//!   or two-byte symbol, two-byte first), and they are the body's only
//!   tokenization (`lemma_tokenization_unique`), so the guard sees exactly
//!   the operators of that tokenization and none can hide inside or be split
//!   out of a name, string, or number; an error means no tokenization exists
//!   (`lemma_no_tokenization`) and names an unterminated quote or a byte no
//!   token starts with;
//! - the byte classes `is_space`, `is_digit`, `is_name_byte`,
//!   `is_single_symbol`, and `is_double_symbol` equal their specifications
//!   (ASCII whitespace, digits, identifier continuations, MiniJinja's
//!   one-byte symbols, and the two-byte symbols `//`, `**`, `==`, `!=`,
//!   `>=`, `<=`);
//! - `string_end` returns exactly `string_close`, and `number_end` stops
//!   exactly where the transcribed state machine (`number_step`) stops
//!   (`number_stops_at`, which at most one end satisfies) and reports a float
//!   exactly for a fraction or exponent final state; consequently the number
//!   consumes only number characters, a sign only after an exponent letter,
//!   a point at most once and before any exponent (never with a radix
//!   prefix), and at most one decimal exponent.
//!
//! and to `src/tokenization/chat_template/guard/depth.rs`, the native stack a
//! template's nested syntax may use, against a binary syntax tree whose edges
//! carry the bytes MiniJinja's recursion spends on them:
//!
//! - `entered` and `joined` add weights exactly and accept a sum exactly when
//!   it is at most `STACK_LIMIT`, without overflow;
//! - a traversal that enters every part with `entered` and joins what it
//!   finds with `joined` accepts a tree exactly when its heaviest path fits
//!   (`measured`), so every accepted tree is parsed, compiled, and dropped
//!   within the limit (`lemma_height_bounds_stack`);
//! - `total_weight` is the exact weight of a tag that no parser understood,
//!   whatever its tokens nest, up to saturation just past the limit.
//!
//! and to `src/tokenization/chat_template/guard/blocks.rs`, the statements that
//! are open at a tag:
//!
//! - `OpenBlocks` holds exactly the sum of the open statements' weights,
//!   never more than the limit: what an opening tag and its branches add, its
//!   end tag releases, and no other tag releases anything; `contains` finds
//!   exactly the open kinds;
//! - `allows` holds exactly for the jumps (`loop(...)`, `break`, `continue`)
//!   that reach the body of a loop past every body opened inside it
//!   (`reaches_loop`): none crosses a macro, call block, or block, and none
//!   that does not come back crosses a statement whose end tag gives
//!   something back; `alternative` refuses exactly the `else` part of a
//!   recursive loop.
//!
//! and to `src/tokenization/chat_template/guard/flow.rs`, how deep the values
//! of a template can nest, as constraints between cells (a variable, an
//! attribute, a parameter) that each stand for every value they ever hold:
//!
//! - `inner`, `opened`, `wrapped`, and `Flows::join` cover the items of a
//!   value, the value inside more containers, and either of two values
//!   (`covered`);
//! - `Flows::solve` satisfies every floor and flow (`solved`) and returns the
//!   least such depths whenever its steps suffice for one sweep per level the
//!   cells can climb; `Flows::sweep` spends one step per flow, never passes a
//!   solution, and reports a change exactly when a cell rose;
//! - for every sequence of flows, in any order and number, no cell holds a
//!   value deeper than its solution (`lemma_no_run_exceeds_the_solution`), so
//!   where `exceeds` is false no run yields a value past `VALUE_NESTING`
//!   (`lemma_bounded_values_stay_shallow`).
//!
//! and to `src/tokenization/chat_template/guard/calls.rs`, the same cells and
//! flows told apart by how many macro calls run around the code:
//!
//! - `unroll` returns a copy of every cell, floor, and flow for every call
//!   depth up to the given one, lets every call read the variables of the
//!   calls around it, and hands arguments one call further in (`unrolls`), or
//!   `None` exactly when the copies could not be numbered;
//! - for every sequence of stores at these depths, each reading only what
//!   its scope lets it see, no value is deeper than the solved depth of the
//!   copy it is read from (`lemma_no_nested_run_exceeds_the_solution`), so
//!   where `exceeds_in_calls` is false no expression yields a value past
//!   `VALUE_NESTING` (`lemma_nested_values_stay_shallow`).
//!
//! and to `src/tokenization/chat_template/sandbox/slices.rs`, the views that
//! replace MiniJinja's nested slices:
//!
//! - `select` and `select_unsized` return exactly the progression of indices
//!   of `[start:stop:step]` (`forward`, `backward`), every index below the
//!   length and none missing at the end;
//! - `within` selects from a selection what selecting twice does, item by
//!   item; `reversed` and `everything` select every index once; `position`
//!   is the `k`-th index without overflow;
//! - `falling_count` and `falling_item` give exactly the numbers of a `range`
//!   with a negative step, for all 64-bit bounds.
//!
//! and to `src/tokenization/chat_template/keywords.rs`: for every sequence of
//! lexemes, with brackets matched or not, `conditional_ends` returns for every
//! position exactly the end of the conditional keyword value that starts there
//! (`gives_conditional`, `value_end`), and 0 where none starts.
//!
//! and to `src/tokenization/chat_template/formats.rs`: `next_field` finds
//! exactly the first printf conversion at or after a position
//! (`conversion_start`, `describes`) and always moves on; `number` is the
//! saturated decimal value of its digits; `twelve_hour`, `sunday_first`, and
//! `name_rows` are exact, with a row inside its table for every input.
//!
//! The sandbox's size and budget arithmetic in
//! `src/tokenization/chat_template/limits.rs` is checked by
//! `verus/robustness.rs`.
//!
//! Outside the proofs, and covered by the Rust tests: tokenizer encoding,
//! truncation, and post-processing (the `tokenizers` crate), streamed
//! decoding (`tokenizers::DecodeStream`), the Burn tensor constructors, that
//! the reference models above match MiniJinja's own lexer (the Rust tests
//! compare them with MiniJinja on example and generated templates), that the
//! guard's recursive parser enters every construct with its weight and that
//! the weights cover MiniJinja's stack frames (the Rust tests run the deepest
//! accepted templates on a small stack), that it reports every way a value
//! can move (the Rust tests run generated templates that nest values), the
//! keyword-argument rewrite's lexer, `strftime` and float formatting, and the
//! MiniJinja engine itself. See `verus/README.md` for the method, toolchain,
//! and command.

#![allow(unused)]
// Loop invariants are attributes on `while` expressions, which stable Rust
// gates behind this feature; Verus's pinned toolchain accepts it.
#![cfg_attr(verus_keep_ghost, feature(proc_macro_hygiene))]

#[path = "../src/tokenization/calendar.rs"]
pub mod calendar;
#[path = "../src/tokenization/layout.rs"]
pub mod layout;
#[path = "../src/tokenization/pycompat/decimal.rs"]
pub mod decimal;
#[path = "../src/tokenization/vocabulary.rs"]
pub mod vocabulary;
#[path = "../src/tokenization/chat_template/scan.rs"]
pub mod scan;
#[path = "../src/tokenization/chat_template/guard/lexer.rs"]
pub mod lexer;
#[path = "../src/tokenization/chat_template/guard/depth.rs"]
pub mod depth;
#[path = "../src/tokenization/chat_template/guard/blocks.rs"]
pub mod blocks;
#[path = "../src/tokenization/chat_template/guard/flow.rs"]
pub mod flow;
#[path = "../src/tokenization/chat_template/guard/calls.rs"]
pub mod calls;
#[path = "../src/tokenization/chat_template/sandbox/slices.rs"]
pub mod slices;
#[path = "../src/tokenization/chat_template/keywords.rs"]
pub mod keywords;
#[path = "../src/tokenization/chat_template/formats.rs"]
pub mod formats;
