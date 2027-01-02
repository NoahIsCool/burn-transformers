"""Test the pure helpers of the CUDA validation scripts without a GPU, a cluster, or PyTorch."""

import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts/cuda"
# Two of the scripts import a third one from their own folder.
sys.path.insert(0, str(SCRIPTS))


def load(name):
    """Import one script of ``scripts/cuda`` under its own name."""
    spec = importlib.util.spec_from_file_location(f"cuda_{name}", SCRIPTS / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ARTIFACTS = load("artifacts")
ATTENTION = load("attention_graphs")
CRATES = load("crates")
PROFILE = load("decode_profile")
POPULATION = load("half_precision_population")
ORDER = load("summation_order")
RECORD = load("record")


class ArtifactTests(unittest.TestCase):
    """Read Cargo's build messages."""

    @staticmethod
    def message(name, kind, executable, test=True):
        """One `compiler-artifact` message."""
        return json.dumps({"reason": "compiler-artifact", "target": {"name": name, "kind": [kind]},
                           "profile": {"test": test}, "executable": executable})

    def test_only_test_executables_are_listed_and_the_last_message_wins(self):
        """Build scripts, plain libraries and other output are ignored; the library's tests are named lib."""
        lines = ["   Compiling something v1.0.0", "[]", json.dumps({"reason": "build-finished"}),
                 self.message("build-script-build", "custom-build", "/t/build", test=False),
                 self.message("transformers", "lib", None, test=False),
                 self.message("transformers", "lib", "/t/transformers-1"),
                 self.message("backend_parity", "test", "/t/old"),
                 self.message("backend_parity", "test", "/t/new")]
        self.assertEqual(ARTIFACTS.executables(lines), {"lib": "/t/transformers-1", "backend_parity": "/t/new"})


class CrateTests(unittest.TestCase):
    """Name the registry files that an offline build host lacks."""

    LOCK = "\n".join(f'[[package]]\nname = "{name}"\nversion = "{version}"\nsource = "{CRATES.REGISTRY}"\n'
                     for name, version in (("syn", "1.0.1"), ("syn", "2.0.2"), ("cc", "1.2.3"), ("Serde", "1.0.0")))
    LOCK += '\n[[package]]\nname = "this-crate"\nversion = "0.1.0"\n'

    def test_index_paths_follow_cargo_name_rules(self):
        """Names of one, two and three letters have their own folders, and case is folded."""
        self.assertEqual([CRATES.index_entry(name) for name in ("a", "cc", "syn", "Serde")],
                         ["1/a", "2/cc", "3/s/syn", "se/rd/serde"])

    def test_present_archives_are_skipped_and_shared_index_entries_are_listed_once(self):
        """Two versions of one crate share an index entry, and the local package needs nothing."""
        self.assertEqual(CRATES.missing_files(self.LOCK, {"cc-1.2.3.crate", "Serde-1.0.0.crate"}),
                         [f"cache/{CRATES.FOLDER}/syn-1.0.1.crate", f"index/{CRATES.FOLDER}/.cache/3/s/syn",
                          f"cache/{CRATES.FOLDER}/syn-2.0.2.crate"])
        everything = {"syn-1.0.1.crate", "syn-2.0.2.crate", "cc-1.2.3.crate", "Serde-1.0.0.crate"}
        self.assertEqual(CRATES.missing_files(self.LOCK, everything), [])

    def test_a_package_from_another_source_is_refused(self):
        """A Git dependency could not be copied from the registry cache."""
        lock = '[[package]]\nname = "x"\nversion = "1.0.0"\nsource = "git+https://example.org/x"\n'
        with self.assertRaisesRegex(ValueError, "cannot copy"):
            CRATES.packages(lock)

    def test_this_lockfile_can_be_shipped(self):
        """Every dependency of the committed lockfile comes from crates.io."""
        self.assertGreater(len(CRATES.packages((ROOT / "Cargo.lock").read_text(encoding="utf-8"))), 100)


class DecodeProfileTests(unittest.TestCase):
    """Cut the measured steps out of a trace and add up their work."""

    def test_the_last_gap_is_found_across_overlapping_streams(self):
        """A long operation on one stream hides a pause on another."""
        self.assertEqual(PROFILE.last_gap([(0, 1), (10, 11), (12, 13)], 5), 1)
        self.assertEqual(PROFILE.last_gap([(0, 1), (10, 11), (20, 21)], 5), 2)
        self.assertEqual(PROFILE.last_gap([(0, 1), (10, 30), (12, 13), (20, 21)], 5), 1)
        for quiet in ([], [(0, 1)], [(0, 1), (2, 3)]):
            with self.assertRaisesRegex(ValueError, "no idle gap"):
                PROFILE.last_gap(quiet, 5)

    def test_busy_time_is_the_union_of_the_intervals(self):
        """Overlap counts once, touching intervals join, and no work is no time."""
        self.assertEqual(PROFILE.busy_time([]), 0)
        self.assertEqual(PROFILE.busy_time([(0, 4), (1, 2), (3, 6), (6, 7), (10, 11)]), 8)

    def test_a_trace_is_reduced_to_one_step(self):
        """Warm-up work before the gap is excluded, and every figure is per step."""
        connection = sqlite3.connect(":memory:")
        connection.executescript(
            """
            CREATE TABLE StringIds (id INTEGER, value TEXT);
            INSERT INTO StringIds VALUES (1, 'matmul'), (2, 'softmax'), (3, 'cuLaunchKernel'), (4, 'cuMemcpyDtoH');
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, shortName INTEGER, correlationId INTEGER,
                gridX INTEGER, gridY INTEGER, gridZ INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
                (0, 500000, 1, 1, 9, 1, 1),
                (2000000000, 2000004000, 1, 2, 8, 2, 1), (2000004000, 2000005000, 2, 3, 1, 1, 1),
                (2000010000, 2000014000, 1, 4, 2, 2, 1), (2000014000, 2000015000, 2, 5, 1, 1, 1);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME (start INTEGER, end INTEGER, nameId INTEGER, correlationId INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES
                (0, 10, 3, 1),
                (1999999000, 2000000000, 3, 2), (2000000000, 2000001000, 3, 3),
                (2000009000, 2000010000, 3, 4), (2000010000, 2000011000, 3, 5), (2000011000, 2000016000, 4, 6);
            CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY (start INTEGER, end INTEGER, bytes INTEGER);
            INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (2000015000, 2000016000, 8);
            """
        )
        report = PROFILE.summarize(connection, 2, 1.5)
        self.assertEqual((report["wall_microseconds"], report["device_busy_microseconds"],
                          report["device_idle_microseconds"]), (8.0, 5.5, 2.5))
        self.assertEqual((report["kernel_launches"], report["copies"], report["copied_bytes"]), (2.0, 0.5, 4.0))
        self.assertEqual(report["kernels"], [{"name": "matmul", "launches": 1.0, "microseconds": 4.0},
                                             {"name": "softmax", "launches": 1.0, "microseconds": 1.0}])
        self.assertEqual(report["operations"], [{"name": "elementwise, casts and copies", "launches": 2.0, "microseconds": 5.0}])
        self.assertEqual(report["kernels_by_size"],
                         [{"name": "matmul", "workgroups": 16, "launches": 0.5, "microseconds": 2.0},
                          {"name": "matmul", "workgroups": 4, "launches": 0.5, "microseconds": 2.0},
                          {"name": "softmax", "workgroups": 1, "launches": 1.0, "microseconds": 1.0}])
        self.assertEqual(report["host_api_calls"], [{"name": "cuMemcpyDtoH", "calls": 0.5, "microseconds": 2.5},
                                                    {"name": "cuLaunchKernel", "calls": 2.0, "microseconds": 2.0}])
        self.assertEqual(report["matmul_launches_by_operands"], {})

    def test_kernels_are_grouped_by_operation(self):
        """The names are those that CubeCL 0.10 gives its kernels."""
        kinds = {
            "matmul_entry_lhs_f16_lhs_size_8_rhs_f16_rhs_size_8_acc_f16_acc_size_8": "matrix products",
            "reduce_kernel_in_f16_in_size_8_out_i32_out_size_1_acc_f16": "largest logit",
            "reduce_kernel_in_f32_in_size_4_out_f32_out_size_1_acc_f32": "other reductions",
            "cast_element_i_f16_o_f32_n_8": "elementwise, casts and copies",
        }
        self.assertEqual({name: PROFILE.operation(name) for name in kinds}, kinds)

    def test_matrix_products_are_counted_by_their_operand_types(self):
        """Line sizes and output types do not matter, and other kernels are left out."""
        name = "matmul_entry_lhs_{}_lhs_size_{}_rhs_{}_rhs_size_8_acc_f16_acc_size_8".format
        table = {name("bf16", 8, "bf16"): (4, 9), name("bf16", 1, "bf16"): (2, 1), name("f16", 8, "q4s_u32"): (3, 1),
                 "reduce_kernel_in_f32_in_size_4": (7, 1)}
        self.assertEqual(PROFILE.product_operands(table), {"bf16 x bf16": 6, "f16 x q4s_u32": 3})

    def test_the_loop_report_is_found_behind_a_test_name(self):
        """The harness prints the test's name first; none or two reports are refused."""
        line = 'test decode_loop_for_a_profiler ... PROFILE {"decode_steps": 4}\n'
        self.assertEqual(PROFILE.loop_report(["running 1 test\n", line, "ok\n"]), {"decode_steps": 4})
        self.assertEqual(PROFILE.loop_report([line[line.index("PROFILE"):]]), {"decode_steps": 4})
        for lines in ([], ["PROFILE off\n"], [line, line]):
            with self.assertRaisesRegex(ValueError, "exactly one"):
                PROFILE.loop_report(lines)


class PopulationTests(unittest.TestCase):
    """Choose token windows and summarize deviations."""

    def test_windows_are_evenly_spaced_and_stay_inside_the_text(self):
        """The first window starts at zero and the last one ends with the text."""
        self.assertEqual(POPULATION.window_starts(100, 10, 4), [0, 30, 60, 90])
        self.assertEqual(POPULATION.window_starts(10, 10, 1), [0])
        self.assertEqual(POPULATION.window_starts(10, 10, 3), [0, 0, 0])
        for arguments in ((9, 10, 1), (10, 10, 0), (10, 0, 1)):
            with self.assertRaises(ValueError):
                POPULATION.window_starts(*arguments)

    def test_quantiles_are_values_of_the_sample(self):
        """The nearest-rank rule never interpolates."""
        values = [4.0, 1.0, 3.0, 2.0]
        self.assertEqual([POPULATION.quantile(values, q) for q in (0.0, 0.25, 0.5, 0.9, 1.0)], [1.0, 1.0, 2.0, 4.0, 4.0])
        with self.assertRaises(ValueError):
            POPULATION.quantile([], 0.5)

    def test_positions_fall_into_three_classes(self):
        """Position zero is special only in a stateless pass; the first cached step sees the prefill."""
        self.assertEqual([POPULATION.position_class("stateless", 0), POPULATION.position_class("stateless", 3),
                          POPULATION.position_class("cached", 0)], ["first", "later", "cached"])

    def test_evaluations_are_compared_position_by_position(self):
        """The share counts strictly larger deviations, so the baseline scores zero against itself."""
        summary = POPULATION.summarize({"official": {"max": [1.0, 2.0]}, "crate": {"max": [1.0, 4.0]}}, "official")
        self.assertEqual(summary["official"]["max"]["worse_than_official"], 0.0)
        self.assertEqual(summary["crate"]["max"], {"positions": 2, "quantiles": {"0.5": 1.0, "0.9": 4.0, "1.0": 4.0},
                                                   "average": 2.5, "worse_than_official": 0.5})
        with self.assertRaisesRegex(ValueError, "different positions"):
            POPULATION.summarize({"official": {"max": [1.0]}, "crate": {"max": []}}, "official")


def repeat_kv(states, groups):
    """Stand-in for the helper of a Transformers model file."""
    return states.repeat_interleave(groups, dim=1)


def eager_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **_):
    """The arithmetic of Transformers' eager attention, without dropout."""
    import torch

    scores = torch.matmul(query, repeat_kv(key, module.num_key_value_groups).transpose(2, 3)) * scaling
    if attention_mask is not None:
        scores = scores + attention_mask
    weights = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    return torch.matmul(weights, repeat_kv(value, module.num_key_value_groups)).transpose(1, 2).contiguous(), weights


class GroupedAttention:
    """Stand-in for an attention module with two query heads per key head."""

    num_key_value_groups = 2


class AttentionGraphTests(unittest.TestCase):
    """Replace a model's attention by graphs that round elsewhere."""

    def test_the_replaced_function_is_returned_and_can_be_restored(self):
        """The change is made in the module that defines the model's class."""
        original = eager_attention_forward
        replacement = object()
        self.assertIs(ATTENTION.install(GroupedAttention(), replacement), original)
        self.assertIs(ATTENTION.install(GroupedAttention(), original), replacement)
        self.assertIs(eager_attention_forward, original)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_every_graph_computes_the_same_formula(self):
        """F32 rounding is far below the tolerance, and masked keys get no weight."""
        import torch

        random = torch.Generator().manual_seed(5)
        query, key, value = (torch.randn(1, heads, 6, 8, generator=random) for heads in (4, 2, 2))
        mask = torch.full((6, 6), torch.finfo(torch.float32).min).triu(1)[None, None]
        for excluded in (None, mask):
            arguments = (GroupedAttention(), query, key, value, excluded)
            expected, weights = eager_attention_forward(*arguments, scaling=8**-0.5)
            for graph in (ATTENTION.f32_scores, ATTENTION.f32_attention, ATTENTION.burn_default):
                context, probabilities = graph(*arguments, scaling=8**-0.5, dropout=0.0, sliding_window=None)
                self.assertLess((context - expected).abs().max().item(), 1e-6)
                self.assertLess((probabilities - weights).abs().max().item(), 1e-6)
                if excluded is not None:
                    self.assertEqual(probabilities.triu(1).abs().max().item(), 0.0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires PyTorch")
    def test_the_graphs_round_where_they_say(self):
        """One BF16 score of about 150 is off by up to half its spacing of one, unless it stays in F32."""
        import torch

        query = torch.tensor([[[[12.25]]]], dtype=torch.bfloat16).repeat(1, 2, 1, 1)
        key = torch.tensor([[[[12.25], [12.125]]]], dtype=torch.bfloat16)
        value = torch.tensor([[[[1.0], [0.0]]]], dtype=torch.bfloat16)
        # The scores are 150.0625 and 148.53125, which BF16 rounds to 150 and 149.
        exact, rounded = (1 / (1 + torch.tensor(-gap).exp()) for gap in (1.53125, 1.0))
        for graph, expected, kept in (
            (ATTENTION.f32_scores, exact, torch.bfloat16),
            (ATTENTION.f32_attention, exact, torch.float32),
            (ATTENTION.burn_default, rounded, torch.bfloat16),
        ):
            context, weights = graph(GroupedAttention(), query, key, value, None, scaling=1.0)
            self.assertLess((context.float() - expected).abs().max().item(), 2**-8)
            self.assertEqual((weights.dtype, context.dtype), (kept, torch.bfloat16))


class SummationOrderTests(unittest.TestCase):
    """Read gate logs and bundles, and describe trials."""

    LOG = "\n".join((
        "test cuda::x ... BF16 bounds of prompt 0: max 1.05e0, mean 1.0136213037064762e-1 (1.5 and 1.3 times the official envelope 7e-1, 7.8e-2)",
        "BF16 bounds of prompt 1: max 1.25e0, mean 8e-2 (1.5 and 1.3 times the official envelope 8e-1, 6e-2)",
        "BF16 bounds of decode rows: max 1.0542e0, mean 1e-1 (1.5 and 1.3 times the official envelope 7e-1, 7e-2)",
        "BF16 bounds of prompt 1 decoded rows: max 9e0, mean 9e0 (1.5 and 1.3 times the official envelope 7e-1, 7e-2)",
        "prompt 0: 5 tokens, max |Δ| = 6.5e-1 at position 0 (bound 1.05e0), mean |Δ| = 7e-2 (bound 1.0136213037064762e-1)",
        "cached decode (cached rows): 32 rows from position 5, max |Δ| = 1.1992e0 at step 23 (bound 1.0542e0), mean |Δ| = 9e-2 (bound 1e-1) to the decode truth",
        "cached decode (stateless rows): 32 rows from position 5, max |Δ| = 5e0 at step 23 (bound 1.0542e0), mean |Δ| = 5e0 (bound 1e-1) to the decode truth",
    ))

    def test_bounds_and_values_are_read_from_a_gate_log(self):
        """The rows of another prefill are not the decode rows, and an unreached prompt has only its bound."""
        self.assertEqual(ORDER.gate_values(self.LOG), {
            "prompt 0 max": {"bound": 1.05, "gate": 0.65}, "prompt 0 mean": {"bound": 0.10136213037064762, "gate": 0.07},
            "prompt 1 max": {"bound": 1.25}, "prompt 1 mean": {"bound": 0.08},
            "decode rows max": {"bound": 1.0542, "gate": 1.1992}, "decode rows mean": {"bound": 0.1, "gate": 0.09}})
        self.assertEqual(ORDER.gate_values(""), {})

    def test_trials_are_described_beside_bound_and_crate(self):
        """A bound counts strict exceedances; the crate's share counts trials at least as far off."""
        entry = ORDER.describe([3.0, 1.0, 2.0, 4.0], {"bound": 3.0, "crate": 3.0})
        self.assertEqual((entry["share_beyond_bound"], entry["share_at_least_crate"]), (0.25, 0.5))
        self.assertEqual(entry["quantiles"], {"0.05": 1.0, "0.25": 1.0, "0.5": 2.0, "0.75": 3.0, "0.95": 4.0, "1.0": 4.0})
        self.assertEqual(ORDER.describe([3.0, 1.0], {"crate_eager": 2.0})["share_at_least_crate_eager"], 0.5)
        self.assertNotIn("share_beyond_bound", ORDER.describe([1.0], {}))
        with self.assertRaises(ValueError):
            ORDER.describe([], {})

    def test_blocks_are_compared_with_the_median_of_a_population(self):
        """The mean of the ratios and the worst block are kept, for each graph of the crate that was dumped."""
        table = {"crate": [2.0, 3.0], "official beside crate": [1.0, 3.0], "half products": {"0.5": [4.0, 3.0], "1.0": [9.0, 9.0]}}
        ratios = ORDER.local_error_ratios(table)
        self.assertEqual(ratios, {"crate over half products": {"mean": 0.75, "largest": 1.0, "block": 2},
                                  "crate over official": {"mean": 1.5, "largest": 2.0, "block": 1}})
        table |= {"crate eager": [1.0, 1.0], "official beside crate eager": [2.0, 1.0]}
        self.assertEqual(ORDER.local_error_ratios(table)["crate eager over official"], {"mean": 0.75, "largest": 1.0, "block": 2})

    def test_the_decode_rows_continue_their_prompt(self):
        """The fed tokens follow the prompt that the truth decoded, and comparison starts behind it."""
        reference = {"prompts": [{"token_ids": [1, 2], "logits_file": "a"}, {"token_ids": [3], "logits_file": "b"}]}
        decode = {"prompts": reference["prompts"], "decode_consistency": {
            "prompt_index": 0, "first_position": 2, "stateless_logits_file": "d", "steps": [{"fed_token": 7}, {"fed_token": 8}]}}
        self.assertEqual(ORDER.gate_sequences(reference, None), [
            {"name": "prompt 0", "tokens": [1, 2], "first": 0, "file": "a"},
            {"name": "prompt 1", "tokens": [3], "first": 0, "file": "b"}])
        self.assertEqual(ORDER.gate_sequences(reference, decode)[2],
                         {"name": "decode rows", "tokens": [1, 2, 7, 8], "first": 2, "file": "d"})


class RecordTests(unittest.TestCase):
    """Read the campaign logs, and refuse to leave a failure unexplained."""

    def test_step_rows_keep_exit_codes_and_empty_results(self):
        """A tool step has no test result; its exit code is kept as it is."""
        rows = RECORD.step_rows("label\trc\tsecs\tgpu_peak_mib\tresult\na--b\t101\t3\t469\ttest result: FAILED. 0 passed\nc\t0\t1\t0\t\n")
        self.assertEqual(rows, [
            {"step": "a--b", "exit_code": 101, "seconds": 3, "gpu_peak_mib": 469, "result": "FAILED. 0 passed"},
            {"step": "c", "exit_code": 0, "seconds": 1, "gpu_peak_mib": 0, "result": ""}])

    def test_self_consistency_and_the_negative_control_are_not_deviations(self):
        """Only comparisons with the reference count, in either number format."""
        text = "\n".join((
            "test cuda::x ... prompt 0: 5 tokens, max |Δ| = 3.0e-2",
            "long prompt (1237 tokens, window 1024): max |Δ| = 3.1e-2 before the window, 7.4e-2 at or beyond it",
            "batched row 0: max |Δ| = 9e0 to the stateless pass (provisional tolerance 5e-1)",
            "batched row 0: max |Δ| = 0.05 to the reference (bound 1e0)",
            "cached decode: cached-versus-stateless gap max |Δ| = 3.125e-1 at step 30 (diagnostic only; at most 6e-1 through the truth)",
            "unwindowed: positions 1088..1237: max |Δ| = 3.5923573e1"))
        self.assertEqual(RECORD.largest_deviation(text), 0.05)
        self.assertIsNone(RECORD.largest_deviation("mean |Δ| = 1"))
        flan = "FLAN-T5-small CUDA/F32 {}: cosine=1.000000000000 max_abs={} failures_1e-4=0 actual_f32le_sha256=0a".format
        self.assertEqual(RECORD.largest_deviation(flan("encoder", "0.000000494") + "\n" + flan("first", "0.000034332")), 3.4332e-5)

    def test_the_panic_message_is_read_with_its_place(self):
        """Newer toolchains print the thread's id, older ones do not."""
        for thread in ("thread 'cuda::x' (12) panicked at", "thread 'cuda::x' panicked at"):
            self.assertEqual(RECORD.failure_message(f"ok\n{thread} tests/a.rs:1:5:\nwrong\nstack backtrace:"), "tests/a.rs:1:5: wrong")
        self.assertIsNone(RECORD.failure_message("ok"))
        long = RECORD.failure_message(f"thread 'cuda::x' panicked at tests/a.rs:1:5:\n{'x' * 1000}\n")
        self.assertEqual(long, "tests/a.rs:1:5: " + "x" * (RECORD.MESSAGE - 16) + "...")

    def test_suite_lines_become_figures(self):
        """The first line of a test shares its line with the test's name."""
        line = "Llama 3 (eager attention): stateless 5.42e-4, unpadded 5.41e-4, cached 4.71e-4, cached vs stateless 0.00e0 (largest relative 4.43e-4, logit scale 1.32)"
        self.assertEqual(RECORD.parity("test cuda::x ... " + line), {"Llama 3 (eager attention)": {
            "stateless": 5.42e-4, "unpadded": 5.41e-4, "cached": 4.71e-4, "cached_versus_stateless": 0.0,
            "largest_relative": 4.43e-4, "logit_scale": 1.32}})
        self.assertEqual(RECORD.goldens("olmo2: largest stateless logit gap 2.68e-3, hidden-state gap 1.27e-2 (scale 7.76)"),
                         {"olmo2": {"logits": 2.68e-3, "hidden_states": 1.27e-2, "hidden_state_scale": 7.76}})

    def test_reports_are_found_behind_a_test_name(self):
        """Other JSON lines are ignored."""
        text = 'test speed ... BENCH {"a": 1}\nBENCH {"a": 2}\nOFFICIAL {"a": 3}\nPOPULATION {"b": {"c": 4}}\n'
        self.assertEqual(RECORD.reports(text), {"speed": [{"a": 1}, {"a": 2}], "populations": [{"b": {"c": 4}}]})

    def test_long_tables_stay_in_the_logs(self):
        """Per-block tables are dropped and profile lists cut, but the time of all matrix products is kept."""
        block = {"sequence": "prompt 0", "local_error": {}, "residual_error": {}, "relative_residual_error_after_block": [],
                 "local_error_ratio": {"official": {}}}
        self.assertEqual(RECORD.condensed({"trials": 2, "blocks": [block]}),
                         {"trials": 2, "blocks": [{"sequence": "prompt 0", "local_error_ratio": {"official": {}}}]})
        kernels = [{"name": str(index)} for index in range(RECORD.LISTED + 1)]
        self.assertEqual(RECORD.condensed({"kernels": kernels})["kernels"], kernels[:-1])
        kernels += [{"name": f"matmul_entry_{index}", "microseconds": 1.5} for index in range(2)]
        self.assertEqual(RECORD.condensed({"kernels": kernels})["matrix_product_microseconds"], 3.0)
        self.assertIn("local_error", block)

    def test_a_job_header_names_its_device_and_source(self):
        """A summary without its EXIT line belongs to a job that was still running, and is refused."""
        text = "\n".join((
            "host=node job=7 name=tfm-cuda-lane1 args=suites half:x:f16 start=2026-01-01T00:00:00-05:00",
            f"campaign=shortfalls-x commit={'a' * 40} dirty_entries=0",
            "GPU 0, NVIDIA L40S, 8.9, 610.57.04, 46068, 350.00",
            "| NVIDIA-SMI 610.57.04   KMD Version: 610.57.04   CUDA UMD Version: 13.3   |",
            "EXIT status=30 end=2026-01-01T01:00:00-05:00"))
        header = RECORD.job_header(text)
        self.assertEqual((header["id"], header["groups"], header["status"], header["dirty_entries"]),
                         (7, ["suites", "half:x:f16"], 30, 0))
        self.assertEqual(header["gpu"], {"name": "NVIDIA L40S", "compute_capability": 8.9, "driver": "610.57.04",
                                         "driver_cuda_version": "13.3", "memory_mib": 46068, "power_limit_watts": 350.0})
        self.assertEqual(header["end"], "2026-01-01T01:00:00-05:00")
        with self.assertRaisesRegex(ValueError, "job 7 were copied before it ended"):
            RECORD.job_header(text.rpartition("\n")[0])
        with self.assertRaisesRegex(ValueError, "lacks its header"):
            RECORD.job_header(text.replace("campaign=", ""))

    def campaign(self, root, summary_end="EXIT status=30 end=2026-01-02T04:00:00-05:00\n"):
        """Writes a campaign of one job with a passed step, a documented refusal, and a failure."""
        folder = Path(root) / "campaign"
        job = folder / "logs/tfm-cuda-lane1.7"
        job.mkdir(parents=True)
        (folder / "jobs").mkdir()
        (folder / "jobs/commit").write_text("a" * 40 + "\n", encoding="utf-8")
        (folder / "jobs/binaries.sha256").write_text(
            f"# commit={'a' * 40} cargo_lock_sha256={'b' * 64}\n# toolchain=rustc 1.99.1 profile=release\n"
            f"# built by job 6 on node at noon; cuda/12.8, nvcc V12.8.61\n{'c' * 64}  main-lib\n", encoding="utf-8")
        (folder / "logs/qacct.txt").write_text("", encoding="utf-8")
        (folder / "logs/cpu-main-lib.log").write_text("test result: ok. 3 passed\n", encoding="utf-8")
        (job / "summary.txt").write_text(
            "host=node job=7 name=tfm-cuda-lane1 args=flan half:x:bf16 start=2026-01-01T23:30:00-05:00\n"
            f"campaign=shortfalls-x commit={'a' * 40} dirty_entries=0\n"
            "GPU 0, NVIDIA L40S, 8.9, 610.57.04, 46068, 350.00\n| CUDA Version: 13.3 |\n"
            "NOTE flan refused the TF32 device, which is the gate's documented rule\n"
            "NOTE x-bf16--greedy has too few decisive greedy steps\n" + summary_end, encoding="utf-8")
        steps = {"x-bf16--prompt": (0, "prompt 0: max |Δ| = 0.25 at 3\n"), "flan--release-gate": (101, "refused\n"),
                 "x-bf16--greedy-min0": (101, "thread 'cuda::t' (7) panicked at tests/t.rs:9:5:\nstep 23 exceeds its bound\n")}
        (job / "steps.tsv").write_text("label\trc\tsecs\tgpu_peak_mib\tresult\n" + "".join(
            f"{name}\t{status}\t1\t10\tdone\n" for name, (status, _) in steps.items()), encoding="utf-8")
        for name, (_, text) in steps.items():
            (job / f"{name}.log").write_text(text, encoding="utf-8")
        return folder

    def test_a_draft_asks_for_every_explanation(self):
        """A noted refusal is documented, any other failure is a finding, and an unfinished draft makes no record."""
        with tempfile.TemporaryDirectory() as root:
            folder = self.campaign(root)
            with contextlib.redirect_stderr(io.StringIO()) as told:
                self.assertEqual(RECORD.main(["--draft", str(folder)]), 0)
            narrative = json.loads((folder / "narrative.json").read_text(encoding="utf-8"))
            self.assertEqual(narrative["documented_outcomes"], [
                {"steps": ["7/flan--release-gate"], "outcome": "flan refused the TF32 device, which is the gate's documented rule"}])
            finding, = narrative["findings"]
            self.assertEqual((finding["steps"], finding["cause"], finding["state"]), (["7/x-bf16--greedy-min0"], "", ""))
            self.assertIn("step 23 exceeds its bound", finding["what"])
            self.assertEqual((narrative["date_utc"], narrative["command"]),
                             ("2026-01-02", f"scripts/cuda/rerun.sh submit {'a' * 40}"))
            self.assertIn("/scope, /findings/0/cause, /findings/0/state", told.getvalue())
            with self.assertRaisesRegex(ValueError, "still lacks: /scope, /findings/0/cause, /findings/0/state"):
                RECORD.build(folder)
            with self.assertRaises(FileExistsError):
                RECORD.main(["--draft", str(folder)])
            narrative["scope"] = finding["cause"] = finding["state"] = "written"
            (folder / "narrative.json").write_text(json.dumps(narrative), encoding="utf-8")
            record = RECORD.build(folder)
            self.assertEqual((record["passed"], record["advertised_supported"], record["cuda_toolkit"]),
                             (False, False, "cuda/12.8, nvcc V12.8.61"))
            self.assertEqual(record["jobs"][0]["steps"][0]["largest_deviation_from_reference"], 0.25)
            self.assertIn("narrative.json", record["campaign_files_sha256"])

    def test_a_call_without_exactly_one_folder_is_answered_with_the_usage(self):
        """Nothing is written then, neither a record nor a narrative."""
        for arguments in ([], ["--draft"], ["one", "two"], ["--draft", "one", "two"]):
            with self.subTest(arguments=arguments):
                told, printed = io.StringIO(), io.StringIO()
                with contextlib.redirect_stderr(told), contextlib.redirect_stdout(printed):
                    self.assertEqual(RECORD.main(arguments), 2)
                self.assertEqual((told.getvalue(), printed.getvalue()),
                                 ("usage: record.py [--draft] CAMPAIGN_FOLDER\n", ""))

    def test_a_campaign_with_a_running_job_makes_no_draft(self):
        """Its missing steps would look as if they had never been asked for."""
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, "copied before it ended"):
                RECORD.draft(self.campaign(root, summary_end=""))

    def test_jobs_of_other_commits_are_read_like_the_campaign_s(self):
        """Their steps and measurements are listed, and each of their failed steps needs a reason in ``cluster_jobs``."""
        with tempfile.TemporaryDirectory() as root:
            folder = self.campaign(root)
            narrative = {**RECORD.draft(folder), "scope": "written"}
            narrative["findings"][0].update(cause="written", state="written")
            other = folder / "snapshots/tfm-cuda-speed.8"
            other.mkdir(parents=True)
            campaign = folder / "logs/tfm-cuda-lane1.7"
            (other / "summary.txt").write_text((campaign / "summary.txt").read_text(encoding="utf-8")
                                               .replace("job=7", "job=8").replace("a" * 40, "d" * 40), encoding="utf-8")
            (other / "steps.tsv").write_text(
                "label\trc\tsecs\tgpu_peak_mib\tresult\nx--speed\t0\t5\t10\tdone\nx--profile\t1\t5\t10\t\n", encoding="utf-8")
            (other / "x--speed.log").write_text('BENCH {"dtype": "f16"}\n', encoding="utf-8")
            (other / "x--profile.log").write_text("no such tool\n", encoding="utf-8")

            def build(*jobs):
                """The record with these entries of ``cluster_jobs``."""
                text = json.dumps({**narrative, "cluster_jobs": list(jobs)})
                (folder / "narrative.json").write_text(text, encoding="utf-8")
                return RECORD.build(folder)

            for jobs in ([], [{"job": 8}], [{"job": 8, "failed_steps": {"x--profile": "why", "x--speed": "why"}}]):
                with self.subTest(jobs=jobs), self.assertRaisesRegex(ValueError, r"list job 8 .* \['x--profile'\]"):
                    build(*jobs)
            record = build({"job": 8, "failed_steps": {"x--profile": "why"}})
            self.assertEqual(record["speed"], [{"job": 8, "step": "x--speed", "dtype": "f16"}])
            job, = record["snapshot_jobs"]
            self.assertEqual((job["id"], job["source_commit"], [step["exit_code"] for step in job["steps"]]), (8, "d" * 40, [0, 1]))
            self.assertEqual([job["id"] for job in record["jobs"]], [7])
            self.assertIn("snapshots/tfm-cuda-speed.8/x--profile.log", record["campaign_files_sha256"])

    def test_diagnosis_logs_join_the_sections_of_their_job(self):
        """Each folder needs a description, and each log a measurement."""
        with tempfile.TemporaryDirectory() as root:
            log = Path(root) / "diagnosis/9/x--order.log"
            log.parent.mkdir(parents=True)
            log.write_text('SUMMATION_ORDER {"trials": 3}\n', encoding="utf-8")
            sections = {"summation_order": []}
            RECORD.diagnosis(Path(root), {"diagnosis_jobs": {"9": {}}}, sections)
            self.assertEqual(sections, {"summation_order": [{"job": 9, "step": "x--order", "trials": 3}]})
            with self.assertRaisesRegex(ValueError, "the narrative describes"):
                RECORD.diagnosis(Path(root), {}, sections)
            log.write_text("nothing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "holds no measurement"):
                RECORD.diagnosis(Path(root), {"diagnosis_jobs": {"9": {}}}, sections)
        RECORD.diagnosis(Path("/nonexistent"), {}, {})

    def test_later_checks_bring_the_figures_of_their_logs(self):
        """Every file in ``checks/`` belongs to one described check, and a check prints at least one figure."""
        with tempfile.TemporaryDirectory() as root:
            folder = self.campaign(root)
            narrative = {**RECORD.draft(folder), "scope": "written", "cluster_jobs": [{"job": 7, "ran": "gpu.sh"}]}
            narrative["findings"][0].update(cause="written", state="written")
            written = folder / "narrative.json"
            written.write_text(json.dumps(narrative), encoding="utf-8")
            record = RECORD.build(folder)
            self.assertNotIn("later_checks", record)
            self.assertEqual(record["cluster_jobs"], narrative["cluster_jobs"])
            (folder / "checks").mkdir()
            (folder / "checks/sums.py").write_text("print()\n", encoding="utf-8")
            (folder / "checks/sums.log").write_text('SUMS {"a": 1}\nsums {"a": 2}\nWIDE_SUMS {"b": {"c": 3}}\n', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "the narrative describes"):
                RECORD.build(folder)
            check = {"files": ["sums.py", "sums.log"], "what": "Two sums."}
            narrative["later_checks"] = [check]
            written.write_text(json.dumps(narrative), encoding="utf-8")
            record = RECORD.build(folder)
            self.assertEqual(record["later_checks"], [{**check, "figures": [{"a": 1}, {"b": {"c": 3}}]}])
            self.assertIn("checks/sums.log", record["campaign_files_sha256"])
            (folder / "checks/sums.log").write_text("nothing\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hold no figures"):
                RECORD.build(folder)

    def test_accounting_blocks_are_keyed_by_job(self):
        """Only the kept fields survive."""
        text = "\n".join(("=" * 62, "qname        gpu", "jobnumber    7", "exit_status  30", "owner        x",
                          "=" * 62, "qname        a", "jobnumber    8"))
        self.assertEqual(RECORD.accounting(text), {7: {"qname": "gpu", "exit_status": "30"}, 8: {"qname": "a"}})

    def test_every_failure_needs_exactly_one_explanation(self):
        """Neither a hidden failure nor an invented one passes."""
        def narrative(outcomes, findings):
            """A narrative that explains the given steps."""
            return {"documented_outcomes": [{"steps": outcomes}], "findings": [{"steps": findings}]}
        RECORD.check_explanations(narrative(["7/a"], ["7/b"]), {"7/a", "7/b"})
        for outcomes, findings, message in ((["7/a"], [], "without an explanation"), (["7/a"], ["7/b", "7/c"], "did not fail"),
                                            (["7/a"], ["7/a", "7/b"], "explained twice")):
            with self.assertRaisesRegex(ValueError, message):
                RECORD.check_explanations(narrative(outcomes, findings), {"7/a", "7/b"})


if __name__ == "__main__":
    unittest.main()
