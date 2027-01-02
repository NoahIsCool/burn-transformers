"""Validate the January 2 CUDA record and the texts that compare it with December's.

The record ``acceptance/measurements/cuda-l40s-20270102.json`` repeats the gates of
``cuda-l40s-20261224.json`` with the commit that computes the attention of F16 and
BF16 models in F32. It is made in the same way, so this file borrows the helpers of
``test_cuda_l40s_record.py``, and reads the repository-only logs through
:func:`repository_evidence.repository_evidence` as that file does.

The tests rebuild the record from its logs. They require the two failures that are
left to stay open, every F32 gate to print December's figures, and the same files to
have been read. They compare the tables and sentences of the January section in
``RELEASE_GATES.md``, and the other documents that quote it, with both records.
"""

from datetime import datetime
import json
import re
import unittest

from repository_evidence import PACKAGE_CONTENTS, repository_evidence
from test_cuda_l40s_record import (
    CAMPAIGN as DECEMBER, CHECKPOINTS, L40S, MEASUREMENTS, MODEL_FREE, RECORD as DECEMBER_RECORD, ROOT, V100,
    difference, recorder, rounds_to, table,
)


RECORD = MEASUREMENTS / "cuda-l40s-20270102.json"
CAMPAIGN = MEASUREMENTS / "cuda-l40s-20270102"
HEADING = "### CUDA campaign (January 2)\n"
#: The jobs of each campaign that ran gates on the L40S. Both start with the suites.
LANES = {DECEMBER: (9408566, 9408610, 9408611), CAMPAIGN: (9554825, 9554826)}
NUMBER = r"[0-9.]+(?:e-?[0-9]+)?"
#: One prompt of a gate that an envelope judges: its name, largest deviation and position, and mean.
PROMPT = re.compile(rf"^(?:test \S+ \.\.\. )?(prompt \d): \d+ tokens, max \|Δ\| = ({NUMBER}) at position (\d+)[^,]*, "
                    rf"mean \|Δ\| = ({NUMBER})(?: \(bound ({NUMBER})\))?", re.M)
#: The same for the cached rows of the greedy decode.
DECODE = re.compile(rf"^cached decode \(cached rows\): \d+ rows from position \d+, max \|Δ\| = ({NUMBER}) at step \d+ "
                    rf"\(bound ({NUMBER})\), mean \|Δ\| = ({NUMBER}) \(bound ({NUMBER})\)", re.M)
#: How far a cached row lies from the row of a pass without a cache. The gates print it and do not judge it.
GAP = re.compile(rf"cached-versus-stateless gap max \|Δ\| = ({NUMBER}) at step")


def section(heading):
    """One campaign section of ``RELEASE_GATES.md``, and the same text as single-spaced words without code marks."""
    text = (ROOT / "RELEASE_GATES.md").read_text(encoding="utf-8")
    found = text.split(heading, 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
    return found, " ".join(found.replace("`", "").split())


def words(name):
    """A document, or the comments of a Rust file, as single-spaced words without marks and without the targets of links."""
    text = (ROOT / name).read_text(encoding="utf-8")
    if name.endswith(".rs"):
        text = "\n".join(re.findall(r"^\s*//[/!]?(.*)$", text, re.M))
    return " ".join(re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", text).replace("`", "").replace("**", "").split())


def logs(campaign, jobs=None):
    """The step logs of a campaign's jobs by step name; without ``jobs``, those of its gates on the L40S."""
    folder = repository_evidence(campaign / "narrative.json").parent / "logs"
    return {log.stem: log.read_text(encoding="utf-8")
            for job in jobs or LANES[campaign] for log in sorted(folder.glob(f"*.{job}/*.log"))}


class JanuaryCudaRecordTests(unittest.TestCase):
    """Tie the January record to its logs, and the documentation to both records."""

    @classmethod
    def setUpClass(cls):
        """Read both published records and the January section."""
        cls.record = json.loads(RECORD.read_text(encoding="utf-8"))
        cls.december = json.loads(DECEMBER_RECORD.read_text(encoding="utf-8"))
        cls.section, cls.words = section(HEADING)
        cls.words = cls.words.replace("**", "")

    def quote(self, text):
        """Requires the January section to contain ``text``."""
        self.assertIn(text, self.words)

    def header(self, *cells):
        """Requires a table of the section to have exactly these columns."""
        self.assertIn(f"\n| {' | '.join(cells)} |\n", self.section)

    def steps(self, gpu, prefix):
        """The steps of one checkpoint and dtype on one GPU, by the name of their check."""
        return {step["step"].split("--")[1]: (f"{job['id']}/{step['step']}", step)
                for job in self.record["jobs"] if job["gpu"]["name"] == gpu
                for step in job["steps"] if step["step"].split("--")[0] == prefix}

    def test_every_recorded_value_is_rebuilt_from_the_logs(self):
        """A later script may add fields, but it may not change or drop one."""
        folder = repository_evidence(CAMPAIGN / "narrative.json").parent
        self.assertIsNone(difference(self.record, recorder().build(folder)))

    def test_the_jobs_announced_every_documented_outcome(self):
        """The notes in the jobs' own summaries separate the documented outcomes from the findings in the same way."""
        draft = recorder().draft(repository_evidence(CAMPAIGN / "narrative.json").parent)
        for kind in ("documented_outcomes", "findings"):
            self.assertEqual({step for entry in draft[kind] for step in entry["steps"]},
                             {step for entry in self.record[kind] for step in entry["steps"]})
        self.assertEqual(draft["date_utc"], self.record["date_utc"])

    def test_two_of_four_failures_are_left_and_stay_open(self):
        """The campaign does not pass and promotes nothing; the two other gates pass now."""
        self.assertIs(self.record["passed"], False)
        self.assertIs(self.record["advertised_supported"], False)
        names = [[finding["id"] for finding in record["findings"]] for record in (self.december, self.record)]
        self.assertEqual(len(names[0]), 4)
        self.assertEqual(names[1], ["smollm-135m-f16-prompt", "gemma-bf16-long-cached"])
        self.assertLess(set(names[1]), set(names[0]))
        for finding in self.record["findings"]:
            self.assertTrue(finding["steps"] and finding["what"] and finding["cause"])
            self.assertTrue(finding["state"].startswith("Open"))
        for prefix, check in (("qwen3-4b-bf16", "greedy"), ("qwen2-7b-bf16", "prompt"), ("qwen2-7b-bf16", "greedy-min0")):
            with self.subTest(gate=f"{prefix}--{check}"):
                self.assertEqual(self.steps(L40S, prefix)[check][1]["exit_code"], 0)
        self.quote("Two of December's four failures are gone: Qwen3-4B and Qwen2-7B pass in BF16. Two remain: SmolLM-135M in F16, "
                   "and a comparison of gemma-3-4b-it in BF16 with itself. So the campaign as a whole does not pass.")

    def test_every_f32_gate_passes_with_december_s_figures(self):
        """The change concerns F16 and BF16 only, so no F32 gate may print another deviation."""
        def deviations(record):
            """Largest deviation of every F32 step by GPU and step, with the steps' exit codes."""
            return {(job["gpu"]["name"], step["step"]): (step["exit_code"], step.get("largest_deviation_from_reference"))
                    for job in record["jobs"] for step in job["steps"]
                    if "-f32--" in step["step"] or step["step"] == "flan-t5-small--release-gate"}

        now, before = deviations(self.record), deviations(self.december)
        self.assertEqual(now, {key: before[key] for key in now})
        self.assertEqual([key for key, (status, _) in now.items() if status], [(L40S, "flan-t5-small--release-gate")])
        missing = {step.split("-f32")[0] for gpu, step in set(before) - set(now) if gpu == V100}
        self.assertEqual(missing, {"smollm3-3b", "gpt-oss-1layer"})
        self.assertFalse([key for key in set(before) - set(now) if key[0] == L40S])
        self.quote("F32: every gate prints the same deviations as in December.")

    def test_both_campaigns_judge_by_the_same_limits(self):
        """Every step that ran in both has the same F32 tolerances in its command and the same half-precision bounds in its log."""
        def limits(text):
            """The tolerances of a step's environment and the bounds that its gate derived."""
            return (dict(re.findall(r"^== env TRANSFORMERS_\w+?_((?:LONG_|MEAN_)?TOLERANCE)=(\S+)$", text, re.M)),
                    re.findall(r"^(?:test \S+ \.\.\. )?B?F16 bounds of ([^:]+): max (\S+), mean (\S+)", text, re.M))

        before, now = ({step: limits(text) for step, text in logs(campaign).items()} for campaign in (DECEMBER, CAMPAIGN))
        shared = set(before) & set(now)
        self.assertEqual({step for step in now if re.search(r"-(f32|bf16|f16)--", step)} - shared, set())
        for step in sorted(shared):
            with self.subTest(step=step):
                self.assertEqual(now[step], before[step])
        self.quote("No tolerance was changed and no checkpoint is promoted.")
        for name, cell, *_ in table(self.section, "Checkpoint", "F32, L40S"):
            named = re.fullmatch(r"[0-9.]+ \(([0-9.]+)\)", cell)
            if named:
                with self.subTest(checkpoint=name):
                    step = f"{CHECKPOINTS[name]}-f32--" + ("long-logits" if "tokens" in name else "prompt")
                    self.assertEqual(now[step][0]["LONG_TOLERANCE" if "tokens" in name else "TOLERANCE"], named.group(1))

    def test_the_files_and_tools_are_december_s(self):
        """Checkpoints and references have the digests of the older campaign, whose test ties them to earlier records."""
        for field in ("toolchain", "cuda_toolkit"):
            self.assertEqual(self.record[field], self.december[field])
        self.assertEqual(*({(job["gpu"]["name"], job["gpu"]["driver"]) for job in record["jobs"]}
                           for record in (self.record, self.december)))
        digests = [repository_evidence(campaign / "narrative.json").parent.joinpath("logs/identities.sha256")
                   .read_text(encoding="utf-8") for campaign in (DECEMBER, CAMPAIGN)]
        self.assertEqual(*(sorted(text.splitlines()) for text in digests))
        self.quote(f"all {len(digests[1].splitlines())} files have December's SHA-256")

    def test_the_gate_table_repeats_the_record(self):
        """Every figure is the largest deviation of its steps, and a cell says "fails" exactly for a finding."""
        findings = [set(finding["steps"]) for finding in self.record["findings"]]
        rows = table(self.section, "Checkpoint", "F32, L40S")
        self.assertEqual([row[0] for row in rows], [*CHECKPOINTS, "FLAN-T5-small"])
        for name, *cells in rows[:-1]:
            for cell, gpu, dtype in zip(cells, (L40S, V100, L40S, L40S), ("f32", "f32", "bf16", "f16")):
                with self.subTest(checkpoint=name, gpu=gpu, dtype=dtype):
                    steps = {check: entry for check, entry in self.steps(gpu, f"{CHECKPOINTS[name]}-{dtype}").items()
                             if check not in MODEL_FREE and (not name.startswith("gemma") or check == "refusal"
                                                             or check.startswith("long") == ("tokens" in name))}
                    values = [step["largest_deviation_from_reference"] for _, step in steps.values()
                              if "largest_deviation_from_reference" in step]
                    figure = re.match(r"[0-9.]+(?:e-[0-9]+)?", cell)
                    self.assertEqual(bool(figure), bool(values))
                    if figure:
                        self.assertTrue(rounds_to(max(values), figure.group()), (cell, max(values)))
                    failed = [index for index, named in enumerate(findings, 1) if named & {key for key, _ in steps.values()}]
                    self.assertEqual([int(index) for index in re.findall(r"\*\*fails\*\* \((\d)\)", cell)], failed)
        v100 = self.steps(V100, "flan-t5-small")["release-gate"][1]
        self.assertTrue(rounds_to(v100["largest_deviation_from_reference"], rows[-1][2]))
        self.assertEqual(rows[-1][1], "refuses TF32, as intended")

    def test_the_checks_that_failed_in_december_are_compared_with_their_bounds(self):
        """Both campaigns judged by the same bounds, and the table gives what each of them printed."""
        found = []
        for campaign in (DECEMBER, CAMPAIGN):
            printed = logs(campaign)
            most, most_bound, mean, mean_bound = map(float, DECODE.search(printed["qwen3-4b-bf16--greedy"]).groups())
            qwen2 = {name: (float(value), float(bound)) for name, _, _, value, bound in PROMPT.findall(printed["qwen2-7b-bf16--prompt"])}
            text = printed["smollm-135m-f16--prompt"]
            _, first, position, average, average_bound = PROMPT.search(text).groups()
            self.assertEqual(position, "0")
            bound = re.search(rf"^prompt 0: max \|Δ\| = {NUMBER} exceeds the half-precision bound ({NUMBER}) of prompt 0$", text, re.M)
            gemma = [tuple(map(float, re.search(rf"^cached chunk 0\.\.1000 at position 999: max \|Δ\| = ({NUMBER}) to the {other} "
                                                rf"\({limit} ({NUMBER})\)$", printed["gemma-bf16--long-cached-min0"], re.M).groups()))
                     for other, limit in (("stateless pass", "provisional tolerance"), ("reference", "bound"))]
            found.append([(most, most_bound), (mean, mean_bound), qwen2["prompt 1"], (float(first), float(bound.group(1))),
                          (float(average), float(average_bound)), *gemma])
        self.header("Check", "December 24", "January 2", "Bound")
        rows = table(self.section, "Check", "December 24")
        self.assertEqual([row[0] for row in rows], [
            "Qwen3-4B, BF16, cached decode, largest deviation", "Qwen3-4B, BF16, cached decode, mean", "Qwen2-7B, BF16, prompt 1, mean",
            "SmolLM-135M, F16, prompt 0, largest deviation (1)", "SmolLM-135M, F16, prompt 0, mean (1)",
            "gemma-3-4b-it, BF16, position 999 of a cached chunk, from the stateless pass (2)", "The same logits, from the official ones"])
        passes = []
        for (name, *cells), (before, bound), (now, same_bound) in zip(rows, *found):
            with self.subTest(check=name):
                self.assertEqual(bound, same_bound)
                for cell, value in zip(cells, (before, now, bound)):
                    self.assertTrue(rounds_to(value, cell.removesuffix(", provisional")), (cell, value))
                passes.append((before <= bound, now <= bound))
        self.assertEqual(passes, [(False, True)] * 3 + [(False, False)] * 3 + [(True, True)])

    def test_the_fused_graph_beside_qwen2_7b_is_quoted_as_recorded(self):
        """On prompt 1 the gate's calibration prints how far PyTorch's fused attention on the CPU is from the truth."""
        printed = logs(CAMPAIGN)
        official, = re.findall(rf"^prompt 1 \(13 tokens\): official cpu-sdpa max .* mean \|Δ\| = ({NUMBER})$",
                               printed["qwen2-7b-bf16--calibrate"], re.M)
        ours, = (float(mean) for name, _, _, mean, _ in PROMPT.findall(printed["qwen2-7b-bf16--prompt"]) if name == "prompt 1")
        self.assertAlmostEqual(ours, float(official), delta=0.001)
        self.assertTrue(rounds_to(float(official), "0.155"))
        self.quote("as close to the truth on prompt 1 as PyTorch's fused attention on the CPU (0.155)")
        prompt = {name: (float(most), float(bound)) for name, most, bound in re.findall(
            rf"^(prompt \d): \d+ tokens, max \|Δ\| = ({NUMBER}) at position 0 \(bound ({NUMBER})\)", printed["qwen2-7b-bf16--prompt"], re.M)}
        self.assertTrue(rounds_to(prompt["prompt 2"][0], "11.03") and rounds_to(prompt["prompt 2"][1], "16.3"))
        self.quote("The 11.03 of Qwen2-7B lies at the first token of prompt 2, where 16.3 is allowed. December's run stopped before that prompt.")
        self.assertNotIn("prompt 2", {name for name, *_ in PROMPT.findall(logs(DECEMBER)["qwen2-7b-bf16--prompt"])})

    def test_smollm_135m_passes_in_f16_on_the_v100(self):
        """The same gate on the GPU that adds more accurately."""
        steps = self.steps(V100, "smollm-135m-f16")
        self.assertEqual({check for check, (_, step) in steps.items() if step["exit_code"] == 0},
                         {"calibrate", "leave-one-out", "prompt", "greedy", "batched"})
        printed = logs(CAMPAIGN, [9554827])["smollm-135m-f16--prompt"]
        prompts = {name: (float(most), float(mean)) for name, most, _, mean, _ in PROMPT.findall(printed)}
        self.assertEqual(len(prompts), 3)
        self.assertTrue(rounds_to(prompts["prompt 0"][0], "0.364") and rounds_to(prompts["prompt 0"][1], "0.0363"), prompts)
        self.quote("SmolLM-135M passes in F16 on all prompts and in cached decoding, with 0.364 and a mean of 0.0363 on prompt 0.")

    def test_no_largest_deviation_at_a_first_token_changed(self):
        """The first token attends only to itself, with probability 1, so its logits do not depend on the attention scores."""
        before, now = (logs(campaign) for campaign in (DECEMBER, CAMPAIGN))
        same = []
        for step, text in now.items():
            if re.search(r"-b?f16--prompt$", step):
                old = {name: (most, position) for name, most, position, *_ in PROMPT.findall(before[step])}
                for name, most, position, *_ in PROMPT.findall(text):
                    if position == "0" and old.get(name, ("", ""))[1] == "0":
                        with self.subTest(step=step, prompt=name):
                            self.assertEqual(most, old[name][0])
                            same.append((step, name))
        self.assertIn(("smollm-135m-f16--prompt", "prompt 0"), same)
        self.quote("That token attends only to itself, with probability 1, so its logits do not depend on the attention scores.")
        self.quote(f"The same holds for the {len(same) - 1} other half-precision prompts whose largest deviation lies at the first token "
                   "in both campaigns: not one of these figures changed.")

    def test_what_else_moved_is_quoted_as_recorded(self):
        """Means that only fell, means that moved both ways, gpt-oss near its limit, and cached rows that are no longer exact."""
        before, now = (logs(campaign) for campaign in (DECEMBER, CAMPAIGN))
        mean = re.compile(rf"^(?:test \S+ \.\.\. )?(prompt \d|cached decode \(cached rows\)|prompt \d decoded after a \d+-token prefill): "
                          rf"[^\n]*?mean \|Δ\| = ({NUMBER})", re.M)
        fell = {}
        for step, text in now.items():
            found = re.fullmatch(r"(.+)-b?f16--(?:prompt|greedy|greedy-min0)", step)
            if not found or step not in before:
                continue
            old = dict(mean.findall(before[step]))
            for name, value in mean.findall(text):
                if name in old:
                    fell.setdefault(found.group(1), set()).add(float(value) < float(old[name]))
        self.assertEqual({name for name, directions in fell.items() if directions == {True}}, {"qwen3-4b", "qwen2-7b"})
        self.assertTrue(all(directions == {True, False} for name, directions in fell.items() if not name.startswith("qwen")), fell)
        self.assertEqual(len(fell), 9)
        self.quote("The mean deviations of Qwen3-4B and Qwen2-7B fell on every prompt that both campaigns reached, and in cached decoding. "
                   "Those of every other model moved both ways.")

        largest = [max(float(value) for value in re.findall(rf"max \|Δ\| = ({NUMBER})", text["gpt-oss-bf16--prompt"])) for text in (before, now)]
        limits = {float(value) for text in (before, now) for value in re.findall(rf"at tolerance ({NUMBER}); skipped", text["gpt-oss-bf16--greedy"])}
        self.assertEqual(limits, {2.7})
        self.quote("Tolerances, bounds, and the limit 2.7 of gpt-oss are December's.")
        self.assertTrue(rounds_to(largest[0], "2.19") and rounds_to(largest[1], "2.56") and largest[1] < 2.7, largest)
        four = [float(dict(mean.findall(text["gpt-oss-4layer-bf16--prompt"]))["prompt 0"]) for text in (before, now)]
        self.assertTrue(rounds_to(four[0], "0.020") and rounds_to(four[1], "0.130"), four)
        self.quote("gpt-oss-20b comes close to its limit in BF16: 2.56 of 2.7, after 2.19 in December. With four layers its mean on prompt 0 "
                   "rose from 0.020 to 0.130. The cause was not examined.")

        def gaps(printed, dtype):
            """The gap of every decode in one dtype, by step."""
            return {step: float(value) for step, text in printed.items() if f"-{dtype}--" in step for value in GAP.findall(text)}

        counts = []
        for dtype, text in (("bf16", "0.875"), ("f16", "0.078")):
            with self.subTest(dtype=dtype):
                old, found = gaps(before, dtype), gaps(now, dtype)
                self.assertEqual(set(old.values()), {0})
                self.assertLess(0, min(found.values()))
                self.assertLessEqual(set(old), set(found))
                worst = max(found, key=found.get)
                self.assertTrue(worst.startswith("smollm3-3b-") and rounds_to(found[worst], text), (worst, found[worst]))
                self.assertEqual({re.search(r"cached decode \(cached rows\): (\d+) rows", now[step]).group(1) for step in found}, {"32"})
                counts.append((len(old), len(found)))
        self.assertEqual([sum(count) for count in zip(*counts)], [9, 10])
        snapshot = repository_evidence(DECEMBER / "narrative.json").parent / "snapshots/tfm-cuda-full-f32.9409496/smollm-135m-f16--greedy.log"
        self.assertEqual([float(value) for value in GAP.findall(snapshot.read_text(encoding="utf-8"))], [0])
        gap, = GAP.findall(logs(CAMPAIGN, [9554827])["smollm-135m-f16--greedy"])
        self.assertTrue(rounds_to(float(gap), "0.057"), gap)
        self.quote("On the L40S, ten of these gates decode 32 steps in BF16 or F16 and then compare the cached rows with those of a pass "
                   "without a cache. In December nine got that far, and the rows were equal in each. Now they differ in all ten, by up to "
                   "0.875 in BF16 and 0.078 in F16 (both SmolLM3-3B). On the V100 the gap of SmolLM-135M in F16 went from 0 to 0.057. "
                   "The gates print these gaps and do not judge them. The cause was not measured.")

    def test_padded_rows_that_changed_are_quoted_as_recorded(self):
        """Rows of a padded batch equalled a pass over each row alone in December, and some no longer do."""
        row = re.compile(rf"^(?:test \S+ \.\.\. )?batched row (\d): max \|Δ\| = (?:{NUMBER} to the reference, )?({NUMBER}) to the "
                         rf"stateless pass(?: \(provisional tolerance ({NUMBER})\))?$", re.M)

        def rows(printed):
            """Every judged row of the half-precision gates: its difference, and the tolerance where the gate prints it."""
            return {(step, index): (float(value), limit) for step, text in printed.items() if re.search(r"-b?f16--batched$", step)
                    for index, value, limit in row.findall(text)}

        before, now = (rows(logs(campaign)) for campaign in (DECEMBER, CAMPAIGN))
        self.assertEqual(set(before), set(now))
        self.assertEqual({value for value, _ in before.values()}, {0})
        changed = {key: value for key, (value, _) in now.items() if value}
        worst = max(changed, key=changed.get)
        self.assertEqual(worst[0], "gemma-bf16--batched")
        self.assertEqual({float(limit) for _, limit in now.values() if limit}, {0.5})
        self.assertRegex((ROOT / "tests/gpt_oss_artifacts.rs").read_text(encoding="utf-8"), r"\(TensorDType::BF16, 0\.5\),\n\];")
        self.quote(f"On the L40S, {len({step for step, _ in now})} of these gates compare {len(now)} rows of a padded batch in BF16 or F16 "
                   f"with a pass over each row alone. In December all {len(before)} were equal. Now {len(changed)} differ, by up to "
                   f"{changed[worst]:.3f} (gemma-3-4b-it in BF16), where the gates allow 0.5.")
        snapshot = repository_evidence(DECEMBER / "narrative.json").parent / "snapshots/tfm-cuda-full-f32.9409496/smollm-135m-f16--batched.log"
        old, new = ([float(value) for _, value, _ in row.findall(text)] for text in (
            snapshot.read_text(encoding="utf-8"), logs(CAMPAIGN, [9554827])["smollm-135m-f16--batched"]))
        self.assertEqual((old, len(new), sum(value > 0 for value in new)), ([0, 0, 0], 3, 2))
        self.quote(f"On the V100, two of the three rows of SmolLM-135M in F16 differ, by up to {max(new):.3f}.")

    def test_qwen3_5_passes_on_the_l40s(self):
        """Its two gates in F16 and the comparison of its packed models with Flex, which ran on this GPU only."""
        steps = self.steps(L40S, "qwen3.5-0.8b")
        self.assertEqual({check for check, (_, step) in steps.items() if step["exit_code"] == 0}, {
            "cuda_public_chat_generation_matches_official_32_tokens",
            "cuda_padded_batch_matches_independent_prefill_decode_and_generation",
            "cuda_packed_q8_and_q4_models_match_flex_and_their_own_cache"})
        self.assertEqual(self.steps(V100, "qwen3.5-0.8b"), {})
        text = logs(CAMPAIGN)["qwen3.5-0.8b--cuda_packed_q8_and_q4_models_match_flex_and_their_own_cache"]
        cosines = re.findall(r"^(?:test \S+ \.\.\. )?(q[48]) CUDA/F16 (\w+) against (Flex/F32 cached|CUDA/F16 stateless) rows: lowest cosine (\S+) over", text, re.M)
        self.assertEqual(len(cosines), 6)
        self.assertTrue(0.999998 <= min(float(value) for *_, value in cosines) < 0.999999, cosines)
        self.quote("Qwen3.5-0.8B passes its three tests on the L40S, as in December: the official 32-token chat generation and a padded "
                   "batch in F16, and packed Q8 and Q4 models. The packed models agree with the same ones on Flex in F32 (cosine at least "
                   "0.999998) and with their own stateless pass.")
        self.quote("Qwen3.5-0.8B on the V100, and ROCm.")

    def test_the_random_orders_are_quoted_as_recorded(self):
        """December's orders of PyTorch's graph beside the new values, and the check on a CPU with the new attention."""
        found, = (entry["statistics"]["half products"] for entry in self.december["summation_order"]
                  if (entry["job"], entry["step"]) == (9409408, "smollm-135m-f16--order"))
        most, mean = found["prompt 0 max"], found["prompt 0 mean"]
        _, now, _, average, _ = PROMPT.search(logs(CAMPAIGN)["smollm-135m-f16--prompt"]).groups()
        self.assertEqual(most["crate"], float(now))
        self.assertEqual((most["trials"], most["share_beyond_bound"], most["share_at_least_crate"]), (200, 0.025, 0.01))
        self.quote("Of 200 orders of PyTorch's own graph on an L40S, 2.5% exceed the bound on the largest deviation, and 1% deviate at "
                   "least as much as this crate.")
        self.assertTrue(mean["quantiles"]["0.95"] < float(average) < mean["quantiles"]["1.0"])
        self.assertTrue(rounds_to(mean["quantiles"]["0.95"], "0.0398") and rounds_to(mean["quantiles"]["1.0"], "0.0482"))
        self.assertEqual(mean["share_beyond_bound"], 0.085)
        self.quote("The mean rose from 0.0424 to 0.0461. In the same 200 orders, 8.5% exceed the bound on the mean and the largest reaches "
                   "0.0482, but 95% stay at or below 0.0398. So 0.0461 is possible there, and rare.")

        check, = self.record["later_checks"]
        orders = {entry["population"]: entry for entry in check["figures"]}
        library, = (entry for other in self.december["later_checks"] if "smollm_f16_orders.py" in other["files"]
                    for entry in other["figures"] if entry["population"] == "library")
        self.assertEqual(set(orders), {"f32-attention", "tf32-probabilities"})
        for name, entry in orders.items():
            with self.subTest(population=name):
                self.assertEqual(entry["max"], library["max"])
                self.assertEqual(entry["orders_with_the_largest_deviation_at_the_first_token"], entry["orders"])
                self.assertAlmostEqual(entry["mean"]["bound"], library["mean"]["bound"], delta=1e-12)
                self.assertEqual(entry["mean"]["crate"], float(average))

        def shares(entry):
            """Percent of the orders beyond both bounds, and percent that reach this crate."""
            return [100 * entry[statistic][field] / entry["orders"] for field in ("orders_beyond_bound", "orders_at_least_crate")
                    for statistic in ("max", "mean")]

        self.quote("{:.0f}% and {:.0f}% of 2,000 orders exceed the two bounds there, about as many as with scores in F16, and {:.0f}% and "
                   "{:.0f}% deviate at least as much as this crate".format(*shares(orders["f32-attention"])))
        for field in (0, 1):
            self.assertAlmostEqual(shares(orders["f32-attention"])[field], shares(library)[field], delta=0.5)
        self.quote("With probabilities rounded to TF32, as on the L40S, the shares are {:.0f}%, {:.0f}%, {:.0f}%, and {:.0f}%.".format(
            *shares(orders["tf32-probabilities"])))

        pairs, = (entry["chunk_end"]["largest_difference_between_two_orders"]["half products"]
                  for entry in self.december["summation_order"] if (entry["job"], entry["step"]) == (9409242, "gemma-bf16--order"))
        self.assertEqual((pairs["quantiles"]["0.5"], pairs["quantiles"]["1.0"]), (0.625, 1.25))
        self.quote("Two random orders of PyTorch's graph differ there by 0.625 in the median and by up to 1.25, but with scores in BF16.")
        self.assertEqual(self.record["summation_order"], [])

    def test_the_suites_pass_on_both_gpus(self):
        """All 59 tests passed, and the chapters on goldens, parity and adapters quote the largest deviations of both GPUs."""
        everywhere = " ".join((ROOT / "RELEASE_GATES.md").read_text(encoding="utf-8").replace("`", "").split())
        suites = ("backend_parity--", "tiny_goldens_", "cuda_operations--", "lib--", "packed_cuda_kernels--")
        for gpu, job, quotes in ((L40S, 9554825, ("2.9e-3", "1.3e-2", "1.0e-2", "1.8e-3", "3.7e-2", "3.8e-3")),
                                 (V100, 9554827, ("1.1e-6", "3.7e-6", "7.6e-6", "9.4e-7", "2.8e-5", "1.1e-6"))):
            with self.subTest(gpu=gpu):
                steps = [step for entry in self.record["jobs"] if entry["id"] == job for step in entry["steps"]
                         if step["step"].startswith(suites)]
                self.assertEqual((len(steps), {step["exit_code"] for step in steps}), (59, {0}))
                key = next(key for key in self.record["tiny_goldens"] if key.startswith(gpu))
                goldens, parity = self.record["tiny_goldens"][key].values(), self.record["backend_parity"][key]
                plain, adapted, packed = ([case for name, case in parity.items() if ("adapter" in name, "packed" in name) == kind]
                                          for kind in ((False, False), (True, False), (True, True)))
                self.assertEqual((len(goldens), len(plain), len(adapted), len(packed)), (18, 38, 21, 2))

                def largest(cases):
                    """The largest deviation of any pass of these cases."""
                    return max(max(case["stateless"], case["unpadded"], case["cached"]) for case in cases)

                for value, text in zip((max(case["logits"] for case in goldens), max(case["hidden_states"] for case in goldens),
                                        largest(plain), max(case["largest_relative"] for case in plain),
                                        largest(adapted), largest(packed)), quotes):
                    with self.subTest(quote=text):
                        # The logs give three digits, so 3.75e-3 is as close to 3.7e-3 as to 3.8e-3.
                        unit = 10 ** (int(text.split("e")[1]) - 1)
                        self.assertAlmostEqual(value, float(text), delta=0.5001 * unit)
                        self.assertIn(text, everywhere)
        self.quote("Suites: all 59 tests pass on both GPUs.")
        self.assertIn("An L40S gives the same figures, and a Tesla V100, which multiplies in F32, deviates by at most 2.8e-5 and 1.1e-6 "
                      "in these two cases", everywhere)

    def test_activations_and_gradients_stay_within_their_limits(self):
        """The L40S needs the allowance for rounded weights for 27 gradients of two families, and the V100 for none."""
        everywhere = " ".join((ROOT / "RELEASE_GATES.md").read_text(encoding="utf-8").replace("`", "").split())
        reading = re.compile(rf": (\d+) readings, largest deviation ({NUMBER}) at \S+ \(scale ({NUMBER})\)$", re.M)
        beyond = re.compile(r"^(.+?), gradients, .* deviates by \S+, beyond \S+, and roundings of the weights alone move it", re.M)
        for gpu, job, limit in ((L40S, 9554825, 1e-2), (V100, 9554827, 2e-5)):
            printed = logs(CAMPAIGN, [job])
            shares = {}
            for kind in ("hooked_families", "gradients"):
                found = [(int(count), float(value) / (limit + limit * float(scale)))
                         for count, value, scale in reading.findall(printed[f"backend_parity--cuda_{kind}_match_flex"])]
                shares[kind] = sum(count for count, _ in found), max(share for _, share in found)
            families = beyond.findall(printed["backend_parity--cuda_gradients_match_flex"])
            with self.subTest(gpu=gpu):
                self.assertEqual([count for count, _ in shares.values()], [18_688, 10_954])
                self.assertLess(shares["hooked_families"][1], 0.22)
                self.assertEqual({name: families.count(name) for name in set(families)},
                                 {"Qwen3.5": 19, "Muse Glimmer": 8} if gpu == L40S else {})
                self.assertEqual(shares["gradients"][1] > 1, gpu == L40S)
        self.assertIn("An RTX 3090 and an L40S each need this for 27 of 10,954 gradients, all of them in Qwen3.5 and Muse Glimmer. The "
                      "18,688 activations stay within 22 % of the bound on both. A Tesla V100, which multiplies in F32, stays within its "
                      "bound everywhere.", everywhere)

    def test_one_attention_call_got_more_accurate(self):
        """The errors of a single call in units of its output's rounding, from the same test in both campaigns."""
        line = re.compile(r"^(?:test \S+ \.\.\. )?(B?F16) default attention: root-mean-square error (\S+), largest (\S+) \(units", re.M)
        step = "cuda_operations--cuda_half_attention_stays_within_its_rounding_steps"
        december = repository_evidence(DECEMBER / "narrative.json").parent / "snapshots"
        before = {gpu: dict((dtype, values) for dtype, *values in line.findall(
            (december / job / f"{step}.log").read_text(encoding="utf-8")))
            for gpu, job in (("L40S", "tfm-cuda-lane1.9409242"), ("V100", "tfm-cuda-full-f32.9409496"))}
        now = {gpu: dict((dtype, values) for dtype, *values in line.findall(logs(CAMPAIGN, [job])[step]))
               for gpu, job in (("L40S", 9554825), ("V100", 9554827))}
        self.header("GPU, dtype", "Root mean square, December 24", "January 2", "Largest, December 24", "January 2")
        rows = table(self.section, "GPU, dtype", "Root mean square, December 24")
        self.assertEqual([row[0] for row in rows], ["L40S, F16", "L40S, BF16", "V100, F16"])
        for name, *cells in rows:
            with self.subTest(case=name):
                gpu, dtype = name.split(", ")
                (root, largest), (root_now, largest_now) = before[gpu][dtype], now[gpu][dtype]
                self.assertEqual(cells, [root, root_now, largest, largest_now])
                self.assertLess(float(root_now), float(root))
                self.assertLess(float(largest_now), float(largest))

    def test_the_speed_table_repeats_both_records(self):
        """Tokens per second and memory of the same runs, and how much slower the second campaign is on a machine of the same kind."""
        def measured(record, jobs, job, step):
            """Tokens per second of the prompt and of the decode, the peak memory, and the speed of a whole generation, of one speed step."""
            report, = (entry for entry in record["speed"] if (entry["job"], entry["step"]) == (job, step))
            self.assertEqual([report[field] for field in ("prompt_tokens", "decode_steps", "repetitions", "warmups")], [512, 128, 10, 3])
            peak, = (entry["gpu_peak_mib"] for other in record[jobs] if other["id"] == job for entry in other["steps"] if entry["step"] == step)
            prompt, decode, whole = (tokens / report["phases"][phase]["median_seconds"]
                                     for phase, tokens in (("prefill", 512), ("decode_sync", 128), ("generate", 128)))
            return prompt, decode, peak, whole

        self.header("Checkpoint", "Prompt, December 24", "January 2", "Decode, December 24", "January 2", "Peak memory, December 24", "January 2")
        rows = table(self.section, "Checkpoint", "Prompt, December 24")
        self.assertEqual(len(rows), len(self.record["speed"]))
        self.quote("a 512-token prompt, then 128 cached greedy steps, batch 1, medians of 10 repetitions after 3 warm-ups.")
        slower = {}
        for name, *cells in rows:
            step = name.lower().replace(", ", "-") + "--speed"
            before = measured(self.december, "snapshot_jobs", 9408678, step)
            now = measured(self.record, "jobs", 9554829, step)
            for cell, value in zip(cells, (value for pair in zip(before[:3], now[:3]) for value in pair), strict=True):
                with self.subTest(checkpoint=name, cell=cell):
                    self.assertTrue(rounds_to(value, cell.removesuffix(" MiB").replace(",", "")), value)
            slower[name.split(",")[0]] = [100 * (1 - now[place] / before[place]) for place in (0, 1, 3)]
        prompt, decode, whole = zip(*slower.values())
        self.quote(f"Prompts run {min(prompt):.1f}% to {max(prompt):.1f}% slower than in December, and decoding {min(decode):.1f}% to "
                   f"{max(decode):.1f}%.")
        whole = dict(zip(slower, whole))
        self.quote(f"With generate_causal, which reads the prompt and decodes, SmolLM-135M is {whole['SmolLM-135M']:.1f}% slower, "
                   f"Llama-3.1-8B {whole['Llama-3.1-8B']:.1f}% slower, and Qwen3.5-0.8B {-whole['Qwen3.5-0.8B']:.1f}% faster. All 18 pull "
                   "requests are in these differences. What the attention costs by itself was not measured on CUDA.")
        machines = [re.findall(r"^(?:GPU \d+, |model name\s*: )(.+)$", repository_evidence(campaign / "narrative.json").parent.joinpath(
            folder, "summary.txt").read_text(encoding="utf-8"), re.M)
            for campaign, folder in ((DECEMBER, "snapshots/tfm-cuda-speed.9408678"), (CAMPAIGN, "logs/tfm-cuda-speed.9554829"))]
        self.assertEqual(machines[0], machines[1])
        self.assertEqual(len(machines[0]), 2)
        self.assertTrue(any("the speed runs used other machines than in December" in note for note in self.record["notes"]))
        self.quote("The two campaigns also used different machines, with the same model of GPU and of processor and the same driver.")
        self.assertIn(f"decode up to {max(decode):.1f}% slower than on December 24, with every other change since then included",
                      (ROOT / "MIGRATION.md").read_text(encoding="utf-8"))

    def test_the_list_of_cluster_jobs_agrees_with_the_evidence(self):
        """Each of the five jobs has the GPU, times and status of its logs and of the accounting, and the run took as long as stated."""
        listed = {entry["job"]: entry for entry in self.record["cluster_jobs"]}
        folder = repository_evidence(CAMPAIGN / "narrative.json").parent
        submitted = [line.split("\t") for line in (folder / "jobs/submitted.tsv").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(sorted(listed), sorted(int(job) for job, *_ in submitted))
        for job in self.record["jobs"]:
            with self.subTest(job=job["id"]):
                entry = listed[job["id"]]
                self.assertEqual([entry[name] for name in ("host", "gpu", "start", "end", "status", "source_commit")],
                                 [job["host"], job["gpu"]["name"], job["start"], job["end"], job["status"], job["source_commit"]])
                self.assertEqual(entry["ran"].split()[1:], job["groups"])
        usage = recorder().accounting((folder / "logs/qacct.txt").read_text(encoding="utf-8"))
        self.assertEqual(set(usage), set(listed))
        spans = []
        for job, found in usage.items():
            with self.subTest(job=job, source="qacct"):
                entry = listed[job]
                self.assertEqual(found["failed"], "0")
                self.assertEqual(entry["accounting"], {name: found[name] for name in entry["accounting"]})
                self.assertEqual(int(entry["accounting"]["exit_status"]), entry["status"])
                start, end = (datetime.fromisoformat(entry[name]) for name in ("start", "end"))
                self.assertAlmostEqual((end - start).total_seconds(), int(entry["accounting"]["ru_wallclock"]), delta=2)
                spans.append((start, end))
        spans.sort()
        last, waiting = spans[0][1], 0.0
        for start, end in spans[1:]:
            waiting += max(0.0, (start - last).total_seconds())
            last = max(last, end)
        self.quote(f"It took {(last - spans[0][0]).total_seconds() / 60:.0f} minutes from the start of the build to the end of the last job. "
                   f"In {waiting / 60:.0f} of them no job ran, because all waited in the queue.")
        groups = {group.split(":")[0] for job in self.record["jobs"] for group in job["groups"]}
        self.assertFalse(groups & {"order", "population", "llama", "profile"})
        self.quote("It is the last of 18 pull requests that were merged after December's commit")
        self.assertTrue(any(note.startswith("The files of b633c30c are those of bf55970a") and "18 pull requests were merged" in note
                            for note in self.record["notes"]))

    def test_december_s_section_says_what_changed_since(self):
        """It describes an older commit, so it opens with what holds today and no longer calls the first change missing."""
        _, december = section("### CUDA campaign (December 24)\n")
        self.assertIn("January 2, 2027: this section describes f05357cc.", december.replace("*", ""))
        self.assertNotIn("neither has been made", december)
        self.assertIn("It is finished on another branch and not on main.", december)
        self.assertIn("In the campaign of January 2 failures 2 and 3 no longer occur, and failures 1 and 4 do.",
                      re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", december))
        for document in ("SUPPORT.md", "ARCHITECTURE_COMPATIBILITY.md", "BENCHMARKS.md"):
            with self.subTest(document=document):
                self.assertIn("RELEASE_GATES.md#cuda-campaign-january-2", (ROOT / document).read_text(encoding="utf-8"))

    def test_the_book_names_the_failures_that_are_left(self):
        """The chapter on backends links to the January section. The published crate omits the book."""
        if PACKAGE_CONTENTS.is_packaged_archive(ROOT):
            self.skipTest("the book is repository-only")
        chapter = " ".join((ROOT / "book/src/building-blocks/backends.md").read_text(encoding="utf-8").split())
        self.assertIn("RELEASE_GATES.md#cuda-campaign-january-2", chapter)
        self.assertIn("Two checks with 16-bit weights fail on the L40S. SmolLM-135M in F16", chapter)


if __name__ == "__main__":
    unittest.main()
