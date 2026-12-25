"""Validate the December 24 CUDA record without checkpoints, a cluster, or a GPU.

The record ``acceptance/measurements/cuda-l40s-20261224.json`` is published with
the crate. Its logs, job scripts and explanations live in the repository-only
directory of the same name, so every read of those goes through
:func:`repository_evidence.repository_evidence`; in the extracted package those
tests skip, and in a Git checkout a missing file fails them.

The tests rebuild the record from the logs, require each F32 gate to have passed
within the tolerance that its own command line set, require every reference
bundle to be one that an earlier record names, require the list of cluster jobs
to agree with the logs and the cluster's accounting, and compare the tables and
figures of the campaign section in ``RELEASE_GATES.md`` with the record.
"""

from datetime import datetime
import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import unittest

from repository_evidence import repository_evidence


ROOT = Path(__file__).resolve().parents[2]
MEASUREMENTS = ROOT / "acceptance/measurements"
RECORD = MEASUREMENTS / "cuda-l40s-20261224.json"
CAMPAIGN = MEASUREMENTS / "cuda-l40s-20261224"
HEADING = "### CUDA campaign (December 24)\n"
L40S, V100 = "NVIDIA L40S", "Tesla V100-PCIE-16GB"
#: Name in the documentation's gate table, and the prefix of the steps behind it.
CHECKPOINTS = {
    "SmolLM-135M": "smollm-135m", "SmolLM3-3B": "smollm3-3b", "Qwen3-4B": "qwen3-4b", "Qwen2-7B": "qwen2-7b",
    "Llama-3.1-8B": "llama-3.1-8b", "gemma-3-4b-it": "gemma", "gemma-3-4b-it, 1,237 tokens": "gemma",
    "gpt-oss-20b, 1 layer": "gpt-oss-1layer", "gpt-oss-20b, 4 layers": "gpt-oss-4layer", "gpt-oss-20b": "gpt-oss",
}
#: Steps of a half-precision gate that run no model of this crate.
MODEL_FREE = {"calibrate", "leave-one-out", "uncalibrated"}


def recorder():
    """The module ``scripts/cuda/record.py``, which builds a record from a campaign folder."""
    spec = importlib.util.spec_from_file_location("cuda_record", ROOT / "scripts/cuda/record.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def difference(recorded, rebuilt, place=""):
    """The first place where ``rebuilt`` lacks or changes a recorded value, or ``None``; new fields are allowed."""
    if isinstance(recorded, dict) and isinstance(rebuilt, dict):
        for name, value in recorded.items():
            if name not in rebuilt:
                return f"{place}/{name} is missing"
            found = difference(value, rebuilt[name], f"{place}/{name}")
            if found:
                return found
        return None
    if isinstance(recorded, list) and isinstance(rebuilt, list) and len(recorded) == len(rebuilt):
        return next(filter(None, (difference(*pair, f"{place}/{index}")
                                  for index, pair in enumerate(zip(recorded, rebuilt)))), None)
    return None if recorded == rebuilt else f"{place}: {recorded!r} became {rebuilt!r}"


def rounds_to(value, text):
    """Whether ``value`` rounds to the decimal number ``text`` at that number's own precision."""
    digits = len(re.sub(r"e.*", "", text).replace(".", "").lstrip("0"))
    return float(f"{value:.{digits - 1}e}") == float(text)


def table(section, first, second):
    """The rows of the Markdown table whose header starts with these two cells, as lists of cells without marks."""
    rows = [[cell.strip().replace("`", "").replace(" †", "") for cell in line.strip("|").split("|")]
            for line in section.splitlines() if line.startswith("|")]
    start = next(index for index, row in enumerate(rows) if row[:2] == [first, second])
    end = next((index for index in range(start + 2, len(rows)) if set(rows[index][0]) == {"-"}), len(rows) + 1)
    return rows[start + 2:end - 1]


class CudaRecordTests(unittest.TestCase):
    """Tie the record to its logs, and the documentation to the record."""

    @classmethod
    def setUpClass(cls):
        """Read the published record and the campaign section."""
        cls.record = json.loads(RECORD.read_text(encoding="utf-8"))
        text = (ROOT / "RELEASE_GATES.md").read_text(encoding="utf-8")
        cls.section = text.split(HEADING, 1)[1].split("\n## ", 1)[0].split("\n### ", 1)[0]
        cls.words = " ".join(cls.section.replace("`", "").split())

    def steps(self, gpu, prefix):
        """The steps of one checkpoint and dtype on one GPU, by the name of their check."""
        return {step["step"].split("--")[1]: (f"{job['id']}/{step['step']}", step)
                for job in self.record["jobs"] if job["gpu"]["name"] == gpu
                for step in job["steps"] if step["step"].split("--")[0] == prefix}

    def measured(self, section, job, step):
        """What one step of one job measured."""
        found, = (entry for entry in self.record[section] if (entry["job"], entry["step"]) == (job, step))
        return found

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

    def test_the_comparison_notices_a_change(self):
        """The helper above reports missing, changed and shortened values, and accepts new fields."""
        recorded = {"a": [1, {"b": 2}]}
        self.assertIsNone(difference(recorded, {"a": [1, {"b": 2, "c": 3}], "d": 4}))
        for rebuilt in ({}, {"a": [1]}, {"a": [1, {}]}, {"a": [1, {"b": 3}]}):
            self.assertIsNotNone(difference(recorded, rebuilt))

    def test_failures_stay_failures(self):
        """The campaign did not pass, promotes nothing, and says of each finding what is known and what is open."""
        self.assertIs(self.record["passed"], False)
        self.assertIs(self.record["advertised_supported"], False)
        self.assertEqual(len(self.record["findings"]), 4)
        for finding in self.record["findings"]:
            self.assertTrue(finding["steps"] and finding["what"] and finding["cause"])
            self.assertTrue(finding["state"].startswith("Open"))
        self.assertTrue(self.record["not_run"])

    def test_every_f32_gate_passed_within_the_tolerance_of_its_command(self):
        """On the TF32 device each command names a tolerance; on the F32 device none does, and the gates' own apply.

        The greedy gate of gpt-oss compares tokens and prints no deviation.
        """
        logs = repository_evidence(CAMPAIGN / "narrative.json").parent / "logs"
        checked = {L40S: 0, V100: 0}
        for job in self.record["jobs"]:
            for step in job["steps"]:
                if not re.search(r"-f32--", step["step"]):
                    continue
                with self.subTest(job=job["id"], step=step["step"]):
                    log = (logs / f"{job['name']}.{job['id']}" / f"{step['step']}.log").read_text(encoding="utf-8")
                    named = dict(re.findall(r"^== env TRANSFORMERS_\w+?_((?:LONG_|MEAN_)?TOLERANCE)=(\S+)$", log, re.M))
                    self.assertEqual(bool(named), job["gpu"]["name"] == L40S)
                    tolerance = named.get("LONG_TOLERANCE" if "--long" in step["step"] else "TOLERANCE")
                    tolerance = float(tolerance or named.get("TOLERANCE") or 1e-3)
                    self.assertEqual(step["exit_code"], 0)
                    checked[job["gpu"]["name"]] += 1
                    if re.fullmatch(r"gpt-oss-\dlayer-f32--greedy", step["step"]):
                        self.assertNotIn("largest_deviation_from_reference", step)
                        self.assertRegex(log, r"\ngreedy: \d+ of 32 greedy tokens decisive and matching ")
                    else:
                        self.assertLessEqual(step["largest_deviation_from_reference"], tolerance)
        self.assertEqual(checked, {L40S: 28, V100: 10})

    def test_every_reference_bundle_was_recorded_before(self):
        """The gates compare with bundles whose digests earlier records of this repository hold."""
        logs = repository_evidence(CAMPAIGN / "narrative.json").parent / "logs"
        identities = dict(reversed(line.split(None, 1))
                          for line in (logs / "identities.sha256").read_text(encoding="utf-8").splitlines())
        manifests = {str(Path(path).parent): digest for path, digest in identities.items()
                     if path.startswith("references/") and path.endswith("reference.json")}
        used = {folder for log in logs.glob("*/*.log") for folder in
                re.findall(r"^== env \w+_(?:REFERENCE|TRUTH)_DIR=\S*?/(references/\S+)$", log.read_text(encoding="utf-8"), re.M)}
        self.assertEqual(len(used), 18)
        earlier = "".join(path.read_text(encoding="utf-8") for path in MEASUREMENTS.glob("*.json") if path != RECORD)
        for folder in sorted(used):
            with self.subTest(folder=folder):
                self.assertIn(manifests[folder], earlier)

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
        self.assertEqual(v100["exit_code"], 0)
        self.assertTrue(rounds_to(v100["largest_deviation_from_reference"], rows[-1][2]))
        self.assertEqual(rows[-1][1], "refuses TF32, as intended")

    def test_the_suites_and_their_figures_are_those_of_the_record(self):
        """All 27 tests passed on both GPUs, and the documented extremes are the largest of all models."""
        text = " ".join((ROOT / "RELEASE_GATES.md").read_text(encoding="utf-8").replace("`", "").split())
        for gpu, quotes in ((L40S, ("2.9e-3", "1.3e-2", "9.9e-3", "1.8e-3")), (V100, ("1.1e-6", "3.7e-6", "7.6e-6", "9.4e-7"))):
            suites = [step for job in self.record["jobs"] if job["gpu"]["name"] == gpu for step in job["steps"]
                      if step["step"].startswith(("backend_parity--", "tiny_goldens_"))]
            self.assertEqual((len(suites), sum(step["exit_code"] for step in suites)), (27, 0))
            key = next(key for key in self.record["tiny_goldens"] if key.startswith(gpu))
            goldens, parity = self.record["tiny_goldens"][key].values(), self.record["backend_parity"][key].values()
            measured = (max(case["logits"] for case in goldens), max(case["hidden_states"] for case in goldens),
                        max(max(case["stateless"], case["unpadded"], case["cached"]) for case in parity),
                        max(case["largest_relative"] for case in parity))
            for value, quote in zip(measured, quotes):
                with self.subTest(gpu=gpu, quote=quote):
                    self.assertTrue(rounds_to(value, quote), value)
                    self.assertIn(quote, text)

    def test_the_random_orders_are_quoted_as_recorded(self):
        """The shares behind the verdict on the first three findings."""
        reports = {name: self.measured("summation_order", 9409408, f"{name}--order")["statistics"]
                   for name in ("smollm-135m-f16", "qwen3-4b-bf16", "qwen2-7b-bf16")}
        smollm, qwen3, qwen2 = (statistics["half products"] for statistics in reports.values())
        beyond = [100 * statistic["share_beyond_bound"] for statistic in (
            smollm["prompt 0 max"], smollm["prompt 0 mean"], qwen3["decode rows max"], qwen3["decode rows mean"])]
        self.assertIn("{:.1f}% of the orders exceed the bound on the largest deviation and {:.1f}% the bound on the mean; "
                      "for Qwen3-4B, {:.0f}% and {:.0f}%.".format(*beyond), self.words)
        reached = [statistic["share_at_least_crate"] for statistic in (
            smollm["prompt 0 max"], smollm["prompt 0 mean"], qwen3["decode rows max"], qwen3["decode rows mean"])]
        self.assertEqual((min(reached), max(reached)), (0.01, 0.04))
        self.assertIn("Between 1% and 4% of the orders deviate at least as much as this crate does.", self.words)
        others = [reports[checkpoint][population][f"{sequence} {statistic}"]["share_at_least_crate"]
                  for checkpoint, sequence in (("smollm-135m-f16", "prompt 0"), ("qwen3-4b-bf16", "decode rows"))
                  for population in ("F32 products", "Burn's attention") for statistic in ("max", "mean")]
        self.assertEqual((len(others), min(others), max(others)), (8, 0, 0.035))
        self.assertIn("With F32 products or with Burn's attention 0% to 3.5% do", self.words)
        first = self.measured("summation_order", 9408677, "smollm-135m-f16--order")["statistics"]
        self.assertEqual([first[f"prompt 0 {statistic}"]["share_at_least_crate"] for statistic in ("max", "mean")], [0, 0])
        self.assertIn("in a first set of 200 orders with F32 products none reached SmolLM-135M's values", self.words)
        for statistic, quote in (("prompt 0 mean", "{:.0f}% of the orders exceed the bound on the mean of prompt 0"),
                                 ("decode rows max", "{:.0f}% the bound on the largest deviation of the cached decode")):
            with self.subTest(statistic=statistic):
                self.assertIn(quote.format(100 * qwen2[statistic]["share_beyond_bound"]), self.words)
                self.assertLess(qwen2[statistic]["crate"], qwen2[statistic]["bound"])
        pairs = self.measured("summation_order", 9409242, "gemma-bf16--order")["chunk_end"][
            "largest_difference_between_two_orders"]["half products"]
        self.assertIn(f"{100 * pairs['share_beyond_bound']:.1f}% of the pairs of 60 orders differ from each other by more than "
                      f"{pairs['bound']}", self.words)
        self.assertEqual(pairs["trials"], 60 * 59 / 2)

    def test_the_second_rounding_of_a_biased_projection_explains_qwen2_7b(self):
        """With it the orders behave like this crate on every sequence; without it they do not, whatever the softmax."""
        before = self.measured("summation_order", 9409408, "qwen2-7b-bf16--order")["statistics"]
        after = self.measured("summation_order", 9409480, "qwen2-7b-bf16--order")["statistics"]
        twice = after["Burn's attention and bias"]
        self.assertEqual({name: after[name] for name in before}, before)
        self.assertEqual(set(after) - set(before), {"Burn's attention and bias"})
        for name, statistics in before.items():
            with self.subTest(population=name):
                self.assertEqual(statistics["prompt 1 mean"]["share_at_least_crate"], 0)
                self.assertEqual(statistics["prompt 2 mean"]["share_at_least_crate"], 1)
        for sequence in ("prompt 0", "prompt 1", "prompt 2", "decode rows"):
            with self.subTest(sequence=sequence):
                self.assertTrue(0.4 < twice[f"{sequence} mean"]["share_at_least_crate"] < 0.95)
        prompt, once = twice["prompt 1 mean"], before["half products"]["prompt 1 mean"]
        self.assertEqual((prompt["share_beyond_bound"], prompt["trials"]), (1, 200))
        self.assertIn(f"exceeds the bound on prompt 1 in all of 200 orders, with a median of {prompt['quantiles']['0.5']:.3f} beside "
                      f"this crate's {prompt['crate']:.3f}. Without it {100 * once['share_beyond_bound']:.0f}% of the orders exceed "
                      f"the bound, and the largest reaches {once['quantiles']['1.0']:.3f}.", self.words)
        self.assertIn("On prompt 2 this crate is closer to the truth than every order without it, and over many positions it is no less "
                      "accurate than PyTorch's eager graph", self.words)
        later = self.measured("populations", 9409370, "qwen2-7b-bf16--population")["classes"]["later"]
        self.assertLess(later["burn-default"]["max"]["quantiles"]["0.5"], later["official-eager"]["max"]["quantiles"]["0.5"])
        for quantile, value in before["Burn's attention"]["prompt 1 mean"]["quantiles"].items():
            with self.subTest(quantile=quantile):
                self.assertAlmostEqual(value, once["quantiles"][quantile], delta=0.02)

    def check(self, script):
        """The figures of the later check that ``script`` made."""
        found, = (check["figures"] for check in self.record["later_checks"] if script in check["files"])
        return found

    def test_the_orders_on_a_cpu_are_quoted_as_recorded(self):
        """The check judges by the gate's own bounds, and the more accurate sums have the narrower spread."""
        orders = {entry["population"]: entry for entry in self.check("smollm_f16_orders.py")}
        gate = self.measured("summation_order", 9409408, "smollm-135m-f16--order")["statistics"]["half products"]

        def shares(population, field):
            """Percent of the orders, for the largest deviation and for the mean."""
            entry = orders[population]
            return [100 * entry[statistic][field] / entry["orders"] for statistic in ("max", "mean")]

        for entry in orders.values():
            for statistic in ("max", "mean"):
                for field in ("bound", "crate"):
                    self.assertAlmostEqual(entry[statistic][field], gate[f"prompt 0 {statistic}"][field], delta=1e-6)
        self.assertIn("{:.0f}% and {:.0f}% of {:,} orders exceed the two bounds of failure 1, and {:.0f}% and {:.0f}% deviate at "
                      "least as much as this crate does.".format(*shares("library", "orders_beyond_bound"), orders["library"]["orders"],
                                                                 *shares("library", "orders_at_least_crate")), self.words)
        self.assertIn("With sums three times as accurate, {:.0f}% and {:.0f}% exceed them.".format(
            *shares("sixteen-blocks", "orders_beyond_bound")), self.words)
        error = next(value for name, value in orders["library"].items() if name.startswith("mean_error_of_a_sum"))
        self.assertAlmostEqual(error["library"], error["chain"], delta=0.01)
        self.assertEqual(round(error["library"] / error["sixteen_blocks"]), 3)

    def test_the_single_blocks_are_quoted_as_recorded(self):
        """The blocks without a biased projection equal PyTorch's; those with one fit the orders that round it twice."""
        script = repository_evidence(CAMPAIGN / "checks/block_errors.py")
        printed = subprocess.run([sys.executable, "-I", str(script)], capture_output=True, text=True, check=True).stdout
        self.assertEqual(printed, script.with_suffix(".log").read_text(encoding="utf-8"))
        blocks = {(entry["checkpoint"], entry["sequence"]): entry for entry in self.check("block_errors.py")}

        def equal(checkpoint):
            """Blocks with exactly PyTorch's error on the prompts, and all of them."""
            prompts = [blocks[checkpoint, f"prompt {index}"] for index in range(3)]
            return [sum(entry[field] for entry in prompts) for field in ("blocks_equal_to_official_with_f32_softmax", "blocks")]

        self.assertIn("{} of the {} blocks of Qwen3-4B, which has no such bias, have exactly the error of PyTorch's.".format(
            *equal("qwen3-4b-bf16")), self.words)
        self.assertEqual(equal("qwen2-7b-bf16"), [0, 84])
        self.assertIn("None of the 84 blocks of Qwen2-7B has.", self.words)
        share = blocks["qwen2-7b-bf16", "prompt 1"]["first_block_share_of_squared_errors"]
        self.assertIn(f"Its first block makes {100 * share:.0f}% of the squared error of all blocks on prompt 1", self.words)
        for (checkpoint, sequence), entry in blocks.items():
            for ours, orders, inside in (("this crate", "official with Burn's softmax, 20 orders", False),
                                         ("this crate, F32 softmax", "official, 20 orders", False),
                                         ("this crate", "official with Burn's softmax and bias, 20 orders", True)):
                if checkpoint == "qwen2-7b-bf16":
                    with self.subTest(sequence=sequence, graph=ours, orders=orders):
                        low, high = entry["first_block"][orders]
                        self.assertEqual(low <= entry["first_block"][ours] <= high, inside)

    def test_a_biased_projection_was_seen_to_be_rounded_once(self):
        """PyTorch's output is the exact sum rounded once, but for a few sums that end near a tie."""
        for entry in self.check("bias_rounding.py"):
            with self.subTest(device=entry["device"], activations=entry["activations"]):
                self.assertLess(entry["differ_from_one_rounding"], 0.002 * entry["outputs"])
                self.assertGreater(entry["differ_from_two_roundings"], 0.25 * entry["outputs"])

    def test_single_operations_and_f16_models_are_quoted_as_recorded(self):
        """The last run of each suite on both GPUs passed, with the counts and deviations that the documentation names."""
        folder = repository_evidence(CAMPAIGN / "narrative.json").parent / "snapshots"
        v100, l40s, l40s_models = "tfm-cuda-full-f32.9409496", "tfm-cuda-lane1.9409242", "tfm-cuda-lane1.9409370"
        jobs = {f"{job['name']}.{job['id']}": job for job in self.record["snapshot_jobs"]}

        def logs(job, pattern):
            """The logs of the job's steps that match ``pattern``, all of which passed."""
            names = [step["step"] for step in jobs[job]["steps"] if re.match(pattern, step["step"])]
            self.assertTrue(names and all(step["exit_code"] == 0 for step in jobs[job]["steps"] if step["step"] in names))
            return "\n".join((folder / job / f"{name}.log").read_text(encoding="utf-8") for name in names)

        self.assertEqual([jobs[job]["gpu"]["name"] for job in (v100, l40s, l40s_models)], [V100, L40S, L40S])
        for job, count in ((v100, 252), (l40s, 378)):
            with self.subTest(job=job):
                text = logs(job, r"(cuda_operations|packed_cuda_kernels)--")
                self.assertEqual(text.count("test result: ok. 1 passed"), 9)
                for scheme in ("Q4S", "Q8S"):
                    self.assertIn(f"{scheme}: 0 of {count} raw products with several rows are wrong", text)
        self.assertIn("378 on the L40S and 252 (without BF16) on the V100", self.words)
        for job in (v100, l40s_models):
            with self.subTest(job=job, checkpoint="qwen3.5-0.8b"):
                text = logs(job, r"qwen3\.5-0\.8b--")
                self.assertEqual(text.count("test result: ok. 1 passed"), 3)
                cosines = [float(value) for value in re.findall(r"against Flex/F32 cached rows: lowest cosine (\S+) over", text)]
                self.assertEqual(len(cosines), 4)
                self.assertGreaterEqual(min(cosines), 0.999998)
        self.assertIn("(cosine at least 0.999998)", self.words)
        largest, mean = re.search(r"^(?:test .* )?prompt 0: 5 tokens, max \|Δ\| = (\S+) .*, mean \|Δ\| = (\S+)",
                                  logs(v100, r"smollm-135m-f16--prompt"), re.M).groups()
        self.assertIn("SmolLM-135M passes the same gate with 0.364 and 0.0370", self.words)
        self.assertTrue(rounds_to(float(largest), "0.364") and rounds_to(float(mean), "0.0370"), (largest, mean))

    def test_the_refused_packed_products_were_right(self):
        """A correct kernel repeats each printed error, and needs more than the first limits but not more than the derived ones."""
        first, *schemes = self.check("packed_limits.py")
        self.assertEqual(first["products"], first["repeated_by_a_correct_kernel"])
        self.assertEqual(first["rejected"], first["rejected_and_repeated_by_a_correct_kernel"])
        self.assertIn(f"The first version of that test refused {first['rejected']} right products", self.words)
        self.assertEqual(len(schemes), 6)
        for entry in schemes:
            with self.subTest(scheme=entry["scheme"], activations=entry["activations"]):
                self.assertEqual(entry["largest_relative_error"] > entry["first_limit"], entry["scheme"] == "Q8S")
                self.assertLess(entry["largest_share_of_a_derived_limit"], 1)

    def test_the_list_of_cluster_jobs_agrees_with_the_evidence(self):
        """A job has the commit, GPU, times and status of its logs and of the accounting, and no failed job lacks a reason."""
        listed = {entry["job"]: entry for entry in self.record["cluster_jobs"]}
        self.assertEqual(len(listed), len(self.record["cluster_jobs"]))
        for job in self.record["jobs"] + self.record["snapshot_jobs"]:
            with self.subTest(job=job["id"]):
                entry = listed[job["id"]]
                self.assertEqual([entry[name] for name in ("host", "gpu", "start", "end", "status", "source_commit")],
                                 [job["host"], job["gpu"]["name"], job["start"], job["end"], job["status"], job["source_commit"]])
        logs = repository_evidence(CAMPAIGN / "narrative.json").parent / "logs"
        usage = recorder().accounting((logs / "qacct.txt").read_text(encoding="utf-8"))
        printed = dict(re.findall(r"^(\d{7}) (failed .*)$", (logs / "qacct-printed.txt").read_text(encoding="utf-8"), re.M))
        self.assertEqual((len(usage), len(printed)), (12, 14))
        for job, found in usage.items():
            with self.subTest(job=job, source="qacct"):
                self.assertEqual(found["failed"], "0")
                self.assertEqual(listed[job]["accounting"], {name: found[name] for name in listed[job]["accounting"]})
        for job, line in printed.items():
            with self.subTest(job=job, source="printed qacct"):
                usage = listed[int(job)]["accounting"]
                self.assertRegex(line, rf"^failed +0 +exit_status +{usage['exit_status']} +ru_wallclock +{usage['ru_wallclock']}\b")
        for name, entry in self.record["diagnosis_jobs"].items():
            with self.subTest(job=name):
                job = listed[int(name)]
                self.assertEqual((job["source_commit"], job["gpu"]), (entry["source_commit"], entry["gpu"].split(",")[0]))
        for entry in listed.values():
            with self.subTest(job=entry["job"]):
                self.assertIn(entry["status"], (0, 30, None))
                if entry["status"] != 0:
                    self.assertTrue(entry.get("failed_steps") or entry.get("note"))
                if "accounting" in entry:
                    start, end = (datetime.fromisoformat(entry[name]) for name in ("start", "end"))
                    self.assertEqual(int(entry["accounting"]["exit_status"]), entry["status"])
                    self.assertAlmostEqual((end - start).total_seconds(), int(entry["accounting"]["ru_wallclock"]), delta=2)

    def test_the_control_with_unrounded_scores_is_quoted_as_recorded(self):
        """This crate on Flex, and PyTorch's SDPA graphs, on the prompt where the CUDA gate fails."""
        earlier = json.loads((MEASUREMENTS / "half-precision-envelope-20261018.json").read_text(encoding="utf-8"))
        run, = (run for run in earlier["runs"]
                if run["name"] == "Qwen2-7B-f64.bf16.flex.prompt_logits_match_the_reference")
        self.assertEqual(run["status"], "pass")
        mean, bound = map(float, re.search(r"^prompt 1: .* mean \|Δ\| = (\S+) \(bound (\S+)\)$",
                                           "\n".join(run["quotes"]), re.M).groups())
        self.assertLess(mean, bound)
        self.assertTrue(rounds_to(mean, "0.138"), mean)
        self.assertIn("this gate passes with a mean of 0.138 on prompt 1", self.words)
        log = repository_evidence(CAMPAIGN / "logs/tfm-cuda-lane1.9408610/qwen2-7b-bf16--calibrate.log")
        official = dict(re.findall(r"^prompt 1 \(13 tokens\): official (\S+) max .* mean \|Δ\| = (\S+)$",
                                   log.read_text(encoding="utf-8"), re.M))
        for graph, quote in (("cpu-sdpa", "0.155 on the CPU"), ("mps-sdpa", "0.146 on MPS")):
            with self.subTest(graph=graph):
                self.assertTrue(rounds_to(float(official[graph]), quote.split()[0]), official[graph])
                self.assertIn(quote, self.words)

    def test_the_two_other_flex_controls_are_quoted_as_recorded(self):
        """The decode of failure 2 and the cached chunk of failure 4, on Flex."""
        earlier = json.loads((MEASUREMENTS / "half-precision-envelope-20261018.json").read_text(encoding="utf-8"))
        for name, pattern, quote in (
            ("Qwen3-4B.bf16.flex.cached_greedy_matches_the_reference",
             r"^cached decode \(cached rows\): .* max \|Δ\| = (\S+) at step 23 \(bound", "0.699"),
            ("gemma.bf16.flex.long_context_cached_decode_wraps_the_rings",
             r"^cached chunk 0\.\.1000 at position 999: max \|Δ\| = (\S+) to the stateless pass", "0.031"),
        ):
            with self.subTest(name=name):
                run, = (run for run in earlier["runs"] if run["name"] == name)
                self.assertEqual(run["status"], "pass")
                value, = re.findall(pattern, "\n".join(run["quotes"]), re.M)
                self.assertTrue(rounds_to(float(value), quote), value)
        self.assertIn("pass on Flex too, with 0.699 and 0.031 instead of 1.199 and 0.531", self.words)

    def test_the_accuracy_table_repeats_the_record(self):
        """Medians over the positions after the first, and what the text says about the study."""
        jobs = {"SmolLM-135M, F16": 9408677, "SmolLM-135M, BF16": 9408677, "Qwen3-4B, BF16": 9408677,
                "Qwen2-7B, BF16": 9409370, "Qwen3.5-0.8B, F16": 9409370}
        rows = table(self.section, "Checkpoint", "PyTorch, eager")
        self.assertEqual([row[0] for row in rows], list(jobs))

        def study(name, job):
            """The median error of each graph, and the study's size and truth."""
            report = self.measured("populations", job, name.lower().replace(", ", "-") + "--population")
            medians = {graph: entry["max"]["quantiles"]["0.5"] for graph, entry in report["classes"]["later"].items()}
            return medians, (report["rows"], report["width"], report["truth"])

        for name, *cells in rows:
            medians, settings = study(name, jobs[name])
            self.assertEqual(settings, (256 if name.startswith("SmolLM") else 64, 32,
                                        "truth-f64" if name.startswith(("SmolLM", "Qwen3.5")) else "truth-f32"))
            for cell, graph in zip(cells, ("official-eager", "official-sdpa", "burn-default")):
                with self.subTest(checkpoint=name, cell=cell):
                    self.assertTrue(rounds_to(medians[graph], cell), medians[graph])
        self.assertIn("compares 64 rows of 32 tokens (256 for SmolLM-135M) with an F32 truth (F64 for SmolLM-135M and Qwen3.5-0.8B)",
                      self.words)
        scores = study("Qwen2-7B, BF16", 9409370)[0]["official-f32-scores"]
        self.assertIn(f"the eager graph reaches {scores:.3f} when only its scores stay in F32", self.words)
        f32 = study("Qwen3.5-0.8B, F32", 9409370)[0]
        self.assertIn(f"in F32, Qwen3.5-0.8B has a median error of {f32['burn-default']:.4f} here and of "
                      f"{f32['official-eager']:.1e}".replace("e-05", "e-5") + " in PyTorch", self.words)

    def test_the_speed_table_and_the_profile_repeat_the_record(self):
        """Tokens per second, memory, and the split of a decode step."""
        # llama.cpp's steps for these two failed in the speed job and were repeated in others.
        repeated = {"smollm-135m-f16": 9409242, "qwen3.5-0.8b-f16": 9409370}
        steps = {step["step"]: step for job in self.record["snapshot_jobs"] if job["id"] == 9408678 for step in job["steps"]}
        rows = table(self.section, "Checkpoint", "Prompt")
        self.assertEqual(len(rows), len(self.record["speed"]))
        seconds = {}
        for name, *cells in rows:
            model = name.lower().replace(", ", "-")
            report = self.measured("speed", 9408678, f"{model}--speed")
            self.assertEqual([report[field] for field in ("prompt_tokens", "decode_steps", "repetitions", "warmups")], [512, 128, 10, 3])
            seconds[model] = {phase: report["phases"][phase]["median_seconds"] for phase in ("prefill", "decode_sync")}
            theirs = [self.measured("llama_cpp", repeated.get(model, 9408678),
                                    re.sub(r"-(q\d)$", r"-\1_0", model) + f"--llama.cpp-{phase}")
                      for phase in ("prefill", "decode_sync")]
            self.assertEqual([(entry["n_prompt"], entry["n_gen"], len(entry["samples_ts"])) for entry in theirs],
                             [(512, 0, 10), (0, 128, 10)])
            values = (512 / seconds[model]["prefill"], theirs[0]["avg_ts"], 128 / seconds[model]["decode_sync"], theirs[1]["avg_ts"],
                      steps[f"{model}--speed"]["gpu_peak_mib"])
            for cell, value in zip(cells, values):
                with self.subTest(checkpoint=name, cell=cell):
                    self.assertTrue(rounds_to(value, cell.removesuffix(" MiB").replace(",", "")), value)
        slow = sorted(self.measured("llama_cpp", 9409242, "smollm-135m-f16--llama.cpp-prefill")["samples_ts"])
        self.assertIn(f"whose median is {(slow[4] + slow[5]) / 2:,.0f}", self.words)
        self.assertLess(slow[0], 0.6 * slow[1])
        smollm, qwen, llama = (self.measured("decode_profiles", 9408678, f"{model}--profile-summary")
                               for model in ("smollm-135m-f16", "qwen3.5-0.8b-f16", "llama-3.1-8b-bf16"))
        busy, step = ({model: 1e-3 * profile["device_busy_microseconds"] for model, profile in
                       (("smollm-135m-f16", smollm), ("llama-3.1-8b-bf16", llama))},
                      {model: 1e3 * phases["decode_sync"] / 128 for model, phases in seconds.items()})
        largest, = (kernel for kernel in qwen["kernels"] if "_out_i32_" in kernel["name"])
        for quote in (f"launches {smollm['kernel_launches']:,.0f} kernels per token",
                      *(f"works for {busy[model]:.1f} ms of a step of {step[model]:.1f} ms" for model in busy),
                      f"{1e-3 * llama['matrix_product_microseconds']:.1f} ms of it on matrix products",
                      f"whole step takes {1e3 / theirs[1]['avg_ts']:.1f} ms",
                      f"logits takes {1e-3 * largest['microseconds']:.1f} ms"):
            with self.subTest(quote=quote):
                self.assertIn(quote, self.words)
        self.assertEqual(round(qwen["device_busy_microseconds"] / largest["microseconds"]), 5)
        for profile in (smollm, llama):  # Qwen3.5 keeps its recurrent state in F32.
            products = [kernel["name"] for kernel in profile["kernels"] if kernel["name"].startswith("matmul_entry")]
            self.assertTrue(products and all(f"_lhs_{profile['dtype']}_" in name for name in products))


if __name__ == "__main__":
    unittest.main()
