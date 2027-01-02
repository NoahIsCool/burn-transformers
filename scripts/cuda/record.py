#!/usr/bin/env python3
"""Build the JSON record of one CUDA validation campaign from its own logs.

Usage::

    record.py --draft CAMPAIGN_FOLDER         # starts narrative.json
    record.py CAMPAIGN_FOLDER > RECORD.json

``CAMPAIGN_FOLDER`` is what ``rerun.sh collect`` wrote, and is kept beside the
record in ``acceptance/measurements``:

* ``jobs/``: the commit, the submitted jobs, the binaries' SHA-256;
* ``logs/``: one folder per GPU job with ``summary.txt``, ``steps.tsv`` and one
  log per step, the CPU jobs' logs, ``identities.sha256`` and ``qacct.txt``;
* ``narrative.json``: the only hand-written part. It names the campaign
  (``scope``, ``date_utc``, ``command``), explains every failed step, and lists
  what was not run (``not_run``) and further remarks (``notes``). A failed step
  belongs either to ``documented_outcomes`` (a gate that must refuse this
  device or checkpoint) or to ``findings``; each entry lists its ``steps`` as
  ``<job id>/<step>``. The campaign passes only without findings.

Every figure in the record is read from a log, so running the script again on
the same folder gives the same bytes; the record's test does that. The script
refuses a failed step that no entry covers and an entry that names a step that
did not fail, so a failure cannot be left out or invented.

``--draft`` writes a first ``narrative.json``. A failed step that ``gpu.sh``
announced as documented (a ``NOTE`` line of the job's summary) becomes a
documented outcome; every other one becomes a finding with its failure message.
The cause and state of a finding, the scope, and whatever else a person must
write stay empty, and no record is built while any of them is.

Four optional parts hold what the jobs of the campaign's commit cannot show:

* ``snapshots/`` holds the folders of jobs that ran another commit, for example
  one with more tests. They are read like the campaign's own, listed under
  ``snapshot_jobs``, and their measurements join the record's sections.
* ``diagnosis/<job id>/<step>.log`` holds single logs of a job whose folder was
  not copied. Only their measurements are read, and ``diagnosis_jobs`` in the
  narrative says which commit and GPU the job used.
* ``cluster_jobs`` in the narrative lists every job, with or without logs here:
  what it ran and its status, and in ``failed_steps`` why each failed step of a
  snapshot job failed. It is copied as it is.
* ``checks/`` holds what was computed after the campaign from its logs or on
  another machine: the scripts and their output. ``later_checks`` in the
  narrative describes each check and names its ``files``; the lines
  ``NAME {json}`` of its logs become the check's ``figures``.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from functools import reduce
from operator import add
from pathlib import Path

NUMBER = r"[0-9.]+(?:e[+-]?[0-9]+)?"
#: ``max |Δ| = X`` with the text before it, as every real-checkpoint gate prints it.
DEVIATION = re.compile(rf"^(?:test \S+ \.\.\. )?(.*?)max \|Δ\| = ({NUMBER})(.*)$", re.M)
#: One output of the FLAN-T5-small release gate.
FLAN = re.compile(rf"^(?:test \S+ \.\.\. )?FLAN-T5-small CUDA/F32 \w+: .* max_abs=({NUMBER}) ", re.M)
#: One model of ``tests/backend_parity.rs``.
PARITY = re.compile(
    rf"^(?:test \S+ \.\.\. )?(.+?): stateless ({NUMBER}), unpadded ({NUMBER}), cached ({NUMBER}), "
    rf"cached vs stateless ({NUMBER}) \(largest relative ({NUMBER}), logit scale ({NUMBER})\)$",
    re.M,
)
#: One case of the tiny goldens' stateless comparison.
GOLDEN = re.compile(
    rf"^(\S+): largest stateless logit gap ({NUMBER}), hidden-state gap ({NUMBER}) \(scale ({NUMBER})\)$", re.M
)
#: Fields of ``qacct -j`` that the record keeps.
ACCOUNTING = ("qname", "hostname", "failed", "exit_status", "ru_wallclock", "maxvmem")
#: Entries that the record keeps of each list in a decode profile.
LISTED = 15
#: Characters that the record keeps of a failure message; an error value printed by a test can be far longer.
MESSAGE = 300
#: Tables of ``summation_order.py`` with one row per decoder block; its first version printed the last one.
BLOCK_TABLES = ("residual_error", "local_error", "relative_residual_error_after_block")
#: Result lines that the tools print as ``PREFIX {json}``, and the record's section for each.
REPORTS = {
    "BENCH": "speed",
    "DECODE_PROFILE": "decode_profiles",
    "SUMMATION_ORDER": "summation_order",
    "POPULATION": "populations",
}


def step_rows(text: str) -> list[dict[str, object]]:
    """The rows of ``steps.tsv``."""
    rows = []
    for line in text.splitlines()[1:]:
        label, code, seconds, peak, result = (line.split("\t") + [""] * 5)[:5]
        rows.append(
            {
                "step": label,
                "exit_code": int(code),
                "seconds": int(seconds),
                "gpu_peak_mib": int(peak),
                "result": result.removeprefix("test result: "),
            }
        )
    return rows


def largest_deviation(text: str) -> float | None:
    """Largest ``max |Δ|`` to the reference that a gate's log prints, or ``None`` when it prints none.

    Comparisons with the run's own stateless pass are self-consistency, also in
    the line on the gap between cached and stateless rows, and the
    ``unwindowed`` lines of the long Gemma gate are its negative control (the
    wrong graph, which must deviate); neither is a deviation from the reference.
    """
    values = [
        float(value)
        for before, value, after in DEVIATION.findall(text)
        if not before.startswith("unwindowed")
        and not before.endswith("cached-versus-stateless gap ")
        and not after.startswith(" to the stateless pass")
    ]
    return max(values + [float(value) for value in FLAN.findall(text)], default=None)


def failure_message(text: str) -> str | None:
    """The first line of a panic message, cut after :data:`MESSAGE` characters, or ``None``."""
    found = re.search(r"^thread '[^']*' (?:\(\d+\) )?panicked at (\S+):\n(.*)$", text, re.M)
    if not found:
        return None
    message = f"{found.group(1)}: {found.group(2)}"
    return message if len(message) <= MESSAGE else message[:MESSAGE] + "..."


def parity(text: str) -> dict[str, dict[str, float]]:
    """Deviation from Flex per model of the accelerator parity suite."""
    names = ("stateless", "unpadded", "cached", "cached_versus_stateless", "largest_relative", "logit_scale")
    return {found[0]: dict(zip(names, map(float, found[1:]))) for found in PARITY.findall(text)}


def goldens(text: str) -> dict[str, dict[str, float]]:
    """Deviation from Transformers per case of the tiny goldens."""
    names = ("logits", "hidden_states", "hidden_state_scale")
    return {found[0]: dict(zip(names, map(float, found[1:]))) for found in GOLDEN.findall(text)}


def condensed(report: dict[str, object]) -> dict[str, object]:
    """A report without its long tables, which stay in the step's log.

    ``summation_order.py`` prints one row per block and quantile; the record
    keeps the ratios computed from them. ``decode_profile.py`` lists every
    kernel; the record keeps the first :data:`LISTED` of each list, which are
    the longest, and the time of all matrix products.
    """
    kept = dict(report)
    if "kernels" in kept:
        # From Python 3.12 on, `sum` compensates rounding errors, which changes the last digit.
        kept["matrix_product_microseconds"] = reduce(add, (
            kernel["microseconds"] for kernel in kept["kernels"] if kernel["name"].startswith("matmul_entry")), 0)
    if "blocks" in kept:
        kept["blocks"] = [
            {name: value for name, value in block.items() if name not in BLOCK_TABLES}
            for block in kept["blocks"]
        ]
    for name in ("kernels", "kernels_by_size", "host_api_calls"):
        if name in kept:
            kept[name] = kept[name][:LISTED]
    return kept


def reports(text: str) -> dict[str, list[object]]:
    """The JSON lines that measuring steps print, by the record's section."""
    found: dict[str, list[object]] = {}
    for line in text.splitlines():
        prefix, _, rest = line.removeprefix("test ").partition(" {")
        name = prefix.split(" ")[-1]
        if rest and name in REPORTS:
            found.setdefault(REPORTS[name], []).append(json.loads("{" + rest))
    return found


def llama_bench(text: str) -> list[dict[str, object]]:
    """The measurements in a ``llama-bench -o jsonl`` log."""
    found = []
    for line in text.splitlines():
        if line.startswith('{"build_commit"'):
            entry = json.loads(line)
            names = ("build_commit", "model_type", "model_size", "n_prompt", "n_gen", "n_depth", "avg_ts", "stddev_ts",
                     "samples_ts", "flash_attn", "n_gpu_layers", "n_batch", "n_ubatch", "type_k", "type_v")
            found.append({name: entry[name] for name in names if name in entry})
    return found


def job_header(summary: str) -> dict[str, object]:
    """Host, device and source lines at the top of a GPU job's summary, and the status in its last line."""
    first = re.search(r"^host=(\S+) job=(\d+) name=(\S+) args=(.*) start=(\S+)$", summary, re.M)
    source = re.search(r"^campaign=\S+ commit=([0-9a-f]{40}) dirty_entries=(\d+)$", summary, re.M)
    device = re.search(r"^GPU (\d+), ([^,]+), ([0-9.]+), ([0-9.]+), (\d+), ([0-9.]+)$", summary, re.M)
    driver = re.search(r"CUDA (?:UMD )?Version: ([0-9.]+)", summary)
    end = re.search(r"^EXIT status=(\d+) end=(\S+)$", summary, re.M)
    if not (first and source and device):
        raise ValueError("a GPU job's summary lacks its header")
    if not end:
        raise ValueError(f"the logs of job {first.group(2)} were copied before it ended: its summary has no EXIT line")
    return {
        "id": int(first.group(2)),
        "name": first.group(3),
        "host": first.group(1),
        "groups": first.group(4).split(),
        "start": first.group(5),
        "end": end.group(2),
        "status": int(end.group(1)),
        "source_commit": source.group(1),
        "dirty_entries": int(source.group(2)),
        "gpu": {
            "name": device.group(2),
            "compute_capability": float(device.group(3)),
            "driver": device.group(4),
            "driver_cuda_version": driver.group(1) if driver else None,
            "memory_mib": int(device.group(5)),
            "power_limit_watts": float(device.group(6)),
        },
    }


def accounting(text: str) -> dict[int, dict[str, str]]:
    """The kept fields of each job in concatenated ``qacct -j`` output."""
    jobs: dict[int, dict[str, str]] = {}
    current: dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("===="):
            current = {}
            continue
        name, _, value = line.partition(" ")
        if name == "jobnumber":
            jobs[int(value)] = current
        elif name in ACCOUNTING:
            current[name] = value.strip()
    return jobs


def check_explanations(narrative: dict[str, list], failed: set[str]) -> None:
    """Requires each failed step in exactly one documented outcome or finding, and nothing else there."""
    named = [step for kind in ("documented_outcomes", "findings") for entry in narrative[kind] for step in entry["steps"]]
    if len(named) != len(set(named)):
        raise ValueError(f"steps explained twice: {sorted({step for step in named if named.count(step) > 1})}")
    if set(named) != failed:
        raise ValueError(
            f"failed steps without an explanation: {sorted(failed - set(named))}; "
            f"explained steps that did not fail: {sorted(set(named) - failed)}"
        )


def empty_texts(value: object, place: str = "") -> list[str]:
    """Where a narrative still holds an empty text, as ``/findings/0/cause``."""
    if isinstance(value, str):
        return [] if value.strip() else [place]
    if isinstance(value, dict):
        return [found for name, entry in value.items() for found in empty_texts(entry, f"{place}/{name}")]
    if isinstance(value, list):
        return [found for index, entry in enumerate(value) for found in empty_texts(entry, f"{place}/{index}")]
    return []


def snapshots(folder: Path, narrative: dict[str, object], sections: dict[str, list[object]]) -> list[dict[str, object]]:
    """The jobs of ``snapshots/``; ``cluster_jobs`` has to give a reason for each of their failed steps, and no other."""
    reasons = {job["job"]: set(job.get("failed_steps", {})) for job in narrative.get("cluster_jobs", [])}
    usage = accounting((folder / "logs/qacct.txt").read_text(encoding="utf-8"))
    jobs = []
    for summary in sorted((folder / "snapshots").glob("*/summary.txt")):
        job = read_job(summary.parent, usage, {"backend_parity": {}, "tiny_goldens": {}}, sections)
        failed = {step["step"] for _, step in failures([job])}
        if reasons.get(job["id"]) != failed:
            raise ValueError(f"cluster_jobs must list job {job['id']} with a reason for exactly these failed steps: "
                             f"{sorted(failed)}")
        jobs.append(job)
    return jobs


def diagnosis(folder: Path, narrative: dict[str, object], sections: dict[str, list[object]]) -> None:
    """Adds the measurements of ``diagnosis/<job id>/<step>.log`` to the record's sections."""
    logs = sorted((folder / "diagnosis").glob("*/*.log"))
    jobs, named = {log.parent.name for log in logs}, set(narrative.get("diagnosis_jobs", {}))
    if jobs != named:
        raise ValueError(f"diagnosis logs of jobs {sorted(jobs)}, but the narrative describes {sorted(named)}")
    for log in logs:
        found = reports(log.read_text(encoding="utf-8"))
        if not found:
            raise ValueError(f"{log.name} of job {log.parent.name} holds no measurement")
        for name, entries in found.items():
            sections[name] += [{"job": int(log.parent.name), "step": log.stem, **condensed(entry)} for entry in entries]


def later_checks(folder: Path, narrative: dict[str, object]) -> list[dict[str, object]]:
    """The checks that the narrative describes, each with the figures that its logs print."""
    described = narrative.get("later_checks", [])
    named = sorted(name for check in described for name in check["files"])
    present = sorted(path.name for path in (folder / "checks").glob("*"))
    if named != present:
        raise ValueError(f"files in checks/: {present}, but the narrative describes {named}")
    checks = []
    for check in described:
        logs = [folder / "checks" / name for name in check["files"] if name.endswith(".log")]
        text = "\n".join(log.read_text(encoding="utf-8") for log in logs)
        figures = [json.loads(found) for found in re.findall(r"^[A-Z_]+ (\{.*\})$", text, re.M)]
        if not figures:
            raise ValueError(f"the logs among {check['files']} hold no figures")
        checks.append({**check, "figures": figures})
    return checks


def failures(entries: list[dict[str, object]]) -> list[tuple[dict[str, object], dict[str, object]]]:
    """Every failed step with its job, in the order of the logs."""
    return [(entry, step) for entry in entries for step in entry["steps"] if step["exit_code"] != 0]


def read_job(folder: Path, usage: dict[int, dict[str, str]], suites: dict[str, dict[str, object]],
             sections: dict[str, list[object]]) -> dict[str, object]:
    """Reads the folder of one GPU job: its header, and each step with the deviation or failure that its log shows.

    The suites' figures are added to ``suites`` by device, and the measurements to ``sections``.
    """
    entry = job_header((folder / "summary.txt").read_text(encoding="utf-8"))
    entry["accounting"] = usage.get(entry["id"], {})
    entry["steps"] = step_rows((folder / "steps.tsv").read_text(encoding="utf-8"))
    device = f"{entry['gpu']['name']}, compute capability {entry['gpu']['compute_capability']}"
    for step in entry["steps"]:
        text = (folder / f"{step['step']}.log").read_text(encoding="utf-8")
        gap = largest_deviation(text)
        # The calibration step prints the official graphs' deviations; no Burn model ran in it.
        if gap is not None and not step["step"].endswith("--calibrate"):
            step["largest_deviation_from_reference"] = gap
        if step["exit_code"] != 0:
            step["failure"] = failure_message(text)
        for name, found in (("backend_parity", parity(text)), ("tiny_goldens", goldens(text))):
            if found:
                suites[name].setdefault(device, {}).update(found)
        place = {"job": entry["id"], "step": step["step"]}
        for name, found in reports(text).items():
            sections[name] += [{**place, **condensed(report)} for report in found]
        sections["llama_cpp"] += [{**place, **report} for report in llama_bench(text)]
    return entry


def measure(folder: Path) -> tuple[list[dict[str, object]], dict[str, dict[str, object]], dict[str, list[object]]]:
    """Reads the logs of a campaign: its GPU jobs, the suites' figures, and the measurements of single steps."""
    logs, jobs = folder / "logs", folder / "jobs"
    commit = (jobs / "commit").read_text(encoding="utf-8").strip()
    usage = accounting((logs / "qacct.txt").read_text(encoding="utf-8"))
    sections: dict[str, list[object]] = {name: [] for name in REPORTS.values()}
    sections["llama_cpp"] = []
    suites: dict[str, dict[str, object]] = {"backend_parity": {}, "tiny_goldens": {}}
    entries = []
    for summary in sorted(logs.glob("*/summary.txt")):
        entry = read_job(summary.parent, usage, suites, sections)
        if entry["source_commit"] != commit or entry["dirty_entries"]:
            raise ValueError(f"job {entry['id']} did not run the clean campaign commit")
        entries.append(entry)
    return entries, suites, sections


def draft(folder: Path) -> dict[str, object]:
    """The start of a campaign's narrative; see the module's description for what it leaves empty."""
    entries, _, _ = measure(folder)
    documented, findings = [], []
    for entry, step in failures(entries):
        name = f"{entry['id']}/{step['step']}"
        summary = (folder / "logs" / f"{entry['name']}.{entry['id']}" / "summary.txt").read_text(encoding="utf-8")
        notes = [
            f"{label} {text}"
            for label, text in re.findall(r"^NOTE (\S+) (.*)$", summary, re.M)
            if step["step"] == label or step["step"].startswith(f"{label}--")
        ]
        if notes:
            documented.append({"steps": [name], "outcome": "; ".join(notes)})
        else:
            findings.append({"id": step["step"], "steps": [name], "what": step["failure"] or "", "cause": "", "state": ""})
    starts = [datetime.fromisoformat(entry["start"]).astimezone(timezone.utc) for entry in entries]
    return {
        "scope": "",
        "date_utc": min(starts).date().isoformat() if starts else "",
        "command": f"scripts/cuda/rerun.sh submit {(folder / 'jobs/commit').read_text(encoding='utf-8').strip()}",
        "documented_outcomes": documented,
        "findings": findings,
        "not_run": [],
        "notes": [],
    }


def build(folder: Path) -> dict[str, object]:
    """Assembles the record of a campaign folder."""
    logs, jobs = folder / "logs", folder / "jobs"
    narrative = json.loads((folder / "narrative.json").read_text(encoding="utf-8"))
    if empty_texts(narrative):
        raise ValueError(f"the narrative still lacks: {', '.join(empty_texts(narrative))}")
    commit = (jobs / "commit").read_text(encoding="utf-8").strip()
    manifest = (jobs / "binaries.sha256").read_text(encoding="utf-8")
    entries, suites, sections = measure(folder)
    check_explanations(narrative, {f"{entry['id']}/{step['step']}" for entry, step in failures(entries)})
    others = snapshots(folder, narrative, sections)
    diagnosis(folder, narrative, sections)
    checks = later_checks(folder, narrative)
    head = dict(re.findall(r"(\w+)=(\S+)", manifest))
    cpu = {}
    for log in sorted(logs.glob("cpu-*.log")):
        results = re.findall(r"^test result: (.*)$", log.read_text(encoding="utf-8"), re.M)
        cpu[log.stem.removeprefix("cpu-")] = results[-1] if results else None
    return {
        "schema_version": 1,
        "scope": narrative["scope"],
        "date_utc": narrative["date_utc"],
        "advertised_supported": False,
        "passed": not any(finding["steps"] for finding in narrative["findings"]),
        "source_commit": commit,
        "cargo_lock_sha256": head["cargo_lock_sha256"],
        "command": narrative["command"],
        "toolchain": re.search(r"^# toolchain=(.*)$", manifest, re.M).group(1),
        "cuda_toolkit": re.search(r"; (cuda/\S+, nvcc \S+)$", manifest, re.M).group(1),
        "binaries_sha256": {name: digest for digest, name in re.findall(r"^([0-9a-f]{64})  (\S+)$", manifest, re.M)},
        "cpu_tests_of_the_same_binaries": cpu,
        "jobs": entries,
        **suites,
        **sections,
        "documented_outcomes": narrative["documented_outcomes"],
        "findings": narrative["findings"],
        **({"snapshot_jobs": others} if others else {}),
        **{name: narrative[name] for name in ("diagnosis_jobs", "cluster_jobs") if name in narrative},
        **({"later_checks": checks} if checks else {}),
        "not_run": narrative["not_run"],
        "notes": narrative["notes"],
        "campaign_files_sha256": {
            path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*"))
            if path.is_file()
        },
    }


def main(arguments: list[str]) -> int:
    """Prints the record of a campaign folder, or starts its narrative; never replaces one that exists."""
    starts_narrative = arguments[:1] == ["--draft"]
    folders = arguments[starts_narrative:]
    if len(folders) != 1:
        print("usage: record.py [--draft] CAMPAIGN_FOLDER", file=sys.stderr)
        return 2
    if starts_narrative:
        target = Path(folders[0]) / "narrative.json"
        text = json.dumps(draft(target.parent), indent=1, ensure_ascii=False)
        with target.open("x", encoding="utf-8") as file:
            file.write(text + "\n")
        print(f"{target}: write the texts at {', '.join(empty_texts(json.loads(text)))}", file=sys.stderr)
        return 0
    json.dump(build(Path(folders[0])), sys.stdout, indent=1, ensure_ascii=False)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
