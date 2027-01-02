"""Run ``scripts/cuda/rerun.sh`` against a stand-in cluster: a folder, and stubs for ssh, scp, and the scheduler.

The stub ``ssh`` runs each remote command in a local shell, so shipping a
commit, writing the job folder, collecting logs and cleaning up are the real
operations of the script. ``qsub`` only records its arguments and returns the
next job id; what the jobs do is not tested here. The published crate leaves
the shell scripts out, so these tests skip there.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


SCRIPTS = Path(__file__).resolve().parents[1] / "cuda"
STUBS = {
    # Options, then the host, then the command, which the login node's shell would run.
    "ssh": 'while [[ $1 == -* ]]; do [[ $1 == -o ]] && shift; shift; done; shift; exec bash -c "$*"',
    "scp": 'cp "$2" "${3#*:}"; cp "$2" "$CLUSTER/last.bundle"',
    "qsub": 'id=$(($(cat "$CLUSTER/next" 2>/dev/null || echo 100) + 1)); echo $id > "$CLUSTER/next"; '
            'printf "%s" "$id" >> "$CLUSTER/qsub"; printf "\\t%s" "$@" >> "$CLUSTER/qsub"; echo >> "$CLUSTER/qsub"; echo $id',
    "qstat": 'cat "$CLUSTER/queue" 2>/dev/null || true',
    "qacct": 'printf "jobnumber    %s\\nexit_status  0\\n" "$2"',
    # What the job scripts call. A build reports one program, or fails with BUILD_STATUS.
    "cargo": 'echo "$*" >> "$CLUSTER/cargo-calls"; case "$*" in *" pkgid "*) echo own@0.1.0;; '
             '*" test "*) cat "$CLUSTER/artifact.json"; exit "${BUILD_STATUS:-0}";; esac',
    "program": "true",
    **dict.fromkeys(("rustc", "nvcc", "nvidia-smi", "module", "free", "nproc"), "echo 8.0"),
}


@unittest.skipUnless((SCRIPTS / "rerun.sh").is_file(), "the published crate omits the shell scripts")
class ClusterTests(unittest.TestCase):
    """The stand-in cluster that the tests below share."""

    def setUp(self):
        """Creates a one-commit clone that holds the scripts, an empty cluster folder, and the stubs."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.cluster, self.clone, stubs = (self.root / name for name in ("cluster", "clone", "stubs"))
        self.cluster.mkdir()
        stubs.mkdir()
        for name, body in STUBS.items():
            (stubs / name).write_text(f"#!/bin/bash\n{body}\n", encoding="utf-8")
            (stubs / name).chmod(0o755)
        shutil.copytree(SCRIPTS, self.clone / "scripts/cuda", ignore=shutil.ignore_patterns("__pycache__"))
        (self.clone / "Cargo.lock").write_text(
            '[[package]]\nname = "own"\nversion = "0.1.0"\n\n[[package]]\nname = "serde"\nversion = "1.0.0"\n'
            'source = "registry+https://github.com/rust-lang/crates.io-index"\n', encoding="utf-8")
        for file in ("cache/index.crates.io-1949cf8c6b5b557f/serde-1.0.0.crate",
                     "index/index.crates.io-1949cf8c6b5b557f/.cache/se/rd/serde"):
            path = self.root / "cargo/registry" / file
            path.parent.mkdir(parents=True)
            path.write_text(file, encoding="utf-8")
        self.environment = {
            "PATH": f"{stubs}:{os.environ['PATH']}", "HOME": str(self.root), "USER": "tester",
            "CLUSTER": str(self.cluster), "CARGO_HOME": str(self.root / "cargo"),
            "VALIDATION_HOST": "login", "VALIDATION_ROOT": str(self.cluster), "VALIDATION_PROJECT": "project",
            **{f"GIT_{role}_{field}": value for role in ("AUTHOR", "COMMITTER")
               for field, value in (("NAME", "Test"), ("EMAIL", "test@localhost"))},
        }
        self.git("init", "--quiet")
        self.commit = self.save("first")

    def git(self, *arguments):
        """Runs Git in the clone and returns its output."""
        return subprocess.run(["git", "-C", self.clone, *arguments], env=self.environment, capture_output=True, text=True,
                              check=True).stdout.strip()

    def save(self, message):
        """Commits everything in the clone and returns the commit's id."""
        self.git("add", ".")
        self.git("commit", "--quiet", "--message", message)
        return self.git("rev-parse", "HEAD")

    def rerun(self, *arguments, status=0, **settings):
        """Runs the script with extra settings and returns its output."""
        result = subprocess.run(["bash", self.clone / "scripts/cuda/rerun.sh", *arguments], capture_output=True, text=True,
                                env={**self.environment, **settings}, check=False)
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout + result.stderr


class RerunTests(ClusterTests):
    """Follow one campaign from its submission to the removal of its build."""

    def jobs(self):
        """Each submission as ``{name: (id, ids it waits for, GPU type or None, script, groups)}``."""
        found = {}
        for line in (self.cluster / "qsub").read_text(encoding="utf-8").splitlines():
            number, *words = line.split("\t")
            options = {words[index]: words[index + 1] for index in range(len(words) - 1) if words[index].startswith("-")}
            gpu = next((word.removeprefix("gpu_type=") for word in words if word.startswith("gpu_type=")), None)
            script = next(index for index, word in enumerate(words) if word.endswith(".sh"))
            holds = [int(hold) for hold in options.get("-hold_jid", "").split(",") if hold]
            found[options["-N"].removeprefix("tfm-cuda-")] = (int(number), holds, gpu, words[script], words[script + 1:])
        return found

    def test_a_campaign_is_shipped_and_queued_on_two_gpus(self):
        """The commit is checked out, the scripts lie beside it, and the holds never allow three GPU jobs at once."""
        output = self.rerun("submit", VALIDATION_EXTRA="population:smollm-135m:f16")
        campaign = f"shortfalls-{self.commit[:8]}"
        self.assertEqual((self.cluster / "jobs" / campaign / "commit").read_text().strip(), self.commit)
        for script in SCRIPTS.glob("*.*"):
            self.assertEqual((self.cluster / "jobs" / campaign / script.name).read_bytes(), script.read_bytes())
        self.assertTrue((self.cluster / "src" / campaign / "Cargo.lock").is_file())
        self.assertEqual(len(list((self.cluster / "cargo/registry").rglob("*serde*"))), 2)
        self.assertIn("crate cache: 1 archives to copy", output)
        jobs = self.jobs()
        build, lane1, lane2, full, extra, speed = (jobs[name][0] for name in (
            "build", "lane1", "lane2", "full-f32", "extra", "speed"))
        self.assertEqual({name: sorted(job[1]) for name, job in jobs.items()}, {
            "build": [], "lane1": [build], "lane2": [build], "full-f32": [build, lane1],
            "extra": [build, lane1, full], "speed": [build, lane2]})
        self.assertEqual({name: job[2] for name, job in jobs.items()}, {
            "build": None, "lane1": "L40S", "lane2": "L40S", "full-f32": "V100", "extra": "L40S", "speed": "L40S"})
        self.assertEqual(jobs["extra"][3:], ("gpu.sh", ["population:smollm-135m:f16"]))
        self.assertIn("suites", jobs["lane1"][4])
        submitted = (self.cluster / "jobs" / campaign / "submitted.tsv").read_text().splitlines()
        self.assertEqual([line.split("\t")[:2] for line in submitted],
                         [[str(job[0]), name] for name, job in jobs.items()])

    def test_a_later_commit_and_settings(self):
        """Only new objects travel, lanes can be left out, and a hold comes before every GPU job."""
        self.rerun("submit", self.commit)
        (self.cluster / "qsub").unlink()
        later = self.save_change()
        output = self.rerun("submit", VALIDATION_LANE2="", VALIDATION_FULL_F32="", VALIDATION_SPEED="speed:smollm-135m:f16",
                            VALIDATION_GPU="A40", VALIDATION_HOLD="7", VALIDATION_LANE1="flan")
        self.assertIn("crate cache: 0 archives to copy", output)
        bundle = self.git("bundle", "verify", str(self.cluster / "last.bundle"))
        self.assertIn(later, bundle)
        self.assertRegex(bundle, rf"requires this ref:\s+{self.commit}")
        jobs = self.jobs()
        build = jobs["build"][0]
        self.assertEqual({name: job[1:] for name, job in jobs.items()}, {
            "build": ([], None, "build.sh", []), "lane1": ([build, 7], "A40", "gpu.sh", ["flan"]),
            "speed": ([build, 7], "A40", "gpu.sh", ["speed:smollm-135m:f16"])})
        self.assertEqual((self.cluster / "src" / f"shortfalls-{later[:8]}" / "new").read_text(), "new\n")
        self.assertFalse((self.cluster / "src" / f"shortfalls-{self.commit[:8]}" / "new").exists())

    def save_change(self):
        """Commits one new file."""
        (self.clone / "new").write_text("new\n", encoding="utf-8")
        return self.save("second")

    def test_it_waits_for_its_own_earlier_jobs(self):
        """A queue with a job of these scripts refuses a submission before anything is shipped."""
        (self.cluster / "queue").write_text("<JB_name>tfm-cuda-lane1</JB_name>\n<JB_name>other</JB_name>\n", encoding="utf-8")
        self.assertIn("wait for them or set VALIDATION_HOLD", self.rerun("submit", status=1))
        self.assertFalse((self.cluster / "src").exists())
        (self.cluster / "queue").write_text("<JB_name>other</JB_name>\n", encoding="utf-8")
        self.rerun("submit")

    def test_logs_are_collected_and_only_the_build_is_removed(self):
        """The copy is a folder that record.py can start from; logs and scripts survive the cleaning."""
        self.rerun("submit")
        campaign = f"shortfalls-{self.commit[:8]}"
        log = self.cluster / "logs" / campaign / "tfm-cuda-lane1.102" / "steps.tsv"
        log.parent.mkdir()
        log.write_text("label\trc\tsecs\tgpu_peak_mib\tresult\nx\t101\t1\t2\t\n", encoding="utf-8")
        (log.parent / "x.log").write_text("failed\n", encoding="utf-8")
        (log.parent / "summary.txt").write_text(
            "host=node job=102 name=tfm-cuda-lane1 args=suites start=2026-01-01T00:00:00-05:00\n"
            f"campaign={campaign} commit={self.commit} dirty_entries=0\nGPU 0, NVIDIA L40S, 8.9, 610.57.04, 46068, 350.00\n"
            "EXIT status=30 end=2026-01-01T00:00:02-05:00\n", encoding="utf-8")
        (self.cluster / "logs" / campaign / "build-main.json").write_text("{}", encoding="utf-8")
        self.assertIn("EXIT status=30", self.rerun("status"))
        evidence = self.root / "evidence"
        self.assertIn("record.py --draft", self.rerun("collect", str(evidence)))
        self.assertEqual((evidence / "logs" / log.parent.name / "steps.tsv").read_bytes(), log.read_bytes())
        self.assertEqual((evidence / "logs/qacct.txt").read_text().count("jobnumber"), len(self.jobs()))
        self.assertEqual((evidence / "jobs/commit").read_text().strip(), self.commit)
        self.assertTrue((evidence / "jobs/gpu.sh").is_file())
        self.assertFalse((evidence / "logs/build-main.json").exists())
        subprocess.run([sys.executable, SCRIPTS / "record.py", "--draft", evidence], capture_output=True, check=True)
        narrative = json.loads((evidence / "narrative.json").read_text(encoding="utf-8"))
        self.assertEqual([finding["steps"] for finding in narrative["findings"]], [["102/x"]])
        for build in ("bin/" + campaign, "target/shortfalls"):
            (self.cluster / build).mkdir(parents=True)
        self.rerun("clean")
        for gone in ("src/" + campaign, "bin/" + campaign, "target/shortfalls"):
            self.assertFalse((self.cluster / gone).exists(), gone)
        self.assertTrue(log.is_file() and (self.cluster / "jobs" / campaign / "gpu.sh").is_file())

    def test_wrong_calls_explain_the_usage(self):
        """An unknown command prints the header of the script and changes nothing."""
        self.assertIn("VALIDATION_PROJECT", self.rerun("run", status=2))
        self.assertIn("rerun.sh collect", self.rerun("collect", status=2))
        self.assertEqual(list(self.cluster.iterdir()), [])


class JobTests(ClusterTests):
    """Run the job scripts themselves, with stand-ins for Cargo and the GPU."""

    def setUp(self):
        """Submits a campaign and prepares what its jobs read."""
        super().setUp()
        self.rerun("submit")
        for folder in ("models", "references"):
            (self.cluster / folder).mkdir()
        (self.cluster / "artifact.json").write_text(json.dumps({
            "reason": "compiler-artifact", "executable": str(self.root / "stubs/program"), "profile": {"test": True},
            "target": {"name": "suite", "kind": ["test"]}}) + "\n", encoding="utf-8")

    def job(self, script, *groups, status, **settings):
        """Runs a job script of the campaign and returns its output."""
        folder = self.cluster / "jobs" / f"shortfalls-{self.commit[:8]}"
        result = subprocess.run(["bash", folder / script, *groups], capture_output=True, text=True, check=False, env={
            **self.environment, "VALIDATION_JOBS": str(folder), "TMPDIR": str(self.root), "JOB_ID": "7",
            "JOB_NAME": "job", "NSLOTS": "1", **settings})
        self.assertEqual(result.returncode, status, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def test_a_build_removes_the_library_of_other_commits_first(self):
        """All commits share a build folder, where Cargo would take a library that is newer than this source for current."""
        self.job("build.sh", "main", status=0)
        calls = (self.cluster / "cargo-calls").read_text(encoding="utf-8").splitlines()
        steps = [call.split()[1] for call in calls]
        self.assertLess(steps.index("clean"), steps.index("test"), calls)
        self.assertIn("-p own@0.1.0", calls[steps.index("clean")])

    def test_a_failed_build_stops_the_gpu_jobs(self):
        """A program that did not compile must not pass for one that the commit does not have."""
        self.assertIn("BUILD main FAILED", self.job("build.sh", "main", status=21, BUILD_STATUS="101"))
        summary = self.job("gpu.sh", "suites", status=15)
        self.assertIn("ABORT BUILD main FAILED", summary)
        self.assertNotIn("SKIP", summary)
        self.job("build.sh", "main", status=0)
        self.assertNotIn("ABORT", self.job("gpu.sh", "suites", status=0, JOB_ID="8"))


if __name__ == "__main__":
    unittest.main()
