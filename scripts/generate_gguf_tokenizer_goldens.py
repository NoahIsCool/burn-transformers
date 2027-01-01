#!/usr/bin/env python3
"""Convert small tokenizers of every supported kind with llama.cpp's converter.

A GGUF file names the rules by which a tokenizer splits a text, but does not
contain them; ``src/tokenization/gguf`` completes them. Two files in
``tests/fixtures/gguf_tokenizers`` test that:

``originals.json``
    What the ``tokenizer.json`` of a published model says apart from its
    vocabulary: normalizer, splitting, template, decoder, and options, with the
    repository and the commit. ``--record`` adds an entry from a local folder.
``goldens.json``
    A toy vocabulary for each kind of tokenizer, the GGUF file that the official
    converter writes for every original with this vocabulary, and a digest of the
    token IDs that Hugging Face's ``tokenizers`` assigns to the sample texts.

``tests/gguf_tokenizers.rs`` imports the GGUF files and compares them with the
originals on these and on random texts. The merges of the toy vocabularies are
trained on the sample texts without splitting them, so that many of them cross
the borders between words: a border at a wrong place changes the token IDs.

Two parts of the converter are replaced. It identifies a splitting rule by a
digest of the token IDs of one text, which a toy vocabulary changes, so the
name comes from ``originals.json``. And it reads ``SentencePiece`` models with a
package that this project does not need; a stand-in reads the toy pieces.

The tool needs Transformers 5.2.0, tokenizers 0.22.2, and a local llama.cpp
checkout at the pinned commit; it downloads nothing::

    python3 scripts/generate_gguf_tokenizer_goldens.py --llama-cpp ~/llama.cpp [--check]
    python3 scripts/generate_gguf_tokenizer_goldens.py --record NAME --folder MODEL \\
        --source ORG/NAME --commit SHA --architecture CLASS --pre RULES [--also TOKEN ...]

``--check`` compares with the existing goldens instead of writing them.
"""

from __future__ import annotations

import argparse
import base64
import collections
import hashlib
import importlib.machinery
import json
import logging
import os
import subprocess
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Iterable

# Keep the run local before importing the packages that could use a network.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

#: Folder of both files.
FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "gguf_tokenizers"
ORIGINALS = FIXTURES / "originals.json"
GOLDENS = FIXTURES / "goldens.json"

#: llama.cpp commit whose converter writes the files.
LLAMA_CPP_COMMIT = "f863e4313525bee97d44bd79749cb347f129d511"

#: Parts of the checkout that take part in a conversion.
CONVERTER_PATHS = ("conversion", "gguf-py/gguf")

#: Packages that define the reference.
VERSIONS = {"transformers": "5.2.0", "tokenizers": "0.22.2"}

#: Parts of ``tokenizer.json`` that an original consists of.
PIPELINE = ("normalizer", "pre_tokenizer", "post_processor", "decoder")

#: Roles of tokens in ``tokenizer_config.json``.
ROLES = ("bos_token", "eos_token", "unk_token", "pad_token")

#: Settings of ``tokenizer_config.json`` that the converter reads.
SETTINGS = ("add_bos_token", "add_eos_token")

#: Texts at whose borders the splitting rules differ.
TEXTS = (
    "Hello, world! The quick brown fox isn't here; it's THERE, and they'LL see.",
    " leading space, trailing space ",
    "camelCaseWord HTTPServer iPhone's x86_64 snake_case_name",
    "0 12 345 6789 1234567 3.14159 1,000,000 v1.2.3-rc4 0x1F",
    "a  b   c    d\te\t\tf",
    "one\ntwo\n\nthree\r\nfour\n\n\n  five\n \n six  \n",
    "if (x > 0) {\n    return y[i] += 2; // done\n}\n",
    "path/to/file.txt, a/b/\n, end./\n\nhttps://example.org/?q=1&r=2",
    "?!\n\n...\n(\n)\n---\n===\n",
    "naïve café résumé Ünïcödé",
    "nai\u0308ve cafe\u0301 x\u0301y q\u0307\u0323z \u0301lead",
    "Привет, мир! Γειά σου Κόσμε",
    "你好，世界！我们在学习。繁體中文",
    "こんにちは世界。カタカナ ひらがな",
    "한국어 텍스트입니다",
    "नमस्ते दुनिया สวัสดีชาวโลก",
    "مرحبا بالعالم שלום עולם",
    "🚀 launch 👩🏽‍💻 ok 🇺🇸!",
    "½ ² Ⅷ ① ٣٤ ＡＢＣ１２３ “quoted” – dash…",
    "a\u00a0b\u2003c\u3000d\u200be\ufefff",
    "õ ÷ Á Ċ ĉ Ġ ▁x ▁▁y",
    "xylem zebra xylem42",
    "tab\there \u0007 bell \u001b[0m \u007f",
    "'s 't 'RE 'Ve don't can’t",
    "",
)

#: Words of the toy vocabularies that no merges lead to.
UNREACHABLE = ("xylem", " xylem", "zebra")

#: Merges of a toy vocabulary.
MERGES = 100

#: Configuration values that the converters of all architectures accept.
CONFIG: dict[str, Any] = {
    "hidden_size": 16,
    "intermediate_size": 24,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "max_position_embeddings": 512,
    "rms_norm_eps": 1e-6,
    "layer_norm_epsilon": 1e-6,
    "layer_types": ["full_attention"] * 2,
    "mtp_num_hidden_layers": 1,
    "hybrid_override_pattern": "M*",
    "mamba_num_heads": 4,
    "mamba_head_dim": 8,
    "ssm_state_size": 4,
    "n_groups": 2,
    "expand": 2,
    "n_layer": 2,
    "n_embd": 16,
    "n_head": 4,
    "n_ctx": 512,
}


def byte_symbols() -> list[str]:
    """List the visible characters that stand for the bytes 0 to 255 (GPT-2)."""

    visible = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = iter(range(256, 512))
    return [chr(byte) if byte in visible else chr(next(others)) for byte in range(256)]


def train(texts: Iterable[list[str]], count: int) -> list[tuple[str, str]]:
    """Learn merges from whole texts; the most frequent pair is always the next.

    Of equally frequent pairs the alphabetically first one is taken, so the
    result does not depend on the order of a hash table.
    """

    texts = [list(text) for text in texts]
    merges: list[tuple[str, str]] = []
    while len(merges) < count:
        pairs = collections.Counter(pair for text in texts for pair in zip(text, text[1:]))
        if not pairs:
            break
        pair = min(pairs, key=lambda pair: (-pairs[pair], pair))
        merges.append(pair)
        for text in texts:
            index = 0
            while index + 1 < len(text):
                if (text[index], text[index + 1]) == pair:
                    text[index : index + 2] = ["".join(pair)]
                index += 1
    return merges


def byte_vocabulary() -> dict[str, Any]:
    """Build the vocabulary whose tokens are spelled in bytes."""

    symbols = byte_symbols()
    spell = lambda text: [symbols[byte] for byte in text.encode("utf-8")]
    merges = train((spell(text) for text in TEXTS), MERGES)
    words = ["".join(spell(word)) for word in UNREACHABLE]
    tokens = dict.fromkeys([*symbols, *("".join(pair) for pair in merges), *words])
    return {"tokens": list(tokens), "merges": [" ".join(pair) for pair in merges]}


def character_vocabulary(runs: Iterable[str]) -> dict[str, Any]:
    """Build a vocabulary that is spelled in characters, with scores.

    As in ``SentencePiece``, a union scores the higher the earlier it was
    learned, all characters score less, and spaces only begin a piece. The
    merges are derived as Transformers does it when it converts such a model.
    ``runs`` are added tokens of the original that consist of spaces and also
    take part in the merges, before all others.
    """

    from transformers.tokenization_utils_base import generate_merges

    space = "\u2581"
    texts = [
        [character for character in text.replace(" ", space)]
        for text in TEXTS
    ]
    # Characters after the last common script stay unknown and become bytes.
    known = sorted({c for text in texts for c in text if c.isprintable() and ord(c) < 0x3000})
    parts = [part for text in texts for part in split_before(text, space, set(known))]
    unions = ["".join(pair) for pair in train(parts, MERGES)]
    runs = list(runs)
    pieces = [*(f"<0x{byte:02X}>" for byte in range(256)), *unions]
    pieces += [character for character in known if character not in unions]
    scores = [0.0] * 256 + [-float(rank) for rank in range(len(pieces) - 256)]
    numbers = {piece: number for number, piece in enumerate([*pieces, *runs])}
    ranks = {piece: float("inf") for piece in runs}
    ranks |= dict(zip(pieces[256:], scores[256:], strict=True))
    merges = generate_merges({piece: numbers[piece] for piece in ranks}, ranks)
    return {"tokens": pieces, "scores": scores, "merges": [" ".join(pair) for pair in merges]}


def split_before(text: list[str], space: str, known: set[str]) -> Iterable[list[str]]:
    """Cut a text before every run of spaces and at unknown characters."""

    part: list[str] = []
    for character in text:
        starts = character == space and part and part[-1] != space
        if starts or character not in known:
            yield part
            part = []
        if character in known:
            part.append(character)
    yield part


def number_ids(value: Any, numbers: dict[str, int]) -> Any:
    """Replace the token numbers in a template by those of the toy vocabulary."""

    if isinstance(value, list):
        return [number_ids(item, numbers) for item in value]
    if not isinstance(value, dict):
        return value
    if set(value) == {"id", "ids", "tokens"}:
        return {**value, "ids": [numbers[token] for token in value["tokens"]]}
    return {key: number_ids(item, numbers) for key, item in value.items()}


def original_tokenizer(original: dict[str, Any], vocabulary: dict[str, Any]) -> dict[str, Any]:
    """Put an original's pipeline around a toy vocabulary, as ``tokenizer.json``.

    Tokens in bytes come before the added tokens, and tokens in characters
    after them, as in the published models.
    """

    texts = [token["content"] for token in original["added_tokens"]]
    pieces = "scores" in vocabulary
    order = [*texts, *vocabulary["tokens"]] if pieces else [*vocabulary["tokens"], *texts]
    numbers = {text: number for number, text in enumerate(dict.fromkeys(order))}
    added = [
        {
            "id": numbers[token["content"]],
            "content": token["content"],
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": token["normalized"],
            "special": token["special"],
        }
        for token in original["added_tokens"]
    ]
    added.sort(key=lambda token: token["id"])
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": added,
        **{part: number_ids(original["pipeline"][part], numbers) for part in PIPELINE},
        "model": {
            **original["model"],
            "vocab": numbers,
            "merges": [merge.split(" ") for merge in vocabulary["merges"]],
        },
    }


class ToyProcessor:
    """Stand-in for ``sentencepiece.SentencePieceProcessor`` that reads JSON."""

    def LoadFromFile(self, path: str) -> None:
        """Read the pieces and their scores."""

        content = json.loads(Path(path).read_text(encoding="utf-8"))
        self.pieces, self.unknown = content["pieces"], content["unknown"]
        self.control = set(content["control"])

    def vocab_size(self) -> int:
        """Return the number of pieces."""

        return len(self.pieces)

    def IdToPiece(self, number: int) -> str:
        """Return the text of a piece."""

        return self.pieces[number][0]

    def GetScore(self, number: int) -> float:
        """Return the score of a piece."""

        return self.pieces[number][1]

    def IsUnknown(self, number: int) -> bool:
        """Tell whether a piece replaces unknown text."""

        return self.IdToPiece(number) == self.unknown

    def IsControl(self, number: int) -> bool:
        """Tell whether a piece structures the input."""

        return self.IdToPiece(number) in self.control

    def IsUnused(self, number: int) -> bool:
        """Tell whether a piece is reserved; the toy models have none."""

        return False

    def IsByte(self, number: int) -> bool:
        """Tell whether a piece is a single byte."""

        text = self.IdToPiece(number)
        return len(text) == 6 and text.startswith("<0x")


def write_model(folder: Path, original: dict[str, Any], vocabulary: dict[str, Any]) -> dict[str, Any]:
    """Write everything that the converter reads and return ``tokenizer.json``."""

    tokenizer = original_tokenizer(original, vocabulary)
    numbers = tokenizer["model"]["vocab"]
    decoder = {
        str(token["id"]): {key: value for key, value in token.items() if key != "id"}
        for token in tokenizer["added_tokens"]
    }
    settings = {
        "tokenizer_class": "PreTrainedTokenizerFast",
        **original["settings"],
        **original["roles"],
        "added_tokens_decoder": decoder,
    }
    # Two numbers more than tokens, as in models with a rounded table size.
    config = {
        **CONFIG,
        "architectures": [original["architecture"]],
        "vocab_size": len(numbers) + 2,
    }
    documents = {
        "tokenizer.json": tokenizer,
        "tokenizer_config.json": settings,
        "config.json": config,
    }
    if "scores" in vocabulary and original["pre"] != "gemma4":
        scores = dict(zip(vocabulary["tokens"], vocabulary["scores"], strict=True))
        control = [token["content"] for token in tokenizer["added_tokens"] if token["special"]]
        documents["tokenizer.model"] = {
            "pieces": [[text, scores.get(text, 0.0)] for text in numbers],
            "unknown": original["roles"].get("unk_token"),
            "control": control,
        }
    for name, document in documents.items():
        (folder / name).write_text(json.dumps(document), encoding="utf-8")
    return tokenizer


def convert(folder: Path, output: Path, architecture: str, pre: str) -> bytes:
    """Run the official converter for the vocabulary and return its file.

    The settings of the model itself are left out.
    """

    import gguf
    from conversion import get_model_class

    converter = get_model_class(architecture)
    # The base class requires that every subclass names its architecture.
    members = {
        "model_arch": converter.model_arch,
        "get_vocab_base_pre": lambda self, tokenizer: pre,
        "set_gguf_parameters": lambda self: None,
    }
    patched = type(converter.__name__, (converter,), members)
    model = patched(folder, gguf.LlamaFileType.MOSTLY_F16, output, model_name="toy")
    model.write_vocab()
    return output.read_bytes()


def digest(rows: list[list[int]]) -> str:
    """Hash the token IDs of all texts, written as JSON without spaces."""

    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def generate(originals: dict[str, Any]) -> dict[str, Any]:
    """Build the golden document from all originals."""

    from tokenizers import Tokenizer

    vocabularies = {"bytes": byte_vocabulary()}
    cases = {}
    for name, original in originals.items():
        kind = "bytes"
        if original["model"].get("byte_fallback"):
            texts = [token["content"] for token in original["added_tokens"]]
            runs = [text for text in texts if set(text) == {"\u2581"}]
            kind = "runs" if runs else "characters"
            if kind not in vocabularies:
                vocabularies[kind] = character_vocabulary(runs)
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "model"
            folder.mkdir()
            tokenizer = write_model(folder, original, vocabularies[kind])
            output = Path(temporary) / "toy.gguf"
            file = convert(folder, output, original["architecture"], original["pre"])
        reference = Tokenizer.from_str(json.dumps(tokenizer))
        cases[name] = {
            "vocabulary": kind,
            "gguf": base64.b64encode(file).decode("ascii"),
            "ids_sha256": digest([reference.encode(text).ids for text in TEXTS]),
        }
    return {
        "generator": "scripts/generate_gguf_tokenizer_goldens.py",
        "llama_cpp_commit": LLAMA_CPP_COMMIT,
        "versions": VERSIONS,
        "texts": list(TEXTS),
        "vocabularies": vocabularies,
        "cases": cases,
    }


def record(options: argparse.Namespace) -> dict[str, Any]:
    """Describe the tokenizer in a local folder without its vocabulary.

    Of the added tokens it keeps those with a role, those listed with
    ``--also``, and two more of every combination of properties.
    """

    tokenizer = json.loads((options.folder / "tokenizer.json").read_text(encoding="utf-8"))
    settings = json.loads((options.folder / "tokenizer_config.json").read_text(encoding="utf-8"))
    roles = {}
    for role in ROLES:
        value = settings.get(role)
        text = value.get("content") if isinstance(value, dict) else value
        if text is not None:
            roles[role] = text
    wanted = {*roles.values(), *options.also}
    chosen, properties = [], collections.Counter()
    for token in tokenizer["added_tokens"]:
        if any(token[flag] for flag in ("single_word", "lstrip", "rstrip")):
            raise SystemExit(f"{token['content']!r} has a property that GGUF files cannot express")
        kind = (token["special"], token["normalized"])
        if token["content"] not in wanted:
            properties[kind] += 1
            if properties[kind] > 2:
                continue
        chosen.append({key: token[key] for key in ("content", "special", "normalized")})
    if missing := wanted - {token["content"] for token in chosen}:
        raise SystemExit(f"not among the added tokens: {', '.join(sorted(missing))}")
    model = tokenizer["model"]
    return {
        "source": options.source,
        "commit": options.commit,
        "architecture": options.architecture,
        "pre": options.pre,
        "roles": roles,
        "settings": {key: settings[key] for key in SETTINGS if key in settings},
        "added_tokens": chosen,
        "pipeline": {part: tokenizer.get(part) for part in PIPELINE},
        "model": {key: value for key, value in model.items() if key not in ("vocab", "merges")},
    }


def require_pins(checkout: Path) -> None:
    """Refuse another converter or another reference than the pinned ones."""

    import importlib.metadata

    def git(*arguments: str) -> str:
        """Return the output of a git command in the checkout."""

        # An inherited GIT_DIR would win over -C and name another repository.
        environment = {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}
        command = ["git", "-C", str(checkout), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True, env=environment).stdout.strip()

    commit = git("rev-parse", "HEAD")
    if commit != LLAMA_CPP_COMMIT:
        raise SystemExit(f"{checkout} is at {commit}, expected {LLAMA_CPP_COMMIT}")
    if changes := git("status", "--porcelain", "--", *CONVERTER_PATHS):
        raise SystemExit(f"{checkout} has local changes:\n{changes}")
    for package, expected in VERSIONS.items():
        if (found := importlib.metadata.version(package)) != expected:
            raise SystemExit(f"{package} {found}, expected {expected}")


def install_stand_in() -> None:
    """Offer :class:`ToyProcessor` as the package ``sentencepiece``."""

    module = types.ModuleType("sentencepiece")
    module.__spec__ = importlib.machinery.ModuleSpec("sentencepiece", None)
    module.SentencePieceProcessor = ToyProcessor
    sys.modules["sentencepiece"] = module


def write(path: Path, document: dict[str, Any]) -> None:
    """Write a document as readable JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(document, indent=1, ensure_ascii=False)
    path.write_text(text + "\n", encoding="utf-8")


def main(arguments: list[str] | None = None) -> int:
    """Parse arguments, then record an original or write or check the goldens."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--llama-cpp", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--record", metavar="NAME")
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--also", action="append", default=[], metavar="TOKEN")
    for name in ("source", "commit", "architecture", "pre"):
        parser.add_argument(f"--{name}")
    options = parser.parse_args(arguments)

    if options.record:
        required = ("folder", "source", "commit", "architecture", "pre")
        if absent := [name for name in required if getattr(options, name) is None]:
            parser.error(f"--record also needs --{', --'.join(absent)}")
        originals = json.loads(ORIGINALS.read_text(encoding="utf-8")) if ORIGINALS.is_file() else {}
        originals[options.record] = record(options)
        write(ORIGINALS, originals)
        return 0
    if options.llama_cpp is None:
        parser.error("--llama-cpp is required")

    checkout = options.llama_cpp.expanduser()
    require_pins(checkout)
    install_stand_in()
    sys.path[:0] = [str(checkout), str(checkout / "gguf-py")]
    logging.disable(logging.WARNING)
    document = generate(json.loads(ORIGINALS.read_text(encoding="utf-8")))
    if not options.check:
        write(GOLDENS, document)
    elif not GOLDENS.is_file() or json.loads(GOLDENS.read_text(encoding="utf-8")) != document:
        print(f"{GOLDENS} differs from the regenerated goldens", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
