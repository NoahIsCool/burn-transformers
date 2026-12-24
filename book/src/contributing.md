# Contributing to this book

The book lives in
[`book/`](https://github.com/NoahIsCool/burn-transformers/blob/main/book/book.toml)
and is built with [mdBook](https://rust-lang.github.io/mdBook/):

```sh
cargo install mdbook --version 0.5.4 --locked
```

```sh
mdbook serve book --open
```

Every page has an edit button that opens its source on GitHub.

## Code

No code is typed into a chapter without a check:

| Code | How to write it | What checks it |
| --- | --- | --- |
| Longer code from a running program | Include it from `examples/` between `ANCHOR` comments, in a `rust,ignore` block | CI builds, tests, and runs the examples |
| A short snippet | Write it in a `rust` block that compiles by itself | The `guides` gate compiles it |

Lines that start with `# ` are compiled but hidden, and the reader can reveal them.
Use them for imports and function headers. Run the gate before you commit:

```sh
python3 scripts/check_release.py --gate guides
```

It also finds broken links, missing anchors, and chapters that `SUMMARY.md` does not
list. Name a section's first page `index.md`; mdBook breaks links to a chapter
called `README.md`.

## Output and figures

Numbers in the text come from real runs. When you change an example, run it again and
update every place that quotes it:

| Example | Quoted in |
| --- | --- |
| `guide` | All [Basic workflow](./basic-workflow/index.md) chapters |
| `compare_mixers` | [Comparing architectures](./comparing-architectures.md) |
| `llama_generate`, `logit_lens`, `steering` | [Working with checkpoints](./checkpoints/index.md) |

`guide` writes its two figures to `target/guide/`; copy them to `book/src/images/`.

## Style

- Say what the reader can do, then how, then why it works.
- Explain a term where it first appears.
- State limits next to the claim they limit.
- Claim no more support for a model than
  [SUPPORT.md](https://github.com/NoahIsCool/burn-transformers/blob/main/SUPPORT.md)
  does.
