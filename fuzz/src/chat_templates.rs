//! Untrusted chat templates and messages rendered through [`LocalTokenizer::render_chat`].
//!
//! Chat templates ship inside checkpoints and are therefore untrusted
//! programs. The renderer promises a bounded sandbox: no loader (so
//! `include`/`extends`/`import` fail), a fuel budget, a recursion limit, and a
//! bounded printing depth. For every input the harness writes a tiny word-level
//! tokenizer plus a template assembled from Jinja fragments and raw input bytes,
//! and checks:
//!
//! 1. **Loading.** A whitespace-only template is rejected at load time; any other
//!    template loads, embedded in `tokenizer_config.json` as a string, a named
//!    list, or a map, or as separate `chat_template.jinja` and
//!    `additional_chat_templates/tool_use.jinja` files. The loaded templates
//!    are exactly the stored ones: template files replace a decoy
//!    `chat_template` entry in the config and are read with Python's universal
//!    newlines, as in Hugging Face 5.2.
//! 2. **Rendering never panics** and fails only with [`Error::Tokenizer`]. The
//!    documented argument checks fail whenever they apply: no messages, both
//!    `continue_final_message` and `add_generation_prompt`, an unknown template
//!    name, a non-list or non-object `documents`, an `extra_context` name from
//!    the full reserved list ([`RESERVED_VARIABLES`]), and an extra message key
//!    that shadows any named field ([`MESSAGE_FIELDS`]).
//! 3. **Determinism.** With `strftime_now` pinned (`current_time_unix_seconds`,
//!    including `i64::MIN` and `i64::MAX`), rendering twice gives the same result.
//! 4. **Selection.** Without a template name, rendering equals rendering with
//!    the name Hugging Face 5.2's `get_chat_template` picks: `tool_use` when
//!    `tools` is set and the checkpoint has a named `tool_use` template, else
//!    `default` (finding CHAT-4, fixed). Templates carry distinguishing
//!    `D:`/`T:` prefixes when flag bit 7 is set.
//! 5. **Tokenization.** [`LocalTokenizer::encode_chat`] equals encoding the
//!    rendered prompt without added special tokens (both fail for a prompt that
//!    encodes to no tokens) and fails whenever rendering fails.
//! 6. **Resources.** Rendering finishes within [`RENDER_TIME_LIMIT`] and its
//!    output stays below [`OUTPUT_BYTE_LIMIT`]. Besides fuel, the renderer
//!    bounds the rendered prompt and every value built by `+`, `~`, `*`,
//!    printing, and the size-controlled builtins (findings CHAT-1..3, fixed),
//!    so the growth fragments below use large counts.
//! 7. **Native stack.** Everything runs on a thread with [`RENDER_STACK`]
//!    bytes of stack, half of what Rust gives a spawned thread. MiniJinja
//!    parses, compiles, prints, compares, and drops by native recursion, and an
//!    overflow aborts the process, which `catch_unwind` cannot stop. The
//!    renderer refuses constructs and values that nest too deeply, so the
//!    generator repeats every nesting construct ([`NESTINGS`]) up to 2,047
//!    times and builds nested values in loops (finding CHAT-8, fixed).
//!    MiniJinja's jumps, captures, and macros can also run something else than
//!    the template says, which no limit on its text sees, so the generator puts
//!    statements inside each other ([`STATEMENTS`]) with `loop(...)`, `break`,
//!    `caller`, and stores in them (findings CHAT-14 and CHAT-15, fixed).
//!
//! Hangs and memory blow-ups beyond these limits surface as libFuzzer timeouts
//! or RSS-limit failures.

use std::{
    collections::BTreeMap,
    fs, panic, thread,
    time::{Duration, Instant},
};

use serde_json::{Value, json};
use transformers::{ChatMessage, ChatTemplateOptions, EncodeOptions, Error, LocalTokenizer};

use crate::Bytes;

/// Upper bound on one render's wall time, far above the fuel budget's cost.
pub const RENDER_TIME_LIMIT: Duration = Duration::from_secs(2);
/// Upper bound on one rendered prompt's size.
///
/// The renderer documents no output bound; the harness asserts one far above
/// any template from a real checkpoint so that amplification (string doubling,
/// repetition, padding methods) is reported as a finding.
pub const OUTPUT_BYTE_LIMIT: usize = 64 * 1024 * 1024;
/// Stack of the thread that loads, renders, and encodes.
///
/// The renderer promises to stay within a fixed part of the 2 MiB that Rust
/// gives a spawned thread, in optimized and unoptimized builds.
pub const RENDER_STACK: usize = 1024 * 1024;

/// Word-level fixture tokenizer: `<unk>`=0, `<pad>`=1, `<bos>`=2, `<eos>`=3, `hello`=4, `world`=5.
///
/// Whitespace pre-tokenization plus an unknown token make every string encodable.
const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"<unk>":0,"<pad>":1,"<bos>":2,"<eos>":3,"hello":4,"world":5},"unk_token":"<unk>"}}"#;

/// Jinja fragments the template generator concatenates.
///
/// They cover the Hugging Face idioms the renderer rewrites or emulates
/// (`generation` blocks, conditional keyword arguments, Python string and dict
/// methods, `tojson`, `raise_exception`, `strftime_now`, loop controls) and the
/// features the sandbox must refuse or bound (loaders, deep recursion, large
/// loops, string and sequence growth, huge repetition and padding counts).
/// Growth fragments use counts that exceed the renderer's limits: findings
/// CHAT-1..3 (see the sibling tests) are fixed, so they must fail contextually
/// and quickly, as must the retained copies, slices, splats, and namespace
/// floods of the follow-up review. Shared-structure comparisons, which the
/// renderer documents as unbounded, are deliberately absent.
const FRAGMENTS: &[&str] = &[
    "{{ ",
    " }}",
    "{% ",
    " %}",
    "{# ",
    " #}",
    "{%- ",
    " -%}",
    "\n",
    "{% for message in messages %}",
    "{% endfor %}",
    "{% if add_generation_prompt %}<assistant>{% endif %}",
    "{% if message['role'] == 'user' %}",
    "{% elif message.role == 'assistant' %}",
    "{% else %}",
    "{% endif %}",
    "{{ message['role'] }}",
    "{{ message.content }}",
    "{{ message.content | trim }}",
    "{{ message.content is string }}",
    "{{ message.tool_calls | tojson }}",
    "{{ message.reasoning_content }}",
    "{% generation %}{{ message.content }}{% endgeneration %}",
    "{{ bos_token }}",
    "{{ eos_token }}",
    "{{ raise_exception('template refused') }}",
    "{{ strftime_now('%Y-%m-%d %H:%M:%S %A %B %j') }}",
    "{{ tools | tojson }}",
    "{{ messages | tojson(indent=2) }}",
    "{{ documents }}",
    "{% set ns = namespace(text='a', count=0, l=[1]) %}",
    "{% set ns.text = ns.text ~ ns.text %}",
    "{% set ns.count = ns.count + 1 %}",
    "{{ ns.text | length }}",
    "{% raw %}{{ not parsed }}{% endraw %}",
    "{{ 'a b  c'.split() }}",
    "{{ ' x '.strip() }}",
    "{{ 'abc'.startswith(('a', 'z')) }}",
    "{{ 'a,b'.split(',', 1) }}",
    "{{ 'line\\nnext'.splitlines() }}",
    "{{ 'Mixed'.swapcase() }}",
    "{{ 'abcabc'.replace('b', 'bb') }}",
    "{{ 'abcabc'.count('b') }}",
    "{{ 'abc'.find('c') }}",
    "{{ '12'.isdigit() }}",
    "{{ {'k': [1, 2.5, none, true]} }}",
    "{{ {'k': 1}.items() | list }}",
    "{{ {'k': 1}.get('missing', 0) }}",
    "{{ 1.25 | round(1, 'ceil') }}",
    "{{ 2.5 | round }}",
    "{{ [1, 2] | join(', ') }}",
    "{{ none | string }}",
    "{{ true ~ 'x' }}",
    "{{ '%s' % 1 }}",
    "{{ 'ab' * 3 }}",
    "{{ range(5) | list }}",
    "{% for i in range(100) %}{% for j in range(100) %}{{ i * j }}{% endfor %}{% endfor %}",
    "{% for i in range(40) %}{% set ns.text = ns.text ~ ns.text %}{% endfor %}",
    "{% for i in range(40) %}{% set ns.l = ns.l + ns.l %}{% endfor %}{{ ns.l | length }}",
    "{{ 'ab' * 4611686018427387904 }}",
    "{{ ns.text * 100000000 }}",
    "{{ ns.l * 100000000 }}",
    "{{ ns.text | indent(100000000) }}",
    "{{ ns.text | replace('', ns.text * 1000) }}",
    "{{ '%999999999s' | format(ns.text) }}",
    "{% for i in range(300) %}{% set ns.l = [ns.l, ns.text | list, ns.text | reverse] %}{% endfor %}",
    "{% for i in range(300) %}{% set ns.l = [ns.l, ns.text[1:], ns.text.split('a')] %}{% endfor %}",
    "{{ ns.text[::-1] }}{{ messages[::-1] | list | length }}{{ messages[1:] | length }}",
    "{{ dict(**{'a': 1}) }}{{ range(*[1, 3]) | list }}{{ '%s' | format(*ns.l) }}",
    "{% for i in range(20000) %}{% set x = namespace(i=i) %}{% endfor %}",
    "{% set ns.me = ns %}{% set ns.all = [ns, ns.l] %}",
    "{{ 3 is divisibleby 0 }}{{ debug() }}",
    "{% macro m(x) %}{{ m(x) }}{% endmacro %}{{ m(1) }}",
    "{% macro m(x) %}<{{ x }}>{% endmacro %}{{ m(key=1 if true else 2) }}",
    "{{ f(key=a if c else b) }}",
    "{% for message in messages %}{% if loop.first %}{% continue %}{% endif %}{{ loop.index }}{% break %}{% endfor %}",
    "{% include 'other' %}",
    "{% extends 'base' %}",
    "{% import 'macros' as macros %}",
    "{{ x is iterable }}",
    "{{ messages is sequence }}",
    "{{ enable_thinking is defined }}",
    "{{ add_vision_id }}",
    "{{ date_string }}",
    "{{ undefined_name.attribute }}",
    "{{ messages[0]['content'][0]['text'] }}",
    "{{ (messages | length) - 1 }}",
    "{{ messages[-1].content }}",
    "{{ 1 / 0 }}",
    "{{ 'x' | tojson(indent='bad') }}",
    "CONTINUE_FINAL_MESSAGE_TAG ",
    "{",
    "}",
    "%",
    "'",
    "\"",
    "é漢🙂",
    "{% for i in range(5000) %}{% set ns.l = [ns.l] %}{% endfor %}",
    "{% for i in range(5000) %}{% set ns.l = {'l': ns.l, i: 1} %}{% endfor %}",
    "{% for i in range(5000) %}{% set ns.l = ns.l[1:] %}{% endfor %}",
    "{% for i in range(5000) %}{% set ns.l = ns.l | zip(ns.l) %}{% endfor %}",
    "{% for i in range(5000) %}{% set ns.l = ns.l | list | batch(1) | list %}{% endfor %}",
    "{% for i in range(5000) %}{% set ns.l = namespace(l=ns.l) %}{% endfor %}",
    "{% set ns.l = [ns.l, messages, tools] %}{{ ns.l == [ns.l] }}{{ ns.l | tojson | length }}",
    "{% set ns.l = {'l': ns.l}.items() | list %}{{ ns.l | string | length }}{{ ns.l in [ns.l] }}",
    "{{ [ns] == [ns] }}{{ {'n': ns} }}{{ [ns.l, ns.l] | unique | sort | first }}",
    "{% for a in [ns.l] recursive %}{{ loop.changed(a) }}{{ loop([[a]]) }}{% endfor %}",
    "{{ ('%(a)9999d' * 5000) | format({'a': 1}) }}",
    "{{ loop([ns.l]) }}",
    "{% do loop([a]) %}",
    "{% do ns.l %}",
    "{% break %}",
    "{% continue %}",
    "{% set ns.l = [ns.l] %}",
    "{% set ns.l = [x] %}",
    "{% set ns.l = [a] %}",
    "{% set ns.l = 0 %}",
    "{{ ns.l }}",
    "{{ ns.l == [ns.l] }}",
    "{{ [ns.l, ns.l] | sort | length }}",
    "{{ ns.l | tojson | length }}",
    "{{ m([ns.l]) }}",
    "{{ caller([ns.l]) }}",
    "{{ m(**{'caller': ns.l}) }}",
    "{% set ns.f = m %}",
    "{% set ns.l = ns.f([ns.l]) %}",
    "{% set ns.l = loop %}",
    "{{ loop.cycle(*ns.l) }}",
    "{% if loop.cycle() %}{% endif %}",
    "{% set d = dict %}",
    "{% from [] import dict as d %}",
    "{% set ns.l = d(l=ns.l) %}",
    "{{ self.b() }}",
    "{{ [1] | select(ns.l) | list }}",
];

/// Statements that enclose others, each with its end tag.
///
/// MiniJinja compiles `loop(...)`, `break`, and `continue` to jumps that do not
/// look at what they cross, keeps captures and variables of these statements
/// on stacks, and runs blocks, macros, and call blocks apart from the text
/// around them. The generator closes what it opened, so most of the templates
/// it writes with this table compile.
const STATEMENTS: [(&str, &str); 15] = [
    ("{% block b %}", "{% endblock %}"),
    ("{% for a in range(5000) recursive %}", "{% endfor %}"),
    ("{% for a in [ns.l, [1]] recursive %}", "{% endfor %}"),
    ("{% for a in range(300) %}", "{% endfor %}"),
    ("{% for a in [] %}{% else %}", "{% endfor %}"),
    ("{% if ns.l %}", "{% endif %}"),
    ("{% with a = ns.l %}", "{% endwith %}"),
    ("{% set a %}", "{% endset %}"),
    ("{% filter upper %}", "{% endfilter %}"),
    ("{% autoescape true %}", "{% endautoescape %}"),
    ("{% macro m(x) %}", "{% endmacro %}"),
    ("{% macro n(x) %}", "{% endmacro %}"),
    ("{% call(x) m(ns.l) %}", "{% endcall %}"),
    ("{% call n(a) %}", "{% endcall %}"),
    ("{% block c %}", "{% endblock %}"),
];

/// A construct that can hold itself, written to any depth.
struct Nesting {
    /// Text in front of the outermost level.
    before: &'static str,
    /// Text that opens one level.
    open: &'static str,
    /// Text of the innermost level.
    core: &'static str,
    /// Text that closes one level.
    close: &'static str,
    /// Text after the outermost level.
    after: &'static str,
}

impl Nesting {
    /// Writes `depth` levels; an open construct is cut after its innermost level.
    fn write(&self, depth: usize, closed: bool) -> String {
        let mut text = [self.before, &self.open.repeat(depth), self.core].concat();
        if closed {
            text.push_str(&self.close.repeat(depth));
            text.push_str(self.after);
        }
        text
    }
}

/// Shorthand for the entries of [`NESTINGS`].
const fn nesting(
    before: &'static str,
    open: &'static str,
    core: &'static str,
    close: &'static str,
    after: &'static str,
) -> Nesting {
    Nesting {
        before,
        open,
        core,
        close,
        after,
    }
}

/// Every construct through which MiniJinja's parser, code generator, or destructor recurses.
///
/// The last entries nest values instead of syntax, one level per statement.
/// All of them end with an error or a short text at every depth.
const NESTINGS: &[Nesting] = &[
    nesting("{{ ", "(", "1", ")", " }}"),
    nesting("{{ ", "(1, ", "1", ")", " }}"),
    nesting("{{ ", "[", "1", "]", " }}"),
    nesting("{{ ", "{'k': ", "1", "}", " }}"),
    nesting("{{ ", "dict(k=", "1", ")", " }}"),
    nesting("{{ ", "dict(**", "{}", ")", " }}"),
    nesting("{{ ", "ns.l[", "0", "]", " }}"),
    nesting("{{ ", "ns.l[:", "0", "]", " }}"),
    nesting("{{ ", "1 | default(", "1", ")", " }}"),
    nesting("{{ ", "1 is eq(", "1", ")", " }}"),
    nesting("{{ ", "-", "1", "", " }}"),
    nesting("{{ ", "not ", "1", "", " }}"),
    nesting("{{ ", "1 if ns.l else ", "1", "", " }}"),
    nesting("{{ 1", " + 1", "", "", " }}"),
    nesting("{{ 1", " ~ 1 and 1", "", "", " }}"),
    nesting("{{ 1", " | string", "", "", " }}"),
    nesting("{{ ns", ".l[0]", "", "", " }}"),
    nesting("{{ ns.l", "()", "", "", " }}"),
    nesting("{{ 1", " is not true", "", "", " }}"),
    nesting("", "{% if 1 %}", "x", "{% endif %}", ""),
    nesting("{% if 0 %}", "{% elif 0 %}", "{% endif %}", "", ""),
    nesting("", "{% for a in [1] %}", "x", "{% endfor %}", ""),
    nesting("", "{% with a = 1 %}", "x", "{% endwith %}", ""),
    nesting("", "{% set a %}", "x", "{% endset %}", ""),
    nesting("", "{% filter upper %}", "x", "{% endfilter %}", ""),
    nesting("", "{% macro m() %}", "x", "{% endmacro %}", ""),
    nesting("", "{% call ns.l() %}", "x", "{% endcall %}", ""),
    nesting("{% set ", "(", "a", ",)", " = 1 %}"),
    nesting("{% set x = 1 %}", "{% set x = [x] %}", "{{ x }}", "", ""),
    nesting(
        "{% set x = 1 %}",
        "{% set x = {'k': x} %}",
        "{{ x == x }}",
        "",
        "",
    ),
    nesting(
        "{% set x = [1] %}",
        "{% set x = x[0:] %}",
        "{{ x | tojson }}",
        "",
        "",
    ),
    nesting(
        "{% set x = 1 %}",
        "{% set x = [x] | zip([x]) %}",
        "{{ x | list }}",
        "",
        "",
    ),
];

/// Named message fields an extra key must not shadow.
///
/// Restates `CHAT_MESSAGE_FIELDS` in `src/tokenization.rs` (private there) as
/// an independent oracle: a library that forgot one of them would accept a
/// message the harness expects it to reject.
const MESSAGE_FIELDS: [&str; 6] = [
    "role",
    "content",
    "reasoning_content",
    "tool_calls",
    "name",
    "tool_call_id",
];

/// Template variables `extra_context` must not replace.
///
/// Restates `RESERVED_CHAT_VARIABLES` in `src/tokenization.rs`: the variables
/// `render_chat` itself defines, including every special-token name.
const RESERVED_VARIABLES: [&str; 15] = [
    "messages",
    "tools",
    "documents",
    "add_generation_prompt",
    "add_vision_id",
    "enable_thinking",
    "bos_token",
    "eos_token",
    "unk_token",
    "sep_token",
    "pad_token",
    "cls_token",
    "mask_token",
    "raise_exception",
    "strftime_now",
];

/// Extra message keys: every shadowing name plus two keys that must be accepted.
const EXTRA_MESSAGE_KEYS: [&str; 8] = [
    "custom",
    "thinking",
    MESSAGE_FIELDS[0],
    MESSAGE_FIELDS[1],
    MESSAGE_FIELDS[2],
    MESSAGE_FIELDS[3],
    MESSAGE_FIELDS[4],
    MESSAGE_FIELDS[5],
];

/// `extra_context` names: every reserved variable plus two that must be accepted.
const EXTRA_CONTEXT_KEYS: [&str; 17] = [
    "custom",
    "date_string",
    RESERVED_VARIABLES[0],
    RESERVED_VARIABLES[1],
    RESERVED_VARIABLES[2],
    RESERVED_VARIABLES[3],
    RESERVED_VARIABLES[4],
    RESERVED_VARIABLES[5],
    RESERVED_VARIABLES[6],
    RESERVED_VARIABLES[7],
    RESERVED_VARIABLES[8],
    RESERVED_VARIABLES[9],
    RESERVED_VARIABLES[10],
    RESERVED_VARIABLES[11],
    RESERVED_VARIABLES[12],
    RESERVED_VARIABLES[13],
    RESERVED_VARIABLES[14],
];

/// Prefix of the `default` template when flag bit 7 asks for distinguishable templates.
const DEFAULT_MARKER: &str = "D:";
/// Prefix of the `tool_use` template when flag bit 7 asks for distinguishable templates.
const TOOL_MARKER: &str = "T:";
/// Config template written beside template files, which must replace it.
const CONFIG_DECOY: &str = "the config template must be replaced by template files";

/// Message text fragments; some look like Jinja or contain the continuation marker.
const TEXTS: &[&str] = &[
    "hello world",
    "",
    "  padded  ",
    "{{ not executed }}",
    "{% if %}",
    "CONTINUE_FINAL_MESSAGE_TAG",
    "line\nbreak",
    "é漢🙂",
    "a'b\"c\\d",
    "\u{0}\u{7f}",
];

/// Decodes `count` fragments into a template, mixing table entries, nests, and raw input text.
///
/// Statements of [`STATEMENTS`] that are still open at the end are closed.
fn template(bytes: &mut Bytes<'_>, count: usize) -> String {
    let mut text = String::new();
    let mut open = Vec::new();
    for _ in 0..count {
        let selector = bytes.byte();
        if selector < FIRST_STATEMENT {
            text.push_str(FRAGMENTS[usize::from(selector) % FRAGMENTS.len()]);
        } else if selector < FIRST_NESTING {
            let index = usize::from(selector - FIRST_STATEMENT) % (STATEMENTS.len() + 1);
            if let Some((start, end)) = STATEMENTS.get(index) {
                text.push_str(start);
                open.push(*end);
            } else if let Some(end) = open.pop() {
                text.push_str(end);
            }
        } else if selector < FIRST_RAW {
            let nesting = &NESTINGS[usize::from(selector - FIRST_NESTING)];
            let depth = u16::from_le_bytes([bytes.byte(), bytes.byte()]);
            text.push_str(&nesting.write(usize::from(depth % 2048), depth < 0x8000));
        } else {
            let length = usize::from(selector - FIRST_RAW) + 1;
            text.push_str(&String::from_utf8_lossy(bytes.take(length)));
        }
    }
    text.extend(open.into_iter().rev());
    text
}

/// First fragment selector that opens a statement of [`STATEMENTS`] or closes the innermost one.
const FIRST_STATEMENT: u8 = 160;
/// First fragment selector that writes a nest from [`NESTINGS`].
const FIRST_NESTING: u8 = 192;
/// First fragment selector that copies raw input bytes.
const FIRST_RAW: u8 = FIRST_NESTING + NESTINGS.len() as u8;

/// Decodes message content: text, a block list, or a non-text JSON value.
fn content(bytes: &mut Bytes<'_>) -> Value {
    match bytes.below(5) {
        0 | 1 => Value::String(bytes.pick(TEXTS).to_owned()),
        2 => json!([
            {"type": "image"},
            {"type": "text", "text": bytes.pick(TEXTS)},
        ]),
        3 => json!([{"type": "image"}]),
        _ => bytes.pick(&[
            json!(null),
            json!(7),
            json!({"nested": [1, {"deep": true}]}),
        ]),
    }
}

/// Decodes one message with optional named fields and extra keys.
fn message(bytes: &mut Bytes<'_>) -> ChatMessage {
    let role = bytes.pick(&["system", "user", "assistant", "tool", "custom role"]);
    let mut message = ChatMessage::new(role, content(bytes));
    let fields = bytes.byte();
    if fields & 1 != 0 {
        message = message.with_reasoning_content(bytes.pick(TEXTS));
    }
    if fields & 2 != 0 {
        message = message.with_tool_calls(json!([
            {"type": "function", "function": {"name": "f", "arguments": {"b": 1, "a": [true, null]}}}
        ]));
    }
    if fields & 4 != 0 {
        message = message.with_name(bytes.pick(TEXTS));
    }
    if fields & 8 != 0 {
        message = message.with_tool_call_id("call-1");
    }
    if fields & 16 != 0 {
        // A named field's key must be rejected; `custom` and `thinking` must not.
        let key = bytes.pick(&EXTRA_MESSAGE_KEYS);
        message = message.with_field(key, content(bytes));
    }
    message
}

/// How the fixture stores its templates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Storage {
    /// `"chat_template": "<source>"`.
    String,
    /// `"chat_template": [{"name": "default"|"tool_use", "template": ...}, ...]`.
    NamedList,
    /// `"chat_template": {"default": ..., "tool_use": ...}`.
    Map,
    /// A separate `chat_template.jinja` file (the `default` template).
    JinjaFile,
    /// `chat_template.jinja` plus `additional_chat_templates/tool_use.jinja`,
    /// beside a [`CONFIG_DECOY`] config template that they replace.
    TemplateFiles,
}

impl Storage {
    /// Whether the fixture stores a named `tool_use` template next to `default`.
    fn has_tool_template(self) -> bool {
        matches!(self, Self::NamedList | Self::Map | Self::TemplateFiles)
    }
}

/// One decoded rendering problem.
struct Problem {
    /// How templates are stored.
    storage: Storage,
    /// The `default` template source.
    default_template: String,
    /// A second, `tool_use` template (list, map, and template-file storage only).
    tool_template: String,
    /// Messages to render.
    messages: Vec<ChatMessage>,
    /// Rendering options; the time is always pinned.
    options: ChatTemplateOptions,
}

/// Decodes a problem; see [`exercise`] for the byte layout.
fn decode(bytes: &mut Bytes<'_>) -> Problem {
    let storage = bytes.pick(&[
        Storage::String,
        Storage::NamedList,
        Storage::Map,
        Storage::JinjaFile,
        Storage::TemplateFiles,
    ]);
    let flags = bytes.byte();
    let default_count = bytes.below(24);
    let mut default_template = template(bytes, default_count);
    let tool_count = bytes.below(8) + 1;
    let mut tool_template = template(bytes, tool_count);
    if flags & 128 != 0 {
        default_template.insert_str(0, DEFAULT_MARKER);
        tool_template.insert_str(0, TOOL_MARKER);
    }
    let messages = (0..bytes.below(4)).map(|_| message(bytes)).collect();
    let mut extra_context = BTreeMap::new();
    if flags & 64 != 0 {
        let key = bytes.pick(&EXTRA_CONTEXT_KEYS);
        extra_context.insert(key.to_owned(), json!("26 Jul 2024"));
    }
    let options = ChatTemplateOptions {
        template_name: match bytes.below(5) {
            0 => Some("default".to_owned()),
            1 => Some("tool_use".to_owned()),
            2 => Some("missing".to_owned()),
            _ => None,
        },
        add_generation_prompt: flags & 1 != 0,
        continue_final_message: flags & 2 != 0,
        tools: (flags & 4 != 0).then(|| {
            json!([{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}])
        }),
        documents: (flags & 8 != 0).then(|| {
            bytes.pick(&[
                json!([{"title": "t", "text": "body"}]),
                json!(["not an object"]),
                json!({"title": "t"}),
            ])
        }),
        add_vision_id: flags & 16 != 0,
        enable_thinking: (flags & 32 != 0).then(|| bytes.flag()),
        current_time_unix_seconds: Some(bytes.pick(&[
            0,
            -1,
            1_721_952_000,
            -62_135_596_800,
            253_402_300_799,
            i64::MIN,
            i64::MAX,
        ])),
        extra_context,
    };
    Problem {
        storage,
        default_template,
        tool_template,
        messages,
        options,
    }
}

/// Writes the fixture tokenizer and templates; returns the directory.
fn write_fixture(problem: &Problem) -> tempfile::TempDir {
    let directory = tempfile::tempdir().expect("create isolated tokenizer directory");
    fs::write(directory.path().join("tokenizer.json"), TOKENIZER_JSON).expect("write tokenizer");
    let mut config = json!({
        "unk_token": "<unk>",
        "pad_token": {"content": "<pad>"},
        "bos_token": "<bos>",
        "eos_token": "<eos>",
    });
    let templates = match problem.storage {
        Storage::String => Some(json!(problem.default_template)),
        Storage::NamedList => Some(json!([
            {"name": "default", "template": problem.default_template},
            {"name": "tool_use", "template": problem.tool_template},
        ])),
        Storage::Map => Some(json!({
            "default": problem.default_template,
            "tool_use": problem.tool_template,
        })),
        Storage::JinjaFile => {
            fs::write(
                directory.path().join("chat_template.jinja"),
                &problem.default_template,
            )
            .expect("write template file");
            None
        }
        Storage::TemplateFiles => {
            let additional = directory.path().join("additional_chat_templates");
            fs::create_dir(&additional).expect("create additional template directory");
            fs::write(
                directory.path().join("chat_template.jinja"),
                &problem.default_template,
            )
            .expect("write default template file");
            fs::write(additional.join("tool_use.jinja"), &problem.tool_template)
                .expect("write tool template file");
            Some(json!(CONFIG_DECOY))
        }
    };
    if let Some(templates) = templates {
        config["chat_template"] = templates;
    }
    fs::write(
        directory.path().join("tokenizer_config.json"),
        serde_json::to_vec(&config).expect("serialize tokenizer config"),
    )
    .expect("write tokenizer config");
    directory
}

/// Whether the arguments violate a documented precondition of `render_chat`.
///
/// Such calls must fail regardless of the template; a valid call may still
/// fail because the template itself errs.
fn violates_preconditions(problem: &Problem) -> bool {
    let options = &problem.options;
    let reserved = options
        .extra_context
        .keys()
        .any(|key| RESERVED_VARIABLES.contains(&key.as_str()));
    let shadowed = problem.messages.iter().any(|message| {
        message
            .extra
            .keys()
            .any(|key| MESSAGE_FIELDS.contains(&key.as_str()))
    });
    let missing_template = match options.template_name.as_deref() {
        Some("default") | None => false,
        Some("tool_use") => !problem.storage.has_tool_template(),
        Some(_) => true,
    };
    let bad_documents = options.documents.as_ref().is_some_and(|documents| {
        !documents
            .as_array()
            .is_some_and(|documents| documents.iter().all(Value::is_object))
    });
    problem.messages.is_empty()
        || (options.continue_final_message && options.add_generation_prompt)
        || missing_template
        || shadowed
        || reserved
        || bad_documents
}

/// The template name Hugging Face 5.2 selects when no name is given.
///
/// `get_chat_template` returns `template_dict["tool_use"]` when `tools is not
/// None` and the checkpoint stores named templates including `tool_use`, else
/// `default` (a single unnamed template is the `default` here).
fn hugging_face_selection(problem: &Problem) -> &'static str {
    if problem.storage.has_tool_template() && problem.options.tools.is_some() {
        "tool_use"
    } else {
        "default"
    }
}

/// Whether two render results agree: equal prompts, or errors with equal messages.
fn same_render(left: &transformers::Result<String>, right: &transformers::Result<String>) -> bool {
    match (left, right) {
        (Ok(left), Ok(right)) => left == right,
        (Err(left), Err(right)) => left.to_string() == right.to_string(),
        _ => false,
    }
}

/// Python's universal-newline translation, which Hugging Face applies to template files.
///
/// Restated here as an independent oracle: `\r\n` and a lone `\r` become `\n`.
fn python_text_mode(source: &str) -> String {
    source.replace("\r\n", "\n").replace('\r', "\n")
}

/// The templates Hugging Face 5.2 loads from the fixture, by name.
///
/// Template files replace the config's `chat_template` (here [`CONFIG_DECOY`])
/// and are read with universal newlines; config strings are kept verbatim.
fn expected_templates(problem: &Problem) -> BTreeMap<String, String> {
    let default = problem.default_template.clone();
    let tool_use = problem.tool_template.clone();
    let entries = match problem.storage {
        Storage::String => vec![("default", default)],
        Storage::NamedList | Storage::Map => vec![("default", default), ("tool_use", tool_use)],
        Storage::JinjaFile => vec![("default", python_text_mode(&default))],
        Storage::TemplateFiles => vec![
            ("default", python_text_mode(&default)),
            ("tool_use", python_text_mode(&tool_use)),
        ],
    };
    entries
        .into_iter()
        .map(|(name, source)| (name.to_owned(), source))
        .collect()
}

/// Checks that an unnamed render selects the template Hugging Face selects.
fn check_selection(
    tokenizer: &LocalTokenizer,
    problem: &Problem,
    rendered: &transformers::Result<String>,
) {
    if problem.options.template_name.is_some() {
        return;
    }
    let named = |name: &str| {
        let options = ChatTemplateOptions {
            template_name: Some(name.to_owned()),
            ..problem.options.clone()
        };
        tokenizer.render_chat(&problem.messages, &options)
    };
    let expected = hugging_face_selection(problem);
    assert!(
        same_render(rendered, &named(expected)),
        "an unnamed render did not select `{expected}`"
    );
}

/// Whether any stored template is empty after trimming.
fn whitespace_only(problem: &Problem) -> bool {
    let tool = problem.storage.has_tool_template() && problem.tool_template.trim().is_empty();
    problem.default_template.trim().is_empty() || tool
}

/// Renders one problem and checks every documented property.
fn check(problem: &Problem) {
    let directory = write_fixture(problem);
    let loaded = LocalTokenizer::from_directory(directory.path());
    if whitespace_only(problem) {
        assert!(loaded.is_err(), "a whitespace-only template must not load");
        return;
    }
    let tokenizer = loaded.expect("non-empty templates load");
    assert_eq!(
        tokenizer.metadata().chat_templates,
        expected_templates(problem),
        "loaded templates differ from the stored ones"
    );
    let started = Instant::now();
    let rendered = tokenizer.render_chat(&problem.messages, &problem.options);
    let elapsed = started.elapsed();
    assert!(
        elapsed <= RENDER_TIME_LIMIT,
        "rendering took {elapsed:?}: {:?}",
        problem.default_template
    );
    if violates_preconditions(problem) {
        assert!(rendered.is_err(), "precondition violation was rendered");
    }
    match &rendered {
        Ok(prompt) => assert!(prompt.len() <= OUTPUT_BYTE_LIMIT),
        Err(error) => {
            assert!(matches!(error, Error::Tokenizer(_)), "{error:?}");
            // The renderer catches panics of MiniJinja, which a build that aborts cannot.
            // Under libFuzzer, whose hook aborts, none gets this far.
            assert!(!error.to_string().contains("engine panicked"), "{error}");
        }
    }
    let again = tokenizer.render_chat(&problem.messages, &problem.options);
    assert!(
        same_render(&rendered, &again),
        "rendering is not deterministic: {rendered:?} then {again:?}"
    );
    check_selection(&tokenizer, problem, &rendered);
    let encoded = tokenizer.encode_chat(
        &problem.messages,
        &problem.options,
        &EncodeOptions::default(),
    );
    match rendered {
        Ok(prompt) => {
            // `encode_chat` is rendering plus encoding without added special
            // tokens; a prompt that encodes to no tokens fails in both.
            let direct = tokenizer.encode(
                &prompt,
                &EncodeOptions {
                    add_special_tokens: false,
                    ..EncodeOptions::default()
                },
            );
            match (encoded, direct) {
                (Ok(encoded), Ok(direct)) => assert_eq!(encoded, direct),
                (Err(encoded), Err(direct)) => assert_eq!(encoded.to_string(), direct.to_string()),
                (encoded, direct) => panic!("encode_chat {encoded:?} but encode {direct:?}"),
            }
        }
        Err(_) => assert!(encoded.is_err()),
    }
}

/// Decodes and renders one chat-template problem.
///
/// Byte layout: template storage (one of the five [`Storage`] forms), a flag byte (bit 0 generation prompt, 1
/// continue final message, 2 tools, 3 documents, 4 vision IDs, 5 thinking
/// switch, 6 extra context, 7 `D:`/`T:` template prefixes), the default
/// template's fragment count (0..=23)
/// and fragments, the tool template's count (1..=8) and fragments, up to three
/// messages, then the template name, documents, thinking value, and pinned time.
/// A fragment selector of 160..=191 opens a statement of [`STATEMENTS`], or
/// closes the innermost open one if `selector % 16` is 15; what is still open
/// at the end of the template is closed there.
/// A fragment selector of 192..=223 writes an entry of [`NESTINGS`] with the
/// depth `n % 2048` for the next two bytes `n` (little endian), without its
/// closing text if `n` is at least 32,768. A selector of at least 224 copies
/// the next `selector - 223` raw bytes (lossy UTF-8) into the template instead
/// of a table entry.
pub fn exercise(input: &[u8]) {
    let mut bytes = Bytes::new(input);
    let problem = decode(&mut bytes);
    check_on_small_stack(&problem);
}

/// Runs [`check`] on a thread with [`RENDER_STACK`] bytes of stack.
///
/// A failed check panics here as well. A stack overflow aborts the process,
/// which libFuzzer reports as a crash together with the input.
fn check_on_small_stack(problem: &Problem) {
    let checked = thread::scope(|scope| {
        thread::Builder::new()
            .stack_size(RENDER_STACK)
            .spawn_scoped(scope, || check(problem))
            .expect("start the rendering thread")
            .join()
    });
    if let Err(failure) = checked {
        panic::resume_unwind(failure);
    }
}

#[cfg(test)]
#[path = "chat_templates_tests.rs"]
mod tests;
