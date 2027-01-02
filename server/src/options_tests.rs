//! Tests of the command line.

use clap::CommandFactory;

use super::*;
use crate::access::API_KEY_VARIABLE;

/// The definition is consistent, by the parser's own checks.
#[test]
fn the_definition_is_consistent() {
    Options::command().debug_assert();
}

/// Without flags, the server is reachable from this machine only.
#[test]
fn defaults_are_local_and_exact() {
    let options = Options::parse_from(["transformers-server", "model"]);
    assert!(options.address.ip().is_loopback());
    assert_eq!(options.address.port(), 8080);
    assert_eq!(options.dtype.policy(), DTypePolicy::Cast(TensorDType::F32));
    assert_eq!(
        (options.slots, options.spare_rows, options.queue),
        (4, 0, 64)
    );
    assert_eq!(options.max_body, 4_194_304);
    assert_eq!(options.grace_period(), Duration::from_secs(30));
    assert_eq!(
        (options.backend, options.context, options.max_new_tokens),
        (None, None, None)
    );
}

/// Every flag reaches its field.
#[test]
fn flags_reach_their_fields() {
    let options = Options::parse_from([
        "transformers-server",
        "model",
        "--model-name=tiny",
        "--address=[::1]:9",
        "--dtype=bf16",
        "--context=100",
        "--slots=2",
        "--spare-rows=3",
        "--queue=5",
        "--prompt-step=7",
        "--max-new-tokens=11",
        "--max-body=13",
        "--chat-template=chat.jinja",
        "--api-key-file=key",
        "--grace=17",
        "--log=debug",
    ]);
    let expected = Options {
        model: "model".into(),
        model_name: Some("tiny".into()),
        address: "[::1]:9".parse().unwrap(),
        backend: None,
        dtype: Precision::Bf16,
        context: Some(100),
        slots: 2,
        spare_rows: 3,
        queue: 5,
        prompt_step: 7,
        max_new_tokens: Some(11),
        max_body: 13,
        chat_template: Some("chat.jinja".into()),
        api_key_file: Some("key".into()),
        grace: 17,
        log: LogLevel::Debug,
    };
    assert_eq!(options, expected);
    assert_eq!(options.log.filter(), tracing::Level::DEBUG);
}

/// Sizes that are of no use are refused by the name of their flag.
#[test]
fn sizes_have_a_minimum() {
    for (flag, least) in [
        ("--context", 1),
        ("--slots", 1),
        ("--prompt-step", 3),
        ("--max-new-tokens", 1),
        ("--max-body", 1),
    ] {
        let check = |value: usize| {
            let argument = format!("{flag}={value}");
            Options::parse_from(["transformers-server", "model", &argument]).check()
        };
        check(least).unwrap();
        let error = check(least - 1).unwrap_err().to_string();
        assert_eq!(error, format!("{flag} must be at least {least}"));
    }
}

/// A key on the command line would be visible to other users, so there is no such flag.
#[test]
fn keys_cannot_be_given_on_the_command_line() {
    let result = Options::try_parse_from(["transformers-server", "model", "--api-key=x"]);
    assert!(result.is_err());
    let help = Options::command().render_long_help().to_string();
    assert!(help.contains(API_KEY_VARIABLE), "{help}");
}

/// The levels of the log have the names of the logging library.
#[test]
fn log_levels_keep_their_names() {
    for level in LogLevel::value_variants() {
        let name = level.to_possible_value().unwrap();
        let filter = level.filter().to_string();
        assert!(filter.eq_ignore_ascii_case(name.get_name()), "{filter}");
    }
}

/// The precisions are the library's.
#[test]
fn precisions_are_the_librarys() {
    let policies: Vec<DTypePolicy> = Precision::value_variants()
        .iter()
        .map(|precision| precision.policy())
        .collect();
    assert_eq!(
        policies,
        [
            DTypePolicy::Cast(TensorDType::F32),
            DTypePolicy::Cast(TensorDType::F16),
            DTypePolicy::Cast(TensorDType::BF16),
            DTypePolicy::Auto,
        ]
    );
}
