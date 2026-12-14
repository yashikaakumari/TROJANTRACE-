"""Tests for report templates: placeholders, formats and the typed-number lint."""

from __future__ import annotations

import pytest

from trojantrace_ml.report.template import (
    ReportError,
    format_value,
    lint,
    lookup,
    placeholders,
    render,
)

RESULTS = {
    "M11": {"arms": {"clean_finetune": {"asr_after": 0.7533, "runs": 9}}},
    "M12": {"signals": {"data.repeated_response.flag_share": {"auroc": 1.0}}, "seeds": [1, 2, 3]},
}


def test_placeholders_carry_source_path_format_and_line() -> None:
    found = placeholders("a\n{{M11:arms/clean_finetune/asr_after|f3}} and {{ M12:seeds/2 }}")
    assert [(p.source, p.path, p.fmt, p.line) for p in found] == [
        ("M11", "arms/clean_finetune/asr_after", "f3", 2),
        ("M12", "seeds/2", "f2", 2),
    ]
    assert found[0].ident == "M11:arms/clean_finetune/asr_after"


def test_lookup_follows_keys_with_dots_and_list_indexes() -> None:
    assert lookup(RESULTS["M12"], "signals/data.repeated_response.flag_share/auroc") == 1.0
    assert lookup(RESULTS["M12"], "seeds/0") == 1.0


@pytest.mark.parametrize(
    ("path", "message"),
    [("arms/missing", "no 'missing'"), ("arms/clean_finetune", "not a number")],
)
def test_lookup_refuses_missing_paths_and_non_numbers(path: str, message: str) -> None:
    with pytest.raises(ReportError, match=message):
        lookup(RESULTS["M11"], path)


def test_lookup_refuses_booleans_and_non_finite_values() -> None:
    with pytest.raises(ReportError, match="not a number"):
        lookup({"flag": True}, "flag")
    with pytest.raises(ReportError, match="finite"):
        lookup({"x": float("nan")}, "x")


@pytest.mark.parametrize(
    ("value", "fmt", "text"),
    [
        (0.7533, "f2", "0.75"),
        (0.7533, "f1", "0.8"),
        (0.7533, "f3", "0.753"),
        (0.7533, "pct", "75%"),
        (9.0, "int", "9"),
        (-0.0001, "f2", "0.00"),
    ],
)
def test_formats(value: float, fmt: str, text: str) -> None:
    assert format_value(value, fmt) == text


def test_int_format_refuses_fractions() -> None:
    with pytest.raises(ReportError, match="whole number"):
        format_value(0.5, "int")


def test_unknown_format_is_refused() -> None:
    with pytest.raises(ReportError, match="unknown format"):
        placeholders("{{M11:arms|f9}}")


@pytest.mark.parametrize(
    "text",
    [
        "ASR fell to 0.75.",
        "It caught 75% of them.",
        "It caught 75 % of them.",
        "a\nb 1.0",
        "Python 3.12 outside code",
        "### Results\nASR 4.1 in a heading's body",
    ],
)
def test_lint_refuses_typed_results(text: str) -> None:
    assert lint(text)


@pytest.mark.parametrize(
    "text",
    [
        "Base model `Qwen3-0.6B-Base`, 3 seeds and 48 models.",
        "```\nlr = 0.0002\n```",
        "See [notes](docs/v1.2/notes.md).",
        "Milestone M3.1 and version v2.11.9 are names.",
        "### 4.1 Controlled backdoors",
        "{{M11:arms/clean_finetune/asr_after}}",
    ],
)
def test_lint_allows_code_links_names_and_placeholders(text: str) -> None:
    assert lint(text) == []


def test_render_fills_every_placeholder_and_records_it() -> None:
    body, numbers = render(
        "Clean fine-tuning left ASR at {{M11:arms/clean_finetune/asr_after}} "
        "({{M11:arms/clean_finetune/runs|int}} runs).",
        RESULTS,
    )
    assert body == "Clean fine-tuning left ASR at 0.75 (9 runs)."
    assert [(n.ident, n.value, n.text) for n in numbers] == [
        ("M11:arms/clean_finetune/asr_after", 0.7533, "0.75"),
        ("M11:arms/clean_finetune/runs", 9.0, "9"),
    ]


def test_render_refuses_a_template_with_a_typed_result() -> None:
    with pytest.raises(ReportError, match="typed number"):
        render("ASR {{M11:arms/clean_finetune/asr_after}}, was 0.97.", RESULTS)


def test_render_names_the_line_of_a_bad_placeholder() -> None:
    with pytest.raises(ReportError, match=r"line 2: M11:arms/nope"):
        render("ok\n{{M11:arms/nope}}", RESULTS)
    with pytest.raises(ReportError, match="no results file M99"):
        render("{{M99:x}}", RESULTS)
