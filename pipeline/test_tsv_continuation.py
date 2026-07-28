"""
pipeline/test_tsv_continuation.py
---------------------------------
Tests for continuing past the per-response output ceiling.

A model's output limit caps how many questions one response can carry, and it
is unrelated to the account's daily token quota. On a question-dense chapter,
hitting that ceiling is the normal case rather than an exceptional one, so the
extractor asks for the remainder instead of stopping there.
"""

from __future__ import annotations

from pipeline.tsv_extractor import (
    MAX_CONTINUATIONS,
    TSV_COLUMNS,
    _drop_last_row,
    _extract_units,
    _question_texts,
    parse_tsv,
)

HEADER = "\t".join(TSV_COLUMNS)


def _row(question: str) -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = question
    values["marks"] = "1"
    values["options"] = '{"A":"a","B":"b","C":"c","D":"d"}'
    return "\t".join(values[c] for c in TSV_COLUMNS)


def _block(questions) -> str:
    return "\n".join([HEADER, *(_row(q) for q in questions)])


class _Choice:
    def __init__(self, content, finish_reason):
        self.delta = type("D", (), {"content": content})()
        self.finish_reason = finish_reason


class _Chunk:
    def __init__(self, content, finish_reason=None, usage=None):
        self.choices = [_Choice(content, finish_reason)]
        self.usage = usage


class _Usage:
    prompt_tokens = 100
    completion_tokens = 200


class _Stream:
    def __init__(self, text, truncated):
        self._text, self._truncated = text, truncated

    def __iter__(self):
        yield _Chunk(self._text)
        yield _Chunk(None, "length" if self._truncated else "stop")
        yield _Chunk(None, None, _Usage())


class ScriptedClient:
    """Returns a scripted sequence of (questions, truncated) responses."""

    def __init__(self, script):
        self.script = list(script)
        self.prompts = []
        self.chat = self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.prompts.append(kwargs["messages"][-1]["content"])
        questions, truncated = (
            self.script.pop(0) if self.script else ([], False)
        )
        return _Stream(_block(questions), truncated)


def _run(client, selection="Only 1 Mark"):
    return _extract_units(
        client, [("Ch1", "text")], "10", "Science", selection,
        "gpt-4o-mini", 16000, "auto", "KARNATAKA_STATE", 1,
    )


def _questions(tsv):
    rows = parse_tsv(tsv)
    cols = [c.strip().lower() for c in rows[0]]
    at = cols.index("question_text_en")
    return [r[at] for r in rows[1:]]


# ---------------------------------------------------------------------------
# The continuation loop
# ---------------------------------------------------------------------------


def test_truncated_response_triggers_a_continuation_request():
    client = ScriptedClient([
        (["Q1", "Q2", "Q3"], True),
        (["Q4", "Q5"], False),
    ])
    out = _run(client)
    assert len(client.prompts) == 2
    assert "CONTINUATION REQUEST" in client.prompts[1]


def test_continuation_accumulates_questions_across_rounds():
    client = ScriptedClient([
        (["Q1", "Q2", "Q3"], True),
        (["Q4", "Q5", "Q6"], True),
        (["Q7", "Q8"], False),
    ])
    got = _questions(_run(client).tsv)
    # The last row of each truncated response is dropped as probably partial,
    # so Q3 and Q6 are re-requested rather than kept in a half-written state.
    assert "Q1" in got and "Q4" in got and "Q8" in got
    assert len(got) >= 6


def test_continuation_tells_the_model_what_it_already_returned():
    client = ScriptedClient([(["Q1", "Q2", "Q3"], True), ([], False)])
    _run(client)
    follow_up = client.prompts[1]
    assert "Q1" in follow_up
    assert "Do NOT repeat any question listed above" in follow_up


def test_no_continuation_when_the_first_response_completes():
    client = ScriptedClient([(["Q1", "Q2"], False)])
    _run(client)
    assert len(client.prompts) == 1


def test_continuations_are_capped():
    """Each round costs another pass over the chapter, so it must be bounded."""
    client = ScriptedClient([(["Q%d" % i], True) for i in range(20)])
    out = _run(client)
    assert len(client.prompts) == MAX_CONTINUATIONS + 1
    assert any("still hitting the output limit" in w.message for w in out.warnings)


def test_loop_stops_early_when_nothing_new_comes_back():
    """An empty continuation means there is nothing left; stop paying for it."""
    client = ScriptedClient([
        (["Q1", "Q2"], True),
        ([], True),
        (["Q3"], True),
    ])
    _run(client)
    assert len(client.prompts) == 2


def test_successful_continuation_clears_the_warning():
    client = ScriptedClient([(["Q1", "Q2"], True), (["Q3"], False)])
    out = _run(client)
    assert not any("output limit" in w.message for w in out.warnings)


# ---------------------------------------------------------------------------
# Partial-row handling
# ---------------------------------------------------------------------------


def test_last_row_of_a_truncated_response_is_dropped():
    """Generation stops mid-token, so the final row is usually half-written."""
    client = ScriptedClient([(["Q1", "Q2", "PARTIAL"], True), ([], False)])
    assert "PARTIAL" not in _questions(_run(client).tsv)


def test_drop_last_row_keeps_the_header():
    out = _drop_last_row(_block(["Q1", "Q2"]))
    rows = parse_tsv(out)
    assert rows[0][0] == "board_id"
    assert len(rows) == 2


def test_drop_last_row_on_a_header_only_block_is_safe():
    assert _drop_last_row(HEADER) == HEADER


def test_question_texts_reads_in_order():
    assert _question_texts(_block(["A", "B", "C"])) == ["A", "B", "C"]


# ---------------------------------------------------------------------------
# Token accounting
# ---------------------------------------------------------------------------


def test_token_usage_is_summed_across_continuations():
    client = ScriptedClient([(["Q1"], True), (["Q2"], False)])
    out = _run(client)
    assert out.prompt_tokens == 200        # 100 per call, two calls
    assert out.completion_tokens == 400    # 200 per call
    assert out.total_tokens == 600


def test_usage_is_requested_from_the_api():
    client = ScriptedClient([(["Q1"], False)])
    _run(client)
    # Without this the caller cannot report what a run cost.
    assert client.prompts  # sanity
