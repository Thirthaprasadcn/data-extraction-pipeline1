"""
pipeline/test_tsv_extraction_units.py
-------------------------------------
Tests for the fan-out that governs how many questions can come back, and for
the determinism and truncation handling around it.

Background: the prompt asks for an 800-2000 character explanation and a
500-1200 character memory tip per question, so a fully enriched row costs
roughly 1,000-1,500 output tokens. gpt-4o-mini caps one response at 16,384
tokens, so a single request tops out near a dozen questions and is then cut
off mid-row. Splitting each chapter across mark bands is what makes a
realistic count reachable.

No network: a fake client records the requests it is handed.
"""

from __future__ import annotations

import pytest

from pipeline import tsv_extractor as tx
from pipeline.tsv_extractor import (
    TSV_COLUMNS,
    WARNING_REQUEST_FAILED,
    WARNING_TRUNCATED,
    _extract_units,
    _deduplicate_and_limit,
    _invalid_schema_rows,
    _is_answer_key_stub,
    _merge_tsv,
    _repair_model_tsv,
    filter_answer_key_stub_rows,
    normalize_mark_columns,
    _resolve_chapter_name,
    _resolve_keys,
    parse_tsv,
)

HEADER = "\t".join(TSV_COLUMNS)


def _row(text: str) -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values["question_text_en"] = text
    values["marks"] = "1"
    # Options are populated so these rows count as complete; the missing-options
    # check has its own tests in test_tsv_options.py.
    values["options"] = '{"A":"first","B":"second","C":"third","D":"fourth"}'
    return "\t".join(values[c] for c in TSV_COLUMNS)


class FakeClient:
    """Records every request and returns one row per call."""

    def __init__(self, truncate_on=(), fail_on=()):
        self.requests = []
        self._truncate_on = truncate_on
        self._fail_on = fail_on
        self.chat = self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        prompt = kwargs["messages"][-1]["content"]
        for marker in self._fail_on:
            if marker in prompt:
                raise RuntimeError(f"simulated failure for {marker}")
        truncated = any(m in prompt for m in self._truncate_on)
        return _FakeStream(f"{HEADER}\n{_row('Q' + str(len(self.requests)))}", truncated)


class _FakeChoice:
    def __init__(self, content, finish_reason):
        self.delta = type("D", (), {"content": content})()
        self.finish_reason = finish_reason


class _FakeChunk:
    def __init__(self, content, finish_reason=None):
        self.choices = [_FakeChoice(content, finish_reason)]


class _FakeStream:
    def __init__(self, text, truncated):
        self._text = text
        self._truncated = truncated

    def __iter__(self):
        yield _FakeChunk(self._text)
        yield _FakeChunk(None, "length" if self._truncated else "stop")


def _run(client, units, selection="All Questions", **kw):
    return _extract_units(
        client, units, "10", "Science", selection,
        "gpt-4o-mini", 16000, "auto", "KARNATAKA_STATE", kw.pop("concurrency", 5),
    )


# ---------------------------------------------------------------------------
# Fan-out — the reason the question count was capped
# ---------------------------------------------------------------------------


def test_all_questions_fans_out_one_request_per_mark_band():
    """Five bands means five times the output-token budget for one chapter."""
    client = FakeClient()
    out = _run(client, [("Chemical Reactions", "text")])
    assert out.requests_made == 5
    assert len(client.requests) == 5


def test_each_band_request_restricts_itself_to_that_band():
    client = FakeClient()
    _run(client, [("Ch1", "text")])
    prompts = [r["messages"][-1]["content"] for r in client.requests]
    for band in ("1 Mark", "2 Mark", "3 Mark", "4 Mark", "5 Mark"):
        assert any(f"ONLY the {band} questions" in p for p in prompts)


def test_single_band_selection_makes_one_request():
    client = FakeClient()
    out = _run(client, [("Ch1", "text")], selection="Only 1 Mark")
    assert out.requests_made == 1


def test_multiple_chapters_multiply_by_bands():
    """A 3-chapter PDF with 5 bands is 15 independent requests."""
    client = FakeClient()
    out = _run(client, [("A", "t"), ("B", "t"), ("C", "t")])
    assert out.requests_made == 15
    assert out.chapters == 3


def test_section_mode_sends_one_all_questions_request_per_section():
    clients = [FakeClient() for _ in range(5)]
    out = _extract_units(
        clients,
        [(f"Pages {i * 2 + 1}-{i * 2 + 2}", "text") for i in range(5)],
        "10", "Science", "All Questions", "gpt-4o-mini", 16000,
        "auto", "KARNATAKA_STATE", 5, 0, 0, False,
    )
    assert out.requests_made == 5
    assert [len(client.requests) for client in clients] == [1, 1, 1, 1, 1]
    assert all("FOR THIS REQUEST: extract ONLY" not in client.requests[0]["messages"][-1]["content"] for client in clients)


def test_rows_from_every_request_survive_the_merge():
    client = FakeClient()
    out = _run(client, [("Ch1", "text")])
    rows = parse_tsv(out.tsv)
    assert len(rows) - 1 == 5  # one row per band request, minus the header


def test_duplicate_questions_are_removed_and_output_is_capped():
    source = "\n".join([HEADER, _row("Same question"), _row(" same   question "), _row("Other")])
    rows = parse_tsv(_deduplicate_and_limit(source, 1))
    assert len(rows) == 2
    assert "Same question" in rows[1]


def test_ragged_rows_are_never_merged_into_shifted_columns():
    valid = _row("Valid")
    cells = valid.split("\t")
    # Drop the leading columns so marks/type land in the wrong slots.
    shifted = "\t".join(cells[3:])
    assert _invalid_schema_rows(f"{HEADER}\n{shifted}") == 1
    merged = parse_tsv(_merge_tsv([f"{HEADER}\n{shifted}\n{valid}"]))
    assert len(merged) == 2
    assert len(merged[1]) == len(TSV_COLUMNS)
    assert merged[1][TSV_COLUMNS.index("question_text_en")] == "Valid"


def test_missing_trailing_enrichment_columns_are_padded():
    """A 14-column row that stops at easy_explanation should still be kept."""
    cells = [""] * len(TSV_COLUMNS)
    cells[TSV_COLUMNS.index("question_text_en")] = "What is 2+2?"
    cells[TSV_COLUMNS.index("marks")] = "1"
    cells[TSV_COLUMNS.index("question_type")] = "MCQ"
    cells[TSV_COLUMNS.index("easy_explanation")] = "Add the numbers."
    truncated = "\t".join(cells[:14])
    repaired_text = _repair_model_tsv(f"{HEADER}\n{truncated}")
    repaired = parse_tsv(repaired_text)
    assert len(repaired) == 2
    assert len(repaired[1]) == len(TSV_COLUMNS)
    assert repaired[1][TSV_COLUMNS.index("question_text_en")] == "What is 2+2?"
    assert _invalid_schema_rows(repaired_text) == 0
    merged = parse_tsv(_merge_tsv([f"{HEADER}\n{truncated}"]))
    assert len(merged) == 2
    assert len(merged[1]) == len(TSV_COLUMNS)


def test_unquoted_wrapped_explanation_is_joined_into_one_row():
    cells = [""] * len(TSV_COLUMNS)
    cells[TSV_COLUMNS.index("question_text_en")] = "What is 2+2?"
    cells[TSV_COLUMNS.index("marks")] = "1"
    cells[TSV_COLUMNS.index("easy_explanation")] = "Step A starts here"
    wrapped = HEADER + "\n" + "\t".join(cells) + "\nand the explanation continues without quotes."
    repaired = parse_tsv(_repair_model_tsv(wrapped))
    assert len(repaired) == 2
    joined = "\t".join(repaired[1])
    assert "Step A starts here" in joined
    assert "continues without quotes" in joined
    assert _invalid_schema_rows(_repair_model_tsv(wrapped)) == 0


def test_unquoted_mid_row_wrap_is_rejoined_before_remaining_columns():
    """A newline inside easy_explanation must not become hundreds of 1-column rows."""
    expl_idx = TSV_COLUMNS.index("easy_explanation")
    prefix = [""] * expl_idx
    prefix[TSV_COLUMNS.index("question_text_en")] = "Prove the theorem."
    prefix[TSV_COLUMNS.index("marks")] = "2"
    prefix[TSV_COLUMNS.index("question_type")] = "SA"
    prefix.append("Step A starts here")
    suffix = [""] * (len(TSV_COLUMNS) - expl_idx - 1)
    suffix[-1] = "final answer"
    wrapped = (
        HEADER + "\n"
        + "\t".join(prefix)
        + "\nand the explanation continues without quotes.\n"
        + "still the same explanation cell.\n"
        + "\t".join(suffix)
    )
    repaired_text = _repair_model_tsv(wrapped)
    repaired = parse_tsv(repaired_text)
    assert len(repaired) == 2
    assert len(repaired[1]) == len(TSV_COLUMNS)
    explanation = repaired[1][expl_idx]
    assert "Step A starts here" in explanation
    assert "continues without quotes" in explanation
    assert "still the same explanation cell" in explanation
    assert repaired[1][-1] == "final answer"
    assert _invalid_schema_rows(repaired_text) == 0


def test_mark_type_and_option_columns_are_normalized():
    values = {c: "" for c in TSV_COLUMNS}
    values.update({
        "question_type": "MCQ", "marks": "3 Mark", "question_text_en": "Explain",
        "options": '{"A":"right","B":"wrong"}', "correct_answer": "A",
    })
    raw = HEADER + "\n" + "\t".join(values[c] for c in TSV_COLUMNS)
    row = dict(zip(TSV_COLUMNS, parse_tsv(normalize_mark_columns(raw))[1]))
    assert row["marks"] == "3"
    assert row["question_type"] == "LA"
    assert row["options"] == ""
    assert row["two_to_five_options"]
    assert row["correct_answer"] == "A"
    assert row["two_to_five_correct_answer"] == "A"


def test_short_answer_text_is_copied_into_correct_answer():
    """2-5 mark answers must remain visible in correct_answer, not only col 17."""
    values = {c: "" for c in TSV_COLUMNS}
    values.update({
        "question_type": "SA", "marks": "2", "question_text_en": "Define osmosis.",
        "two_to_five_correct_answer": "Movement of water across a semipermeable membrane.",
    })
    raw = HEADER + "\n" + "\t".join(values[c] for c in TSV_COLUMNS)
    row = dict(zip(TSV_COLUMNS, parse_tsv(normalize_mark_columns(raw))[1]))
    answer = "Movement of water across a semipermeable membrane."
    assert row["correct_answer"] == answer
    assert row["two_to_five_correct_answer"] == answer


def test_short_answer_in_correct_answer_is_copied_without_options():
    values = {c: "" for c in TSV_COLUMNS}
    values.update({
        "question_type": "LA", "marks": "3", "question_text_en": "Explain.",
        "correct_answer": "Because chlorophyll absorbs light.",
    })
    raw = HEADER + "\n" + "\t".join(values[c] for c in TSV_COLUMNS)
    row = dict(zip(TSV_COLUMNS, parse_tsv(normalize_mark_columns(raw))[1]))
    assert row["correct_answer"] == "Because chlorophyll absorbs light."
    assert row["two_to_five_correct_answer"] == "Because chlorophyll absorbs light."
    assert row["options"] == ""


def test_merge_does_not_blank_non_mcq_answers():
    values = {c: "" for c in TSV_COLUMNS}
    values.update({
        "question_type": "SA", "marks": "2", "question_text_en": "What is soil?",
        "correct_answer": "The upper layer of earth in which plants grow.",
        "difficulty": "Easy", "cognitive_level": "Remembering",
    })
    raw = HEADER + "\n" + "\t".join(values[c] for c in TSV_COLUMNS)
    row = dict(zip(TSV_COLUMNS, parse_tsv(_merge_tsv([raw]))[1]))
    assert row["correct_answer"] == "The upper layer of earth in which plants grow."
    assert row["two_to_five_correct_answer"] == "The upper layer of earth in which plants grow."


# ---------------------------------------------------------------------------
# Multi-key round-robin
# ---------------------------------------------------------------------------


def test_multiple_clients_round_robin_across_tasks():
    """Configuring several keys must spread requests across all of them.

    3 chapters x 5 bands = 15 tasks over 3 clients. The band-pinning logic
    maps each band index to a client (band_index % num_clients), so with
    3 clients: bands 0,3 → client 0; bands 1,4 → client 1; band 2 → client 2.
    Per chapter that's [2, 2, 1] requests, so 3 chapters gives [6, 6, 3].
    """
    clients = [FakeClient(), FakeClient(), FakeClient()]
    out = _run(clients, [("A", "t"), ("B", "t"), ("C", "t")])
    assert out.requests_made == 15
    counts = [len(c.requests) for c in clients]
    assert sum(counts) == 15
    # All clients must receive at least some requests (no idle keys)
    assert all(count >= 3 for count in counts)


def test_five_clients_are_pinned_to_matching_mark_bands_across_chunks():
    clients = [FakeClient() for _ in range(5)]
    _run(clients, [("A", "t"), ("B", "t")])
    for mark, client in enumerate(clients, start=1):
        assert len(client.requests) == 2
        assert all(
            f"ONLY the {mark} Mark" in request["messages"][-1]["content"]
            for request in client.requests
        )


def test_a_single_client_need_not_be_wrapped_in_a_list():
    """Back-compat: the original one-client call shape must keep working."""
    client = FakeClient()
    out = _run(client, [("Ch1", "text")])
    assert out.requests_made == 5
    assert len(client.requests) == 5


def test_failed_key_fails_over_without_dropping_bulk_task():
    """A dead key must not make its assigned section disappear from a bulk run."""
    dead = FakeClient(fail_on=("KARNATAKA",))
    healthy = FakeClient()
    out = _extract_units(
        [dead, healthy], [("Pages 1-2", "text"), ("Pages 3-4", "text")],
        "10", "Science", "All Questions", "gpt-4o-mini", 16000,
        "auto", "KARNATAKA_STATE", 2, 0, 0, False,
    )

    assert out.requests_made == 2
    assert len(parse_tsv(out.tsv)) - 1 == 2
    assert not any(w.kind == WARNING_REQUEST_FAILED for w in out.warnings)
    assert dead.requests
    assert len(healthy.requests) == 2


def test_task_warns_only_after_every_key_fails():
    clients = [FakeClient(fail_on=("Pages 1-2",)), FakeClient(fail_on=("Pages 1-2",))]
    out = _extract_units(
        clients, [("Pages 1-2", "bad"), ("Pages 3-4", "good")],
        "10", "Science", "All Questions", "gpt-4o-mini", 16000,
        "auto", "KARNATAKA_STATE", 2, 0, 0, False,
    )

    assert len(parse_tsv(out.tsv)) - 1 == 1
    assert any(w.kind == WARNING_REQUEST_FAILED for w in out.warnings)


# ---------------------------------------------------------------------------
# Determinism
# ---------------------------------------------------------------------------


def test_requests_pin_temperature_and_seed():
    """Default temperature 1.0 was why the same PDF gave 7 then 10 questions."""
    client = FakeClient()
    _run(client, [("Ch1", "text")])
    for request in client.requests:
        assert request["temperature"] == 0.0
        assert request["seed"] == tx._SEED


def test_falls_back_when_a_model_rejects_temperature():
    """Determinism is a nice-to-have; it must not break extraction outright."""
    import httpx
    import openai

    calls = {"n": 0}
    response = httpx.Response(
        400, request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    )

    class PickyClient(FakeClient):
        def create(self, **kwargs):
            calls["n"] += 1
            if "temperature" in kwargs:
                raise openai.BadRequestError("unsupported", response=response, body=None)
            return super().create(**kwargs)

    client = PickyClient()
    out = _run(client, [("Ch1", "text")], selection="Only 1 Mark")
    assert out.tsv                      # still produced output
    assert calls["n"] == 2              # rejected once, retried without it


# ---------------------------------------------------------------------------
# Truncation — must never pass as a complete result
# ---------------------------------------------------------------------------


def test_persistent_truncation_is_reported_after_continuations_run_out():
    """A band that never finishes must say so rather than look complete.

    Match the band directive, not the bare mark value — the prompt's ordering
    rule lists every mark band, so "3 Mark" alone appears in all five prompts.
    """
    client = FakeClient(truncate_on=("ONLY the 3 Mark",))
    out = _run(client, [("Ch1", "text")])
    truncation_warnings = [w for w in out.warnings if w.kind == WARNING_TRUNCATED]
    assert len(truncation_warnings) == 1
    assert "3 Mark" in truncation_warnings[0].message


def test_clean_run_reports_no_warnings():
    out = _run(FakeClient(), [("Ch1", "text")])
    assert out.warnings == []


def test_partial_failure_keeps_the_rest_and_warns():
    client = FakeClient(fail_on=("ONLY the 2 Mark",))
    out = _run(client, [("Ch1", "text")])
    assert parse_tsv(out.tsv)[1:]                       # other bands survived
    assert any("missing from the output" in w.message for w in out.warnings)
    assert any(w.kind == WARNING_REQUEST_FAILED for w in out.warnings)


def test_total_failure_raises():
    client = FakeClient(fail_on=("KARNATAKA",))  # matches every prompt
    with pytest.raises(RuntimeError, match="Extraction failed"):
        _run(client, [("Ch1", "text")])


# ---------------------------------------------------------------------------
# Key resolution — single key vs. multi-key pool
# ---------------------------------------------------------------------------


def test_resolve_keys_prefers_the_list_over_the_single_key():
    assert _resolve_keys("sk-single", ["sk-1", "sk-2"]) == ["sk-1", "sk-2"]


def test_resolve_keys_falls_back_to_the_single_key():
    assert _resolve_keys("sk-single", None) == ["sk-single"]
    assert _resolve_keys("sk-single", []) == ["sk-single"]


def test_resolve_keys_drops_blank_entries():
    assert _resolve_keys("", ["sk-1", "  ", "", "sk-2"]) == ["sk-1", "sk-2"]


def test_resolve_keys_raises_when_nothing_is_configured():
    with pytest.raises(RuntimeError, match="API key is required"):
        _resolve_keys("", None)


# ---------------------------------------------------------------------------
# Chapter naming
# ---------------------------------------------------------------------------


def test_user_chapter_name_wins_for_a_single_chapter():
    """A one-chapter upload should not be labelled "Part 1"."""
    assert _resolve_chapter_name("Part 1", "Chemical Reactions", 1) == "Chemical Reactions"


def test_detected_chapter_names_win_when_there_are_many():
    assert _resolve_chapter_name("Chapter 3 Metals", "Ignored", 12) == "Chapter 3 Metals"


def test_generic_window_names_are_qualified_by_the_user_name():
    assert _resolve_chapter_name("Part 2", "Science Book", 4) == "Science Book (Part 2)"


def test_missing_user_name_falls_back_to_detected():
    assert _resolve_chapter_name("Part 1", "", 1) == "Part 1"


def test_unit_column_carries_the_resolved_chapter_name():
    client = FakeClient()
    out = _run(client, [("Chemical Reactions", "text")])
    rows = parse_tsv(out.tsv)
    cols = [c.strip() for c in rows[0]]
    unit_at = cols.index("unit")
    assert all(r[unit_at] == "Chemical Reactions" for r in rows[1:])


def test_short_complete_response_asks_for_remaining_questions():
    """A clean 1-row response is not treated as the full chapter."""
    client = FakeClient()
    out = _extract_units(
        client, [("Ch1", "a long chapter of questions")],
        "10", "Science", "Only 1 Mark", "gpt-4o-mini", 16000,
        "auto", "KARNATAKA_STATE", 1, 20, 80, True,
    )
    assert len(client.requests) > 1
    assert any(
        "MORE QUESTIONS REQUIRED" in request["messages"][-1]["content"]
        for request in client.requests
    )
    assert len(parse_tsv(out.tsv)) - 1 > 1


def _descriptive_row(question: str, answer: str = "") -> str:
    values = {c: "" for c in TSV_COLUMNS}
    values.update({
        "question_text_en": question,
        "marks": "3",
        "question_type": "LA",
        "difficulty": "Medium",
        "cognitive_level": "Understanding",
        "correct_answer": answer,
        "two_to_five_correct_answer": answer,
    })
    return "\t".join(values[c] for c in TSV_COLUMNS)


class AnswerFillClient:
    """First response omits the 3-mark answer; the fill request supplies it."""

    def __init__(self):
        self.requests = []
        self.chat = self

    @property
    def completions(self):
        return self

    def create(self, **kwargs):
        self.requests.append(kwargs)
        prompt = kwargs["messages"][-1]["content"]
        question = "Explain photosynthesis."
        if "ANSWER FILL REQUIRED" in prompt:
            body = _descriptive_row(question, "Plants make food using sunlight.")
        else:
            body = _descriptive_row(question, "")
        return _FakeStream(f"{HEADER}\n{body}", False)


def test_missing_long_answers_are_filled_on_a_follow_up_request():
    client = AnswerFillClient()
    out = _extract_units(
        client, [("Ch1", "text about plants")],
        "10", "Science", "All Questions", "gpt-4o-mini", 16000,
        "auto", "KARNATAKA_STATE", 1, 0, 0, False,
    )
    assert len(client.requests) == 2
    assert any("ANSWER FILL REQUIRED" in r["messages"][-1]["content"] for r in client.requests)
    row = dict(zip(TSV_COLUMNS, parse_tsv(out.tsv)[1]))
    assert row["correct_answer"] == "Plants make food using sunlight."
    assert row["two_to_five_correct_answer"] == "Plants make food using sunlight."


def test_answer_key_lines_are_not_treated_as_questions():
    assert _is_answer_key_stub("19. False")
    assert _is_answer_key_stub("20. a) (-2)")
    assert _is_answer_key_stub("21. True")
    assert _is_answer_key_stub("28. ∞")
    assert _is_answer_key_stub("19. Positiv")
    assert _is_answer_key_stub("27. -101, -102,")
    assert not _is_answer_key_stub("State whether integers are closed under addition.")
    assert not _is_answer_key_stub("1. What is an integer?")
    assert not _is_answer_key_stub("Define osmosis.")
    assert not _is_answer_key_stub("1. ಧನಾತ್ಮಕ ಸಂಖ್ಯೆ ಎಂದರೇನು?")
    assert not _is_answer_key_stub("2. ವ್ಯಾಖ್ಯಾನಿಸಿ")
    assert _is_answer_key_stub("19. ಸತ್ಯ")
    assert _is_answer_key_stub("21. ಸುಳ್ಳು")


def test_answer_key_stub_rows_are_dropped_from_tsv():
    tsv = f"{HEADER}\n{_row('21. False')}\n{_row('What is an integer?')}"
    output, rejected = filter_answer_key_stub_rows(tsv)
    assert rejected == 1
    questions = [r[TSV_COLUMNS.index("question_text_en")] for r in parse_tsv(output)[1:]]
    assert questions == ["What is an integer?"]


def test_merge_drops_answer_key_stub_rows():
    tsv = f"{HEADER}\n{_row('20. a) (-2)')}\n{_row('Write two negative integers.')}"
    merged = _merge_tsv([tsv])
    questions = [r[TSV_COLUMNS.index("question_text_en")] for r in parse_tsv(merged)[1:]]
    assert questions == ["Write two negative integers."]
