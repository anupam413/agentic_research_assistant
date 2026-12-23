import json

import pytest

from ara.schema import Chunk
from ara.structured import AnswerFieldStreamer, answer_from_text, parse_answer, response_format


def test_parse_answer_handles_fences_and_rejects_bad_json():
    ok, err = parse_answer('```json\n{"answer": "hi", "citations": [], "confidence": "high"}\n```')
    assert ok is not None and ok.answer == "hi" and err is None
    assert parse_answer("no json here")[0] is None
    assert parse_answer('{"answer": 3, "confidence": "certain"}')[0] is None


@pytest.mark.parametrize("size", [1, 3, 7, 50])
def test_streamer_extracts_answer_for_any_chunking(size):
    obj = {"answer": 'Line "one"\nTwo \\ three \u00e9 [d#1]', "citations": [{"chunk_id": "d#1", "quote": "x"}],
           "confidence": "high"}
    raw = json.dumps(obj)  # escapes quotes, backslashes, newlines and non-ASCII as \u00e9
    streamer = AnswerFieldStreamer()
    out = "".join(streamer.feed(raw[i: i + size]) for i in range(0, len(raw), size))
    assert out == obj["answer"]


def test_answer_from_text_keeps_only_known_citations():
    retrieved = {"d#1": Chunk(id="d#1", doc_id="d", text="x")}
    ans = answer_from_text("Foo [d#1] bar [zz#2]", retrieved)
    assert [c.chunk_id for c in ans.citations] == ["d#1"] and ans.confidence == "low"


def test_response_format_modes():
    assert response_format("json_schema")["json_schema"]["schema"]["properties"]["answer"]
    assert response_format("json_object") == {"type": "json_object"}
    assert response_format("prompt") is None
