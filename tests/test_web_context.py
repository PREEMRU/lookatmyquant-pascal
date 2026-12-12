from types import SimpleNamespace

import pytest

from runtime_cuda.server import Engine, RequestError


def test_window_is_per_request_and_bounded():
    engine = Engine.__new__(Engine)
    engine.args = SimpleNamespace(context=2048, max_tokens=512, temp=0, top_p=1)
    engine._render = lambda req, generation: ("text", [], False, "off")
    engine.tokenize = lambda text: list(range(2000))
    assert engine.prepare({"context_length": 8192})["max_tokens"] == 48
    engine.max_chat_context = 8192
    assert engine.prepare({"context_length": 8192})["max_tokens"] == 512
    assert engine.prepare({})["max_tokens"] == 48
    assert engine.prepare({"context_length": 2001})["max_tokens"] == 1
    for invalid in [2000, 8193, True, 2048.5, "512"]:
        with pytest.raises(RequestError):
            engine.prepare({"context_length": invalid})
