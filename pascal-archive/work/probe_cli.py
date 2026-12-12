"""Generate through the unmodified CLI on a miniature split model."""
import json
from pathlib import Path
import tempfile

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from runtime_mlx.cli import main
from tests.test_qwen4_runtime import _make_mini_qwen4_fixture

torch.set_num_threads(6)
with tempfile.TemporaryDirectory() as directory:
    _, split, _ = _make_mini_qwen4_fixture(Path(directory), v4_layout=True)
    vocab = {f"tok{i}": i for i in range(256)}
    vocab["<unk>"] = vocab.pop("tok255")
    vocab["<eos>"] = vocab.pop("tok248")
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(split / "tokenizer.json"))
    (split / "tokenizer_config.json").write_text(json.dumps({
        "tokenizer_class": "PreTrainedTokenizerFast", "unk_token": "<unk>", "eos_token": "<eos>",
    }))
    raise SystemExit(main([
        "generate", str(split), "--device", "cuda", "--raw",
        "--router-mode", "stock", "--global-kv", "bf16",
        "--max-tokens", "8", "--stats", "-p", "tok10 tok42 tok7 tok2 tok19 tok88",
    ]))
