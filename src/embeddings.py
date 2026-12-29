"""Локальный intfloat/multilingual-e5-small, FP32 ONNX на CPU."""

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE = Path(__file__).resolve().parents[1] / ".cache"
REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
BASE = f"https://huggingface.co/intfloat/multilingual-e5-small/resolve/{REVISION}/onnx"
DIGESTS = {
    "model.onnx": "ca456c06b3a9505ddfd9131408916dd79290368331e7d76bb621f1cba6bc8665",
    "tokenizer.json": "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}


def model_file(name):
    path = CACHE / "e5" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    file = path if path.exists() else path.with_suffix(".part")
    if not path.exists():
        print(f"Загрузка {name}...", flush=True)
        subprocess.run(["curl", "-fsSL", "--retry", "3", "-o", str(file), f"{BASE}/{name}"], check=True)
    with file.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != DIGESTS[name]:
            raise ValueError(f"Контрольная сумма {file} не совпадает. Удалите файл и повторите запуск.")
    if file != path:
        file.replace(path)
    return path


class Encoder:
    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(model_file("tokenizer.json"))).compile()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.model = ort.InferenceSession(str(model_file("model.onnx")), opts,
                                          providers=["CPUExecutionProvider"])

    def tokens(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def encode(self, sequences, *, query=False):
        # L6 «RAG и Context Engineering», слайд 55: префиксы E5.
        # https://huggingface.co/intfloat/multilingual-e5-small — masked mean pooling и L2.
        prefix = self.tokens("query:" if query else "passage:")
        bos, pad, eos = map(self.tokenizer.token_to_id, ("<s>", "<pad>", "</s>"))
        batches = []
        for start in range(0, len(sequences), 8):
            rows = [[bos, *prefix, *seq, eos] for seq in sequences[start:start + 8]]
            width = max(map(len, rows))
            if width > 512:
                raise ValueError("Вход E5 превышает 512 токенов с учётом префикса")
            ids = np.full((len(rows), width), pad, dtype=np.int64)
            mask = np.zeros_like(ids)
            for i, row in enumerate(rows):
                ids[i, :len(row)] = row
                mask[i, :len(row)] = 1
            hidden, = self.model.run(None, {"input_ids": ids, "attention_mask": mask,
                                             "token_type_ids": np.zeros_like(ids)})
            weights = mask[:, :, None].astype(np.float32)
            mean = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
            batches.append(mean / np.linalg.norm(mean, axis=1, keepdims=True))
        return np.vstack(batches)
