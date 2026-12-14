"""SQL skeleton retrieval with Qwen3 embeddings and FAISS."""
from contextlib import closing, nullcontext
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
import sqlite3
from time import perf_counter
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from sqlglot import exp, parse_one


DEFAULT_CACHE = Path(".cache/sql-embedding/vectors.sqlite3")
ENCODER_VERSION = 1


def skeleton_text(sql):
    tree = parse_one(sql, read="sqlite")
    for table in tree.find_all(exp.Table):
        table.set("this", exp.to_identifier("TABLE"))
        table.set("db", None)
        table.set("catalog", None)
    for column in tree.find_all(exp.Column):
        if not column.is_star:
            column.set("this", exp.to_identifier("COLUMN"))
        column.set("table", None)
        column.set("db", None)
        column.set("catalog", None)
    for literal in list(tree.find_all(exp.Literal)):
        literal.replace(exp.to_identifier("VALUE"))
    for alias in tree.find_all(exp.Alias):
        alias.set("alias", exp.to_identifier("ALIAS"))
    for alias in tree.find_all(exp.TableAlias):
        alias.set("this", exp.to_identifier("ALIAS"))
    return tree.sql(dialect="sqlite", pretty=False)


def encode_skeletons(text, model_path, batch_size, max_length, device):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
    model = AutoModel.from_pretrained(model_path, local_files_only=True, dtype=torch.bfloat16).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(text), batch_size):
            inputs = tokenizer(text[start:start + batch_size], padding=True, truncation=True,
                               max_length=max_length, return_tensors="pt").to(device)
            hidden = model(**inputs).last_hidden_state[:, -1]
            vectors.append(torch.nn.functional.normalize(hidden.float(), dim=-1).cpu())
    return torch.cat(vectors).numpy()


def _cache_namespace(model_path, max_length):
    """Bind cached vectors to local weight/tokenizer files and encoder settings."""
    root = Path(model_path).resolve(strict=True)
    if not root.is_dir():
        raise ValueError("embedding cache requires a local model snapshot directory")
    files = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in {".json", ".safetensors", ".bin", ".model", ".txt", ".tiktoken", ".py"}:
            stat = path.stat()
            files.append((str(path.relative_to(root)), stat.st_size, stat.st_mtime_ns))
    if not files:
        raise ValueError("embedding model snapshot contains no model/tokenizer files")
    versions = {}
    for package in ("torch", "transformers", "tokenizers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    # Device is intentionally excluded: offline GPU vectors can be read by
    # the CPU driver. BF16 kernels/batch layouts may differ slightly numerically.
    identity = [ENCODER_VERSION, str(root), files, versions, max_length, "bf16", "left", "last", "l2"]
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _cache_connection(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=60)
    try:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS embeddings ("
            "namespace TEXT NOT NULL, skeleton TEXT NOT NULL, vector BLOB NOT NULL, "
            "PRIMARY KEY(namespace, skeleton))"
        )
        connection.commit()
    except BaseException:
        connection.close()
        raise
    return connection


def _valid_vectors(vectors, count):
    import numpy as np

    vectors = np.ascontiguousarray(vectors, dtype=np.float32)
    if (vectors.ndim != 2 or vectors.shape[0] != count or vectors.shape[1] == 0
            or not np.isfinite(vectors).all()
            or not np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3)):
        raise ValueError("invalid normalized embedding vectors")
    return vectors


def _load_vectors(path, namespace, wanted):
    import numpy as np

    with closing(_cache_connection(path)) as connection:
        rows = connection.execute("SELECT skeleton, vector FROM embeddings WHERE namespace=?", (namespace,))
        return {text: np.frombuffer(blob, dtype="<f4").copy() for text, blob in rows if text in wanted}


def _save_vectors(path, namespace, texts, vectors):
    # A committed transaction is visible as a whole; never publish half a batch.
    with closing(_cache_connection(path)) as connection, connection:
        connection.executemany("INSERT OR IGNORE INTO embeddings VALUES (?, ?, ?)",
                               ((namespace, text, vector.astype("<f4", copy=False).tobytes())
                                for text, vector in zip(texts, vectors, strict=True)))


def _encode_missing(texts, model_path, batch_size, max_length, device, direct_device):
    import numpy as np

    if device == "cpu" or direct_device:
        return encode_skeletons(texts, model_path, batch_size, max_length, device)
    # The Ray driver does not own a CUDA allocation. Run on the selected
    # node-local GPU only while the trainer's replicas are asleep.
    cuda = os.environ["SQL_RL_EMBEDDING_CUDA"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=cuda)
    env.pop("DEEPSEEK_API_KEY", None)
    with TemporaryDirectory(prefix="sql-embedding-") as directory:
        folder = Path(directory)
        (folder / "input.json").write_text(json.dumps(
            [texts, str(model_path), batch_size, max_length, "cuda:0"]))
        subprocess.run([sys.executable, "-m", __name__, str(folder)], env=env, check=True)
        return np.load(folder / "vectors.npy", allow_pickle=False)


class SkeletonIndex:
    def __init__(self, tasks, model_path, *, batch_size, max_length, device,
                 cache_path=None, direct_device=False, encoding_context=None):
        import faiss
        import numpy as np

        started = perf_counter()
        if not tasks or batch_size < 1 or max_length < 1:
            raise ValueError("nonempty tasks and positive embedding batch/length required")
        self.keys = sorted(tasks)
        self.positions = {key: index for index, key in enumerate(self.keys)}
        text = [skeleton_text(tasks[key].gold_sql) for key in self.keys]
        unique = list(dict.fromkeys(text))
        skeleton_seconds = perf_counter() - started
        load_started = perf_counter()
        namespace = _cache_namespace(model_path, max_length) if cache_path is not None else None
        cached = _load_vectors(cache_path, namespace, set(unique)) if namespace else {}
        if cached:
            _valid_vectors(np.stack(list(cached.values())), len(cached))
        cache_seconds = perf_counter() - load_started
        missing = [item for item in unique if item not in cached]
        encode_started = perf_counter()
        if missing:
            # Cache hits never load an embedding model or pause vLLM.
            with encoding_context() if encoding_context else nullcontext():
                encoded = _valid_vectors(_encode_missing(
                    missing, model_path, batch_size, max_length, device, direct_device), len(missing))
            if cached and encoded.shape[1] != next(iter(cached.values())).size:
                raise ValueError("embedding cache dimension mismatch")
            if namespace:
                _save_vectors(cache_path, namespace, missing, encoded)
            cached.update(zip(missing, encoded, strict=True))
        encode_seconds = perf_counter() - encode_started
        index_started = perf_counter()
        self.vectors = _valid_vectors(np.stack([cached[item] for item in text]), len(text))
        self.index = faiss.IndexFlatIP(self.vectors.shape[1])
        self.index.add(self.vectors)
        self.stats = {"tasks": len(text), "unique_skeletons": len(unique),
                      "cached_skeletons": len(unique) - len(missing), "encoded_skeletons": len(missing),
                      "skeleton_seconds": round(skeleton_seconds, 3),
                      "cache_read_seconds": round(cache_seconds, 3),
                      "encode_and_save_seconds": round(encode_seconds, 3),
                      "index_seconds": round(perf_counter() - index_started, 3),
                      "total_seconds": round(perf_counter() - started, 3)}

    def rank_with_scores(self, key, eligible, *, min_score=None):
        if min_score is not None and not 0 <= min_score <= 1:
            raise ValueError("embedding minimum cosine similarity must be in [0, 1]")
        if not eligible:
            return []
        position = self.positions[key]
        scores, indices = self.index.search(self.vectors[position:position + 1], len(self.keys))
        allowed = set(eligible)
        result = []
        for score, index in zip(scores[0], indices[0], strict=True):
            if index < 0 or self.keys[index] not in allowed:
                continue
            cosine = max(-1.0, min(1.0, float(score)))
            if min_score is None or cosine >= min_score:
                result.append((self.keys[index], cosine))
        return result

    def rank(self, key, eligible, *, min_score=None):
        return [key for key, _ in self.rank_with_scores(key, eligible, min_score=min_score)]


if __name__ == "__main__":
    import numpy as np

    work = Path(sys.argv[1])
    np.save(work / "vectors.npy", encode_skeletons(*json.loads((work / "input.json").read_text())))
