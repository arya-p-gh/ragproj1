import os
import json
from typing import List, Tuple

import numpy as np
import faiss
from openai import OpenAI


class RAGIndexer:
    def __init__(
        self,
        docs_path: str = "data/docs.txt",
        index_path: str = "data/index.faiss",
        chunks_path: str = "data/chunks.json",
        embedding_model: str | None = None,
    ) -> None:
        self.docs_path = docs_path
        self.index_path = index_path
        self.chunks_path = chunks_path
        self.embedding_model = embedding_model or os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

        base_url = os.getenv("OPENAI_API_BASE") or None
        api_key = os.getenv("OPENAI_API_KEY")
        self.client = OpenAI(api_key=api_key, base_url=base_url) if base_url else OpenAI(api_key=api_key)

        self.index: faiss.Index | None = None
        self.chunks: List[str] = []

    def load_docs(self) -> str:
        """Load documents from a file or directory.

        - If `docs_path` is a file, return its contents.
        - If `docs_path` is a directory, concatenate all .txt and .md files.
        """
        if not os.path.exists(self.docs_path):
            return ""
        if os.path.isdir(self.docs_path):
            texts: List[str] = []
            for name in sorted(os.listdir(self.docs_path)):
                full = os.path.join(self.docs_path, name)
                if os.path.isfile(full) and (name.lower().endswith(".txt") or name.lower().endswith(".md")):
                    try:
                        with open(full, "r", encoding="utf-8") as f:
                            texts.append(f.read())
                    except Exception:
                        continue
            return "\n\n\n".join(texts)
        with open(self.docs_path, "r", encoding="utf-8") as f:
            return f.read()

    def chunk_text(self, text: str, chunk_size: int = 800, chunk_overlap: int = 150) -> List[str]:
        if not text:
            return []
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
        chunks: List[str] = []
        current = ""
        for p in paragraphs:
            if len(current) + len(p) + 2 <= chunk_size:
                current = current + ("\n\n" if current else "") + p
            else:
                if current:
                    chunks.append(current)
                if current and chunk_overlap > 0:
                    tail = current[-chunk_overlap:]
                    current = tail + "\n\n" + p
                else:
                    current = p
                while len(current) > chunk_size:
                    chunks.append(current[:chunk_size])
                    if chunk_overlap > 0:
                        current = current[chunk_size - chunk_overlap :]
                    else:
                        current = current[chunk_size:]
        if current:
            chunks.append(current)
        return chunks

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        resp = self.client.embeddings.create(model=self.embedding_model, input=texts)
        vectors = np.array([item.embedding for item in resp.data], dtype="float32")
        faiss.normalize_L2(vectors)
        return vectors

    def build_index(self) -> None:
        text = self.load_docs()
        self.chunks = self.chunk_text(text)
        if not self.chunks:
            self.index = None
            return
        vecs = self._embed_texts(self.chunks)
        dim = vecs.shape[1]
        index = faiss.IndexFlatIP(dim)
        index.add(vecs)
        self.index = index
        os.makedirs(os.path.dirname(self.index_path), exist_ok=True)
        faiss.write_index(index, self.index_path)
        with open(self.chunks_path, "w", encoding="utf-8") as f:
            json.dump(self.chunks, f)

    def load_index(self) -> None:
        if os.path.exists(self.index_path) and os.path.exists(self.chunks_path):
            self.index = faiss.read_index(self.index_path)
            with open(self.chunks_path, "r", encoding="utf-8") as f:
                self.chunks = json.load(f)
        else:
            self.build_index()

    def ensure_index(self) -> None:
        if self.index is None or not os.path.exists(self.index_path):
            self.load_index()

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        if not self.index or not self.chunks:
            self.ensure_index()
            if not self.index:
                return []
        qvec = self._embed_texts([query])
        D, I = self.index.search(qvec, top_k)
        results: List[Tuple[str, float]] = []
        for score, idx in zip(D[0], I[0]):
            if idx >= 0 and idx < len(self.chunks):
                results.append((self.chunks[idx], float(score)))
        return results
