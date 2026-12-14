from dataclasses import dataclass
from math import log2
from pathlib import Path
from time import perf_counter
import numpy as np


@dataclass(frozen=True)
class RankedDocument:
    docid: str
    score: float


def reciprocal_rank_fusion(rankings, constant=60, depth=100):
    scores = {}
    for ranking in rankings:
        seen = set()
        for rank, item in enumerate(ranking, 1):
            if item.docid in seen:
                raise ValueError("Duplicate document in ranking")
            seen.add(item.docid)
            scores[item.docid] = scores.get(item.docid, 0.0) + 1.0 / (constant + rank)
    return tuple(RankedDocument(docid, score) for docid, score in sorted(scores.items(), key=lambda item: (-item[1], item[0]))[:depth])


def ndcg(ranking, judgments, cutoff):
    if cutoff <= 0 or any(not np.isfinite(v) or v < 0 for v in judgments.values()):
        raise ValueError("Invalid NDCG inputs")
    def dcg(values):
        return sum((2.0 ** gain - 1.0) / log2(i + 2) for i, gain in enumerate(values))
    ideal = dcg(sorted(judgments.values(), reverse=True)[:cutoff])
    return 0.0 if ideal == 0 else dcg([judgments.get(item.docid, 0) for item in ranking[:cutoff]]) / ideal


class RetrievalLibrary:
    def __init__(self, sparse, rm3, dense, rerank, depth=100, reranking_depth=100, rrf_constant=60):
        self.sparse = sparse
        self.rm3 = rm3
        self.dense = dense
        self.rerank = rerank
        self.depth = depth
        self.reranking_depth = reranking_depth
        self.rrf_constant = rrf_constant

    def hybrid(self, query):
        return reciprocal_rank_fusion((self.sparse(query, self.depth), self.dense(query, self.depth)), self.rrf_constant, self.depth)

    def execute(self, plan, query):
        if plan == "p1":
            return tuple(self.sparse(query, self.depth))
        if plan == "p2":
            return tuple(self.rm3(query, self.depth))
        if plan == "p3":
            return tuple(self.dense(query, self.depth))
        if plan == "p4":
            return self.hybrid(query)
        if plan == "p5":
            return tuple(self.rerank(query, self.sparse(query, self.depth)[:self.reranking_depth]))
        if plan == "p6":
            return tuple(self.rerank(query, self.hybrid(query)[:self.reranking_depth]))
        raise ValueError(f"Unknown retrieval plan: {plan}")

    def measured(self, plan, query, judgments, cutoff, bm25_seconds, feedback_edges, feedback_names, excluded=()):
        if bm25_seconds <= 0:
            raise ValueError("BM25 normalization must be positive")
        if len(feedback_names) != len(feedback_edges) + 1 or list(feedback_edges) != sorted(set(feedback_edges)):
            raise ValueError("Invalid feedback bins")
        started = perf_counter()
        ranking = self.execute(plan, query)
        seconds = perf_counter() - started
        excluded = set(excluded)
        ranking = tuple(item for item in ranking if item.docid not in excluded)
        judgments = {k: v for k, v in judgments.items() if k not in excluded}
        relevance = ndcg(ranking, judgments, cutoff)
        feedback = feedback_names[int(np.searchsorted(feedback_edges, relevance, side="right"))]
        return {"feedback": feedback, "relevance": relevance, "cost": seconds / bm25_seconds, "seconds": seconds}


class PyseriniSparse:
    def __init__(self, index, settings):
        from pyserini.search.lucene import LuceneSearcher
        self.bm25 = LuceneSearcher(str(index))
        self.rm3 = LuceneSearcher(str(index))
        for searcher in (self.bm25, self.rm3):
            searcher.set_bm25(settings["bm25_k1"], settings["bm25_b"])
        self.rm3.set_rm3(fb_terms=settings["rm3_terms"], fb_docs=settings["rm3_documents"], original_query_weight=settings["rm3_original_query_weight"])

    def sparse(self, query, depth):
        return tuple(RankedDocument(str(hit.docid), float(hit.score)) for hit in self.bm25.search(query, k=depth))

    def expanded(self, query, depth):
        return tuple(RankedDocument(str(hit.docid), float(hit.score)) for hit in self.rm3.search(query, k=depth))


class E5Encoder:
    def __init__(self, settings):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.device = settings["device"]
        self.max_tokens = settings["max_tokens"]
        self.batch_size = settings["batch_size"]
        self.dimension = settings["embedding_dimension"]
        revision = settings.get("dense_revision")
        name = settings["dense_model"]
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModel.from_pretrained(name, revision=revision).to(self.device).eval()

    def encode(self, texts, query=False):
        torch = self.torch
        prefix = "query: " if query else "passage: "
        outputs = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                tokens = self.tokenizer([prefix + t for t in texts[start:start + self.batch_size]], padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
                hidden = self.model(**tokens).last_hidden_state
                mask = tokens["attention_mask"].unsqueeze(-1)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
                vectors = torch.nn.functional.normalize(pooled, p=2, dim=1)
                outputs.append(vectors.float().cpu().numpy())
        result = np.concatenate(outputs, axis=0) if outputs else np.empty((0, self.dimension), dtype=np.float32)
        if result.shape != (len(texts), self.dimension):
            raise ValueError("Unexpected embedding dimensions")
        return result

    def build_index(self, documents, vectors_path, ids_path):
        import json
        ids = list(documents)
        if not ids:
            raise ValueError("Empty document collection")
        vectors = np.lib.format.open_memmap(vectors_path, mode="w+", dtype=np.float32, shape=(len(ids), self.dimension))
        for start in range(0, len(ids), self.batch_size):
            batch = ids[start:start + self.batch_size]
            vectors[start:start + len(batch)] = self.encode([documents[i] for i in batch])
        vectors.flush()
        Path(ids_path).write_text(json.dumps(ids, ensure_ascii=False), encoding="utf-8")


class DenseIndex:
    def __init__(self, encoder, vectors, docids, block_size=8192):
        self.encoder = encoder
        self.vectors = np.load(vectors, mmap_mode="r", allow_pickle=False)
        self.docids = tuple(docids)
        self.block_size = block_size
        if self.vectors.shape != (len(self.docids), encoder.dimension) or len(set(self.docids)) != len(self.docids) or block_size <= 0:
            raise ValueError("Invalid dense index")

    def search(self, query, depth):
        vector = self.encoder.encode([query], query=True)[0]
        best = []
        for start in range(0, len(self.docids), self.block_size):
            scores = self.vectors[start:start + self.block_size] @ vector
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite dense score")
            local = sorted((RankedDocument(self.docids[start + i], float(score)) for i, score in enumerate(scores)), key=lambda d: (-d.score, d.docid))[:depth]
            best = sorted(best + local, key=lambda d: (-d.score, d.docid))[:depth]
        return tuple(best)


class CrossEncoder:
    def __init__(self, documents, settings):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.documents = documents
        self.device = settings["device"]
        self.batch_size = settings["batch_size"]
        self.max_tokens = settings["max_tokens"]
        name = settings["cross_encoder"]
        revision = settings.get("cross_encoder_revision")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision).to(self.device).eval()

    def rerank(self, query, candidates):
        ranked = []
        with self.torch.inference_mode():
            for start in range(0, len(candidates), self.batch_size):
                batch = candidates[start:start + self.batch_size]
                tokens = self.tokenizer([query] * len(batch), [self.documents[d.docid] for d in batch], padding=True, truncation=True, max_length=self.max_tokens, return_tensors="pt").to(self.device)
                logits = self.model(**tokens).logits.float()
                if logits.shape != (len(batch), 1):
                    raise ValueError("Expected scalar reranking logits")
                ranked.extend(RankedDocument(d.docid, float(score)) for d, score in zip(batch, logits[:, 0].cpu().tolist()))
        return tuple(sorted(ranked, key=lambda d: (-d.score, d.docid)))


def build_retrieval_library(settings, sparse_index, vectors, docids, documents):
    sparse = PyseriniSparse(sparse_index, settings)
    encoder = E5Encoder(settings)
    dense = DenseIndex(encoder, vectors, docids)
    cross = CrossEncoder(documents, settings)
    return RetrievalLibrary(sparse.sparse, sparse.expanded, dense.search, cross.rerank, settings["candidate_depth"], settings["reranking_depth"], settings["rrf_constant"])
