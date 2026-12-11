"""Hybrid RAG vector/lexical indexer, retriever, and cross-document contradiction detector.

Built on NumPy + scikit-learn TF-IDF cosine similarity + BM25 so it runs natively on
Apple Silicon (Mac M2 Air) with zero C++ compilation or external database dependencies.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import INDEX_DIR
from src.models import ContradictionFinding, DocumentChunk, RetrievedPassage

STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
    "in", "is", "it", "its", "of", "on", "or", "that", "the", "to", "was", "were",
    "will", "with", "this", "these", "those", "which", "who", "whom", "what", "when",
    "where", "why", "how", "can", "could", "should", "would", "may", "might", "must",
    "into", "about", "using", "used", "such", "than", "then", "also", "all", "any",
    "study", "plan", "quiz", "summary", "create", "generate", "explain", "make", "give",
    "me", "questions", "notes", "topic", "topics", "unit", "course", "section", "algorithm", "algorithms", "computing", "method", "system", "theory", "model",
}


def tokenize(text: str) -> List[str]:
    """Tokenize preserving technical terms like A*, f(n), h(n), P(A|B), O(b^d)."""
    tokens = re.findall(r"[a-zA-Z0-9]+(?:\*|[\^_][a-zA-Z0-9]+)?|a\*", text.lower())
    return [t for t in tokens if len(t) > 1 or t in {"a*"}]


def content_tokens(text: str) -> Set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS}


class HybridRAGIndex:
    """Indexes document chunks with TF-IDF + BM25 hybrid search and persistent JSON store."""

    def __init__(self, index_path: Optional[Path] = None):
        self.index_path = index_path or (INDEX_DIR / "corpus_index.json")
        self.chunks: List[DocumentChunk] = []
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._bm25_doc_freqs: List[Counter] = []
        self._bm25_idf: Dict[str, float] = {}
        self._avg_doc_len: float = 1.0
        self._citation_lookup: Dict[str, List[DocumentChunk]] = {}

    def build(self, chunks: List[DocumentChunk], persist: bool = True) -> None:
        self.chunks = list(chunks)
        self._citation_lookup = {}
        for c in self.chunks:
            self._citation_lookup.setdefault(c.citation, []).append(c)
        if not self.chunks:
            self._vectorizer = None
            self._tfidf_matrix = None
            return

        corpus = [f"{c.doc_name} {c.section} {c.text}" for c in self.chunks]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            token_pattern=r"(?u)\b[a-zA-Z0-9][a-zA-Z0-9\*\-_]*\b",
        )
        self._tfidf_matrix = self._vectorizer.fit_transform(corpus)

        # Build BM25 statistics
        self._bm25_doc_freqs = []
        df: Counter = Counter()
        total_len = 0
        for doc in corpus:
            toks = [t for t in tokenize(doc) if t not in STOPWORDS]
            total_len += len(toks)
            tf = Counter(toks)
            self._bm25_doc_freqs.append(tf)
            for term in tf.keys():
                df[term] += 1

        n_docs = len(corpus)
        self._avg_doc_len = max(total_len / max(n_docs, 1), 1.0)
        self._bm25_idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

        if persist:
            self.save()

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [c.model_dump() for c in self.chunks]
        self.index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        chunks = [DocumentChunk(**item) for item in raw]
        self.build(chunks, persist=False)
        return True

    def get_chunks_by_citation(self, citation: str) -> List[DocumentChunk]:
        if citation in self._citation_lookup:
            return self._citation_lookup[citation]
        for cit, ch_list in self._citation_lookup.items():
            if citation.strip("[]") in cit or cit.strip("[]") in citation:
                return ch_list
        return []

    def get_chunk_by_citation(self, citation: str) -> Optional[DocumentChunk]:
        matches = self.get_chunks_by_citation(citation)
        if not matches:
            return None
        if len(matches) == 1:
            return matches[0]
        # Combine text from all chunks belonging to the exact same [Document | Page, Section]
        first = matches[0]
        return DocumentChunk(
            chunk_id=first.chunk_id,
            doc_name=first.doc_name,
            doc_type=first.doc_type,
            page=first.page,
            section=first.section,
            text=" ".join(m.text for m in matches),
        )

    def list_documents(self) -> List[Dict[str, object]]:
        grouped: Dict[str, Dict[str, object]] = {}
        for c in self.chunks:
            if c.doc_name not in grouped:
                grouped[c.doc_name] = {
                    "doc_name": c.doc_name,
                    "doc_type": c.doc_type,
                    "pages": set(),
                    "sections": set(),
                    "chunk_count": 0,
                }
            grouped[c.doc_name]["pages"].add(c.page)
            grouped[c.doc_name]["sections"].add(c.section)
            grouped[c.doc_name]["chunk_count"] += 1

        result = []
        for info in grouped.values():
            result.append(
                {
                    "doc_name": info["doc_name"],
                    "doc_type": info["doc_type"],
                    "pages": len(info["pages"]),
                    "sections": len(info["sections"]),
                    "chunks": info["chunk_count"],
                }
            )
        return sorted(result, key=lambda x: str(x["doc_name"]))

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> np.ndarray:
        q_toks = [t for t in tokenize(query) if t not in STOPWORDS]
        scores = np.zeros(len(self.chunks), dtype=float)
        if not q_toks or not self.chunks:
            return scores
        for idx, tf in enumerate(self._bm25_doc_freqs):
            doc_len = sum(tf.values())
            s = 0.0
            for term in q_toks:
                if term not in tf:
                    continue
                idf = self._bm25_idf.get(term, 0.0)
                f = tf[term]
                denom = f + k1 * (1.0 - b + b * (doc_len / self._avg_doc_len))
                s += idf * (f * (k1 + 1.0)) / max(denom, 1e-6)
            scores[idx] = s
        max_s = float(scores.max()) if len(scores) else 0.0
        if max_s > 0:
            # Squash smoothly while preserving low-signal separation
            scores = np.tanh(scores / 6.0)
        return scores

    def retrieve(
        self,
        query: str,
        top_k: int = 6,
        min_score: float = 0.14,
        doc_type: Optional[str] = None,
        exclude_docs: Optional[Set[str]] = None,
    ) -> List[RetrievedPassage]:
        if not self.chunks or self._vectorizer is None or self._tfidf_matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        tfidf_scores = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
        bm25_scores = self._bm25_scores(query)
        q_terms = content_tokens(query)

        results: List[RetrievedPassage] = []
        excluded = {d.lower() for d in (exclude_docs or set())}

        for idx, chunk in enumerate(self.chunks):
            if doc_type and chunk.doc_type != doc_type:
                continue
            if chunk.doc_name.lower() in excluded:
                continue

            lex = float(tfidf_scores[idx])
            bm25 = float(bm25_scores[idx])

            # Direct term coverage boost for technical acronyms (e.g., A*, MGU, GMP, Bayes)
            c_terms = content_tokens(f"{chunk.section} {chunk.text}")
            overlap_ratio = len(q_terms & c_terms) / max(len(q_terms), 1)
            hybrid = 0.50 * lex + 0.35 * bm25 + 0.15 * overlap_ratio

            if hybrid >= min_score and (lex >= 0.08 or overlap_ratio >= 0.34):
                results.append(
                    RetrievedPassage(
                        chunk=chunk,
                        score=round(hybrid, 4),
                        lexical_score=round(lex, 4),
                        bm25_score=round(bm25, 4),
                    )
                )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def retrieve_syllabus(self, exclude_docs: Optional[Set[str]] = None) -> List[DocumentChunk]:
        excluded = {d.lower() for d in (exclude_docs or set())}
        return [
            c
            for c in self.chunks
            if c.doc_type == "syllabus" and c.doc_name.lower() not in excluded
        ]

    def detect_contradictions(
        self,
        passages: List[RetrievedPassage],
        topic_hint: str = "",
    ) -> List[ContradictionFinding]:
        """Detect numeric, policy, and logical-polarity contradictions across retrieved documents."""
        findings: List[ContradictionFinding] = []
        seen_pairs: Set[Tuple[str, str]] = set()

        for i in range(len(passages)):
            for j in range(i + 1, len(passages)):
                p1, p2 = passages[i].chunk, passages[j].chunk
                if p1.doc_name == p2.doc_name:
                    continue
                pair_key = tuple(sorted([p1.chunk_id, p2.chunk_id]))
                if pair_key in seen_pairs:
                    continue

                t1 = p1.text.lower()
                t2 = p2.text.lower()
                shared = content_tokens(p1.text) & content_tokens(p2.text)
                if len(shared) < 3:
                    continue

                # 1. Percentage / threshold conflict on shared exam/policy terms
                pct1 = re.findall(r"(\d{1,3})\s*%", p1.text)
                pct2 = re.findall(r"(\d{1,3})\s*%", p2.text)
                policy_terms = {"exam", "grade", "weightage", "passing", "score", "quiz", "unit"}
                if pct1 and pct2 and len(shared & policy_terms) >= 2:
                    set1, set2 = set(pct1), set(pct2)
                    if set1 != set2 and not set2.issubset(set1):
                        seen_pairs.add(pair_key)
                        findings.append(
                            ContradictionFinding(
                                topic=topic_hint or "Exam Weightage & Grading Policy",
                                summary=(
                                    f"Conflicting percentage figures found across documents: "
                                    f"{p1.doc_name} reports {sorted(set1)}% while {p2.doc_name} reports {sorted(set2)}%."
                                ),
                                source_a_citation=p1.citation,
                                source_a_excerpt=p1.text[:260],
                                source_b_citation=p2.citation,
                                source_b_excerpt=p2.text[:260],
                                conflict_type="numeric_policy_conflict",
                            )
                        )
                        continue

                # 2. Technical optimality / admissibility polarity conflict
                admissible_pos = (
                    ("never overestimates" in t1 or "if the heuristic h(n) is admissible" in t1)
                    and ("even when" in t2 and "overestimates" in t2 or "inadmissible" in t2 and "optimal" in t2)
                )
                admissible_rev = (
                    ("never overestimates" in t2 or "if the heuristic h(n) is admissible" in t2)
                    and ("even when" in t1 and "overestimates" in t1 or "inadmissible" in t1 and "optimal" in t1)
                )
                if admissible_pos or admissible_rev:
                    seen_pairs.add(pair_key)
                    findings.append(
                        ContradictionFinding(
                            topic=topic_hint or "A* Optimality & Admissibility",
                            summary=(
                                "Contradictory technical claims detected regarding A* tree search optimality: "
                                "one source requires an admissible heuristic that never overestimates h*(n), "
                                "whereas another source claims optimality even with an inadmissible/overestimating heuristic."
                            ),
                            source_a_citation=p1.citation,
                            source_a_excerpt=p1.text[:260],
                            source_b_citation=p2.citation,
                            source_b_excerpt=p2.text[:260],
                            conflict_type="logical_polarity_conflict",
                        )
                    )
                    continue

                # 3. General explicit contradiction phrasing across different documents
                conflict_cues = ("unlike the syllabus", "contrary to", "contradicts", "conflicting")
                if any(cue in t1 or cue in t2 for cue in conflict_cues) and len(shared) >= 4:
                    seen_pairs.add(pair_key)
                    findings.append(
                        ContradictionFinding(
                            topic=topic_hint or "Cross-Document Conflict",
                            summary=(
                                f"Explicit discrepancy detected between {p1.doc_name} and {p2.doc_name} "
                                f"on overlapping terms ({', '.join(sorted(list(shared))[:6])})."
                            ),
                            source_a_citation=p1.citation,
                            source_a_excerpt=p1.text[:260],
                            source_b_citation=p2.citation,
                            source_b_excerpt=p2.text[:260],
                            conflict_type="explicit_discrepancy",
                        )
                    )

        return findings
