"""
Simple Retrieval-Augmented Generation (RAG) over local text documents.

ENGINEERING IMPROVEMENT (chosen for this challenge): Retrieval from documents.

Why TF-IDF instead of embeddings API:
    - Works fully offline, no external API key or network call required to
      retrieve context -- keeps the retrieval step fast, free, and testable.
    - For a small, static corpus (company policy docs) TF-IDF cosine
      similarity is a reasonable, explainable baseline. In production with a
      larger/changing corpus, this would be swapped for a vector DB
      (e.g. pgvector, Pinecone, Chroma) with embedding-based retrieval --
      the retrieval interface (`retrieve`) is kept small on purpose so that
      swap only touches this file.
"""
import os
import glob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DOCS_DIR = os.path.join(os.path.dirname(__file__), "data", "docs")


class DocumentStore:
    def __init__(self, docs_dir: str = DOCS_DIR):
        self.docs_dir = docs_dir
        self.filenames: list[str] = []
        self.chunks: list[str] = []
        self.vectorizer = None
        self.matrix = None
        self._load()

    def _load(self):
        """Load .txt files and split into paragraph-level chunks."""
        for path in sorted(glob.glob(os.path.join(self.docs_dir, "*.txt"))):
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
            for p in paragraphs:
                self.chunks.append(p)
                self.filenames.append(os.path.basename(path))

        if self.chunks:
            self.vectorizer = TfidfVectorizer(stop_words="english")
            self.matrix = self.vectorizer.fit_transform(self.chunks)

    def retrieve(self, query: str, top_k: int = 3, min_score: float = 0.05):
        """
        Return top_k most relevant chunks for the query as a list of
        {text, source, score} dicts, filtered by a minimum similarity score
        so irrelevant questions don't get forced context.
        """
        if not self.chunks or self.vectorizer is None:
            return []

        query_vec = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vec, self.matrix)[0]
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

        results = []
        for idx in ranked[:top_k]:
            if scores[idx] >= min_score:
                results.append({
                    "text": self.chunks[idx],
                    "source": self.filenames[idx],
                    "score": round(float(scores[idx]), 3),
                })
        return results


# Singleton loaded once at startup
document_store = DocumentStore()
