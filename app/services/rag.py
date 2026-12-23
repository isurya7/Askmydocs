"""Retrieve relevant chunks, then generate a grounded answer."""
from app.core.config import Settings

NOT_FOUND = "I couldn't find the answer in the uploaded documents."


class RAGService:
    def __init__(self, store, embedder, llm, settings: Settings):
        self.store = store
        self.embedder = embedder
        self.llm = llm
        self.settings = settings

    def ask(self, question: str, top_k: int | None = None) -> dict:
        not_found = {"answer": NOT_FOUND, "answer_found": False, "sources": []}

        hits = self.store.search(
            self.embedder.embed_query(question), top_k or self.settings.top_k
        )
        hits = [h for h in hits if h["score"] >= self.settings.similarity_threshold]
        if not hits:
            return not_found  # no LLM call needed

        result = self.llm.generate(question, [h["text"] for h in hits])
        cited = [
            hits[n - 1]
            for n in dict.fromkeys(result.source_numbers)  # removes repeats
            if 1 <= n <= len(hits)
        ]
        if not result.answer_found or not cited:
            return not_found

        sources = [
            {
                "document_id": h["document_id"],
                "filename": h["filename"],
                "excerpt": h["text"][:300],
                "score": round(h["score"], 3),
            }
            for h in cited
        ]
        return {"answer": result.answer, "answer_found": True, "sources": sources}