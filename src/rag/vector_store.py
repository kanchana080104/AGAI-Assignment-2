import os
import re
from pathlib import Path
from typing import Any, Dict, List
import chromadb
from chromadb.utils import embedding_functions
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader


class CampusRAGPipeline:
    """CPU-friendly ChromaDB RAG pipeline supporting TXT and PDF ingestion."""

    def __init__(self) -> None:
        self.persist_dir = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")
        self.docs_dir = os.getenv("DOCS_DIR", "./data/sample_docs")
        self.embedding_model_name = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

        self.client = chromadb.PersistentClient(path=self.persist_dir)
        self.embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=self.embedding_model_name,
            device="cpu",
        )
        self.collection = self.client.get_or_create_collection(
            name="campus_policies",
            embedding_function=self.embed_fn,
            metadata={"hnsw:space": "cosine"},
        )
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " "],
        )

    def _extract_section(self, text: str) -> str:
        match = re.search(r"\[(Section\s+[\d\.]+[^\]]*|Circular\s+Ref:[^\]]*)\]", text)
        return match.group(1) if match else "General Section"

    def ingest_documents(self, force_reingest: bool = False) -> int:
        if self.collection.count() > 0 and not force_reingest:
            return self.collection.count()

        if force_reingest and self.collection.count() > 0:
            existing = self.collection.get()["ids"]
            if existing:
                self.collection.delete(ids=existing)

        docs_path = Path(self.docs_dir)
        if not docs_path.exists():
            return 0

        ids: List[str] = []
        documents: List[str] = []
        metadatas: List[Dict[str, Any]] = []

        for file_path in sorted(docs_path.iterdir()):
            if file_path.suffix.lower() == ".txt":
                raw_text = file_path.read_text(encoding="utf-8")
                chunks = self.splitter.split_text(raw_text)
                for idx, chunk in enumerate(chunks):
                    ids.append(f"{file_path.name}_p1_c{idx}")
                    documents.append(chunk)
                    metadatas.append(
                        {
                            "source": file_path.name,
                            "page": 1,
                            "section": self._extract_section(chunk),
                            "is_circular": "circular" in file_path.name.lower(),
                        }
                    )
            elif file_path.suffix.lower() == ".pdf":
                reader = PdfReader(str(file_path))
                for page_num, page in enumerate(reader.pages, start=1):
                    page_text = page.extract_text() or ""
                    chunks = self.splitter.split_text(page_text)
                    for idx, chunk in enumerate(chunks):
                        ids.append(f"{file_path.name}_p{page_num}_c{idx}")
                        documents.append(chunk)
                        metadatas.append(
                            {
                                "source": file_path.name,
                                "page": page_num,
                                "section": self._extract_section(chunk),
                                "is_circular": "circular" in file_path.name.lower(),
                            }
                        )

        if documents:
            self.collection.add(ids=ids, documents=documents, metadatas=metadatas)
        return len(documents)

    def retrieve(
        self,
        query: str,
        top_k: int = 4,
        min_similarity: float = 0.42,
        top_min_similarity: float = 0.45,
    ) -> Dict[str, Any]:
        if self.collection.count() == 0:
            self.ingest_documents()

        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        passages: List[Dict[str, Any]] = []
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        dists = results.get("distances", [[]])[0]

        for doc, meta, dist in zip(docs, metas, dists):
            # Chroma cosine distance = 1 - cosine_similarity
            similarity = round(1.0 - float(dist), 4)
            if similarity >= min_similarity:
                passages.append(
                    {
                        "content": doc,
                        "source": meta.get("source", "unknown"),
                        "page": meta.get("page", 1),
                        "section": meta.get("section", "General"),
                        "is_circular": bool(meta.get("is_circular", False)),
                        "similarity": similarity,
                    }
                )

        # Require the best-matching passage to clear top_min_similarity so
        # off-topic queries sharing generic words ("campus", "fee") are rejected.
        if not passages or passages[0]["similarity"] < top_min_similarity:
            passages = []

        missing_evidence = len(passages) == 0
        sources_present = {p["source"] for p in passages}
        has_circular = any(p["is_circular"] for p in passages)
        has_base_policy = any(not p["is_circular"] for p in passages)
        potential_conflict = has_circular and has_base_policy and len(sources_present) > 1

        return {
            "passages": passages,
            "missing_evidence": missing_evidence,
            "potential_conflict": potential_conflict,
            "citations": [
                f"{p['source']} (Page {p['page']}, {p['section']})" for p in passages
            ],
        }