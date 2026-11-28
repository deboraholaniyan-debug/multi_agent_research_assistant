
from pathlib import Path
import json

import faiss
from sentence_transformers import SentenceTransformer

from config import EMBEDDING_MODEL


class ResearchVectorStore:

    def __init__(self, index_dir):

        self.index_dir = Path(index_dir)
        self.index_dir.mkdir(parents=True, exist_ok=True)

        self.index_path = self.index_dir / "index.faiss"
        self.metadata_path = self.index_dir / "chunks.json"

        print("Loading embedding model...")

        self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.index = None
        self.chunks = []

    def build_index(self, chunks):

        if not chunks:
            raise ValueError("No document chunks provided.")

        texts = [chunk["text"] for chunk in chunks]

        print("Generating embeddings...")

        embeddings = self.model.encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True
        ).astype("float32")

        dimension = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dimension)
        self.index.add(embeddings)

        self.chunks = chunks

        faiss.write_index(
            self.index,
            str(self.index_path)
        )

        with open(
            self.metadata_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                self.chunks,
                file,
                ensure_ascii=False,
                indent=2
            )

        print(f"Indexed {len(chunks)} chunks.")

    def load_index(self):

        self.index = faiss.read_index(
            str(self.index_path)
        )

        with open(
            self.metadata_path,
            "r",
            encoding="utf-8"
        ) as file:

            self.chunks = json.load(file)

    
    def search(
        self,
        query,
        top_k=5,
        max_results_per_source=2,
        candidate_multiplier=4
    ):

        if self.index is None:
            self.load_index()

        query_embedding = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        # Retrieve more candidates than the final number required.
        candidate_k = min(
            top_k * candidate_multiplier,
            len(self.chunks)
        )

        scores, indices = self.index.search(
            query_embedding,
            candidate_k
        )

        results = []
        source_counts = {}

        # First pass: select results while limiting each source.
        for score, idx in zip(scores[0], indices[0]):

            if idx < 0:
                continue

            chunk = self.chunks[int(idx)]
            source = chunk["source"]

            if source_counts.get(source, 0) >= max_results_per_source:
                continue

            result = chunk.copy()
            result["score"] = float(score)

            results.append(result)

            source_counts[source] = (
                source_counts.get(source, 0) + 1
            )

            if len(results) == top_k:
                break

        # Second pass: fill remaining positions if necessary.
        if len(results) < top_k:

            selected_ids = {
                result["chunk_id"] for result in results
            }

            for score, idx in zip(scores[0], indices[0]):

                if idx < 0:
                    continue

                chunk = self.chunks[int(idx)]

                if chunk["chunk_id"] in selected_ids:
                    continue

                result = chunk.copy()
                result["score"] = float(score)

                results.append(result)
                selected_ids.add(chunk["chunk_id"])

                if len(results) == top_k:
                    break

        return results
