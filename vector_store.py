
import os
import faiss
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from data_loader import load_dataset

MODEL_NAME = "all-MiniLM-L6-v2"


def create_vector_store():
    print("Loading dataset...")

    df = load_dataset()
    texts = df["text"].tolist()

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Generating embeddings...")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    embeddings = np.asarray(embeddings, dtype="float32")
    faiss.normalize_L2(embeddings)

    print("Creating FAISS index...")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    os.makedirs("vector_store", exist_ok=True)

    faiss.write_index(index, "vector_store/college_faq.index")
    df.to_csv("vector_store/metadata.csv", index=False)

    print("\nFAISS index created successfully!")
    print("Total vectors:", index.ntotal)
    print("Vector dimension:", dimension)

    return index, df, model


def load_vector_store():
    index_path = "vector_store/college_faq.index"
    metadata_path = "vector_store/metadata.csv"

    if not os.path.exists(index_path) or not os.path.exists(metadata_path):
        print("Existing vector store not found.")
        print("Creating a new vector store...")
        return create_vector_store()

    print("Loading existing FAISS index...")

    index = faiss.read_index(index_path)
    df = pd.read_csv(metadata_path)

    print("Loading embedding model...")

    model = SentenceTransformer(MODEL_NAME)

    print("Vector store loaded successfully!")

    return index, df, model


def search_similar_records(question, index, df, model, top_k=3):
    query_vector = model.encode(
        [question],
        convert_to_numpy=True
    )

    query_vector = np.asarray(query_vector, dtype="float32")
    faiss.normalize_L2(query_vector)

    scores, indices = index.search(query_vector, top_k)

    results = []

    for score, idx in zip(scores[0], indices[0]):
        if idx != -1:
            result = df.iloc[idx].to_dict()
            result["similarity_score"] = float(score)
            results.append(result)

    return results


if __name__ == "__main__":
    index, df, model = load_vector_store()

    question = "Which courses are offered by the college?"

    results = search_similar_records(
        question, index, df, model
    )

    print("\nSearch Results:")

    for result in results:
        print("\nQuestion:", result["question"])
        print("Answer:", result["answer"])
        print("Similarity:", round(result["similarity_score"], 4))
