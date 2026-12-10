
from sentence_transformers import SentenceTransformer

def generate_embeddings(texts):
    model = SentenceTransformer("all-MiniLM-L6-v2")

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        show_progress_bar=True
    )

    return embeddings


if __name__ == "__main__":
    sample_texts = [
        "What courses are available?",
        "Which programs does the college offer?",
        "What is the admission process?"
    ]

    vectors = generate_embeddings(sample_texts)

    print("Embeddings generated successfully!")
    print("Embedding shape:", vectors.shape)
