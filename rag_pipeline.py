
from vector_store import create_vector_store, search_similar_records
from llm import generate_answer

def ask_question(question):
    index, df, model = create_vector_store()

    results = search_similar_records(
        question, index, df, model, top_k=3
    )

    if not results or results[0]["similarity_score"] < 0.40:
        return {
            "answer": "I could not find this information in the provided dataset.",
            "sources": []
        }

    context = "\n\n".join(
        result["text"] for result in results
    )

    answer = generate_answer(question, context)

    sources = [
        {
            "question": result["question"],
            "answer": result["answer"],
            "score": round(result["similarity_score"], 4)
        }
        for result in results
    ]

    return {
        "answer": answer,
        "sources": sources
    }
