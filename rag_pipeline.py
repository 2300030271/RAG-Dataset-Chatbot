
from vector_store import load_vector_store, search_similar_records
from llm import generate_answer

index, df, model = load_vector_store()


def ask_question(question):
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


if __name__ == "__main__":
    question = "What facilities are available in the hostel?"

    result = ask_question(question)

    print("\nAnswer:", result["answer"])
    print("\nSource Records:")

    for source in result["sources"]:
        print(source)
