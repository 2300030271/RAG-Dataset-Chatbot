
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

client = Groq(api_key=api_key)

MODEL_NAME = "openai/gpt-oss-20b"


def generate_answer(question, context):

    prompt = f"""
You are a College FAQ chatbot.

Answer the user's question using ONLY the information
provided in the context below.

Rules:
1. Do not use your general knowledge.
2. Do not invent or assume information.
3. If the answer is not available in the context,
   respond exactly:
   I could not find this information in the provided dataset.
4. Keep your answer clear and concise.

CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {
                "role": "system",
                "content": "You are a strictly dataset-grounded FAQ assistant."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.2,
        max_completion_tokens=500
    )

    return response.choices[0].message.content


if __name__ == "__main__":

    question = "What is the tuition fee?"

    context = """
    Category: Fees
    Question: What is the tuition fee?
    Answer: The sample annual tuition fee is 100000 rupees.
    """

    answer = generate_answer(question, context)

    print("\nQuestion:", question)
    print("\nAnswer:", answer)
