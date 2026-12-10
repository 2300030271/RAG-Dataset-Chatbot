
import streamlit as st
from rag_pipeline import ask_question

st.set_page_config(
    page_title="RAG Dataset Chatbot",
    page_icon="🤖"
)

st.title("🤖 RAG-Based Dataset Chatbot")
st.write("Ask questions based on the provided college FAQ dataset.")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            with st.expander("View source records"):
                for source in message["sources"]:
                    st.write("**Dataset Question:**", source["question"])
                    st.write("**Dataset Answer:**", source["answer"])
                    st.write("**Similarity Score:**", source["score"])
                    st.divider()

question = st.chat_input("Ask your question here...")

if question:
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching dataset..."):
            result = ask_question(question)

        st.write(result["answer"])

        if result["sources"]:
            with st.expander("View source records"):
                for source in result["sources"]:
                    st.write("**Dataset Question:**", source["question"])
                    st.write("**Dataset Answer:**", source["answer"])
                    st.write("**Similarity Score:**", source["score"])
                    st.divider()

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })
