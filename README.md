# RAG-Based Dataset Chatbot

## Project Overview
This project is a Retrieval-Augmented Generation (RAG) based chatbot that answers user questions strictly using information available in a provided CSV dataset. It uses semantic search to retrieve relevant records and a Large Language Model (LLM) to generate context-based answers.

If the requested information is not available, the chatbot responds:

`I could not find this information in the provided dataset.`

## Technologies Used
- Python
- Pandas
- Sentence Transformers
- FAISS
- Groq API
- Streamlit
- NumPy

## Project Workflow
1. Load and clean the CSV dataset using Pandas.
2. Convert dataset records into text chunks.
3. Generate embeddings using Sentence Transformers.
4. Store embeddings in a FAISS vector index.
5. Retrieve the top 3 relevant records for a user query.
6. Pass retrieved context to the Groq LLM.
7. Generate a dataset-grounded response.
8. Display answers, source records, and similarity scores through Streamlit.

## Project Structure
```text
RAG-Dataset-Chatbot/
├── data/
│   └── college_faq.csv
├── vector_store/
├── data_loader.py
├── embeddings.py
├── vector_store.py
├── llm.py
├── rag_pipeline.py
├── app.py
├── test_report.csv
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Installation and Execution

### 1. Clone the repository
```bash
git clone https://github.com/2300030271/RAG-Dataset-Chatbot
cd RAG-Dataset-Chatbot
```

### 2. Create a virtual environment
```bash
python -m venv venv
```

### 3. Activate the environment (Windows)
```bash
venv\Scripts\activate
```

### 4. Install dependencies
```bash
pip install -r requirements.txt
```

### 5. Configure the Groq API key
Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key_here
```

### 6. Run the chatbot
```bash
streamlit run app.py
```

## Features
- Semantic search using Sentence Transformers.
- FAISS-based similarity retrieval.
- Dataset-grounded LLM responses.
- Exact fallback response for unavailable information.
- Source record display.
- Similarity scores.
- Interactive Streamlit interface.
- Chat history during the session.

## Testing
The chatbot is evaluated using factual, paraphrased, and out-of-dataset questions. Refer to `test_report.csv` for the test cases and their verified results.

## Dataset
The included college FAQ CSV is fictional demonstration data created for this project. It does not represent verified information about a real institution.

## Future Enhancements
- Support for JSON and multiple CSV uploads.
- Conversation memory.
- Improved retrieval and relevance evaluation.
- Multiple LLM provider support.
- Automated evaluation dashboard.

## Author
B.Tech Computer Science and Engineering Student