AmbedkarGPT-Intern-Task

A simple command-line Q&A system.
The system ingests the text from a provided speech and answers questions only from that content.

This project is my implementation of a fully local Retrieval-Augmented Generation (RAG) system that responds strictly using the given text.

🌟 Project Goal

Build an offline AI assistant that can read, understand, and answer questions from a speech without cloud APIs, internet access, or paid services.

🛠️ Technologies Used

Ollama – local LLM runtime

Mistral 7B – the language model running on-device

LangChain – RAG pipeline & orchestration

ChromaDB – vector database for retrieval

HuggingFace Embeddings – semantic text embeddings

🔍 How It Works

The speech text (speech.txt) is loaded.

It is split into small, overlapping chunks for better retrieval.

Each chunk is converted into embeddings.

ChromaDB stores these embeddings locally.

When a question is asked, the system retrieves the most relevant chunks.

Mistral generates an answer using only those retrieved chunks.

If the answer isn’t found in the speech, the system returns:
“I cannot answer that from the given speech.”

🚀 Running the Project
1. Install Ollama for the model
ollama pull mistral

2. Create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

3. Install dependencies
pip install -r requirements.txt

4. Run the application
python main.py

🎯 Results
<img width="1437" height="645" alt="Screenshot 2025-11-18 212044" src="https://github.com/user-attachments/assets/e536190d-d1fd-4120-b45e-df5367bcbcd3" />
