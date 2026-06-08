# InsightGPT: Retrieval-Augmented Generation Chatbot 🤖

## Overview

InsightGPT is an intelligent document-based chatbot that answers questions by retrieving relevant information from uploaded documents (text, PDF) and generating contextual responses using large language models. It combines modern RAG (Retrieval-Augmented Generation) techniques for accurate, document-grounded answers.

## Problem Statement

Traditional LLMs can hallucinate or provide outdated information. This project solves this by implementing RAG—the model only answers based on document content, eliminating hallucinations and ensuring accuracy.

## Architecture
## System Architecture

### RAG Pipeline Flow

The system implements a complete Retrieval-Augmented Generation pipeline:

```
INPUT LAYER
├─ Document Upload (Text/PDF)
│  ├─ Load document content
│  ├─ Extract text
│  └─ Store for processing

PROCESSING LAYER
├─ Text Chunking
│  ├─ RecursiveCharacterTextSplitter
│  ├─ Chunk size: 1000 characters
│  └─ Overlap: 200 characters
│
├─ Embedding Generation
│  ├─ Model: Sentence Transformers (all-MiniLM-L6-v2)
│  ├─ Convert chunks to vectors
│  └─ Create semantic representations
│
└─ Vector Storage
   ├─ FAISS Vector Database
   ├─ Index creation
   └─ Persistent storage

RETRIEVAL LAYER
├─ User Query Input
├─ Query Embedding (same model as chunks)
├─ Similarity Search in FAISS
├─ Retrieve top-k chunks (k=3 or k=5)
└─ Rank by relevance

GENERATION LAYER
├─ LangChain RetrievalQA Chain
├─ Combine retrieved chunks with query
├─ Format prompt with context
├─ Send to LLM (FLAN-T5)
└─ Generate context-grounded answer

OUTPUT LAYER
├─ Answer Generation
├─ Quality Check
├─ Format Response
├─ Gradio Web Interface
└─ Display to User
```

## Key Features

### 1. Document Upload & Processing
- Support for **Text files (.txt)**
- Support for **PDF files (.pdf)**
- Automatic text extraction and preprocessing
- Intelligent chunking using `RecursiveCharacterTextSplitter`

### 2. Semantic Search
- **Embedding Model:** Sentence Transformers (all-MiniLM-L6-v2)
- **Vector Database:** FAISS (Facebook AI Similarity Search)
- **Retrieval:** Top-k relevance matching
- Configurable chunk size and overlap

### 3. Generative AI
- **LLM:** Google FLAN-T5 (tested: small, large, XL variants)
- **Framework:** LangChain for orchestration
- **Chain Type:** RetrievalQA with "stuff" approach
- Customizable retrieval parameters (k=3 or k=5)

### 4. User Interface
- **Gradio Interface:** Simple web-based chatbot UI
- **Terminal Interface:** Command-line Q&A
- **Public Sharing:** Gradio generates shareable links
- **Conversation Memory:** Optional chat history tracking

### 5. Production Features
- FAISS index caching (save/load)
- Batch query processing
- Token length warnings
- Error handling for edge cases

## Technical Stack

| Component | Technology |
|-----------|-----------|
| Document Loading | LangChain Document Loaders |
| Text Splitting | RecursiveCharacterTextSplitter |
| Embeddings | Sentence Transformers (HuggingFace) |
| Vector Store | FAISS |
| LLM | Google FLAN-T5 (Hugging Face) |
| RAG Framework | LangChain RetrievalQA |
| Web Interface | Gradio |
| Language | Python 3.8+ |

## Installation

### Clone Repository
```bash
git clone https://github.com/najeetha-banu/InsightGPT.git
cd InsightGPT
```

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Run in Google Colab
- Open `Insightgpt.ipynb` in Google Colab
- Execute cells sequentially
- Follow prompts to upload documents

## Usage

### Basic Usage

#### 1. Upload Document
```python
# In Colab:
from google.colab import files
uploaded = files.upload()  # Upload .txt or .pdf
```

#### 2. Initialize RAG System
```python
from langchain.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS

# Load and process document
loader = TextLoader(file_path)
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=200
)
docs = splitter.split_documents(documents)

# Create embeddings
embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Build FAISS index
vectorstore = FAISS.from_documents(docs, embedding_model)
```

#### 3. Create QA Chain
```python
from langchain.chains import RetrievalQA
from langchain.llms import HuggingFacePipeline
from transformers import pipeline

llm = HuggingFacePipeline(
    model_id="google/flan-t5-large",
    task="text2text-generation"
)

qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever(
        search_kwargs={'k': 3}
    )
)
```

#### 4. Ask Questions
```python
query = "What is reinforcement learning?"
response = qa_chain.invoke(query)
print(response['result'])
```

### With Gradio Web Interface
```python
import gradio as gr

def chat(question):
    return qa_chain.invoke(question)['result']

app = gr.Interface(
    fn=chat,
    inputs="text",
    outputs="text",
    title="InsightGPT: Your Private RAG Chatbot"
)

app.launch(share=True)
```

## Project Files

| File | Purpose |
|------|---------|
| `Insightgpt.ipynb` | Complete RAG implementation with all features |
| `requirements.txt` | Python dependencies |
| `README.md` | This file |

## Results & Performance

### Tested Configurations

| Model | Accuracy | Speed | Notes |
|-------|----------|-------|-------|
| FLAN-T5-small | Good | Fast | Lightweight, good for quick responses |
| FLAN-T5-large | Very Good | Medium | Balanced accuracy and speed |
| FLAN-T5-xl | Excellent | Slow | Best answers, but resource-intensive |

### Example Q&A

**Question:** "What is reinforcement learning?"
**Retrieved Chunks:** [3 most relevant sections from document]
**Answer:** "Reinforcement learning is a machine learning paradigm where an agent learns to make decisions by interacting with an environment and receiving rewards..."

### Known Limitations

1. **Token Length:** Long context may trigger warnings. Mitigation: reduce chunk size or k value
2. **Answer Completeness:** May need prompt engineering for longer answers
3. **Hallucination:** Rare but possible if retrieval is weak. Add: "If answer not in context, say 'I don't know'"
4. **Model Size:** FLAN-T5-XL requires significant GPU memory

## Key Learnings

✅ **RAG Pipeline:** End-to-end document Q&A system
✅ **LangChain:** Framework for connecting LLMs, retrievers, and prompts
✅ **FAISS:** Efficient semantic search at scale
✅ **Embedding Models:** Converting text to meaningful vectors
✅ **Hugging Face:** Access to state-of-the-art open models
✅ **Web Deployment:** Gradio for quick UI prototyping
✅ **Production Considerations:** Caching, error handling, monitoring

## Interview Explanation

> "InsightGPT is a Retrieval-Augmented Generation chatbot that grounds answers in user-provided documents. I implemented the full RAG pipeline using LangChain, which orchestrates document loading, chunking, embedding generation, and retrieval. For embeddings, I used Sentence Transformers to convert text chunks into semantic vectors stored in FAISS for efficient similarity search. When users ask questions, the system retrieves the top-k most relevant chunks and passes them to FLAN-T5 LLM for context-grounded answer generation. I also built a Gradio web interface for easy interaction. The system avoids LLM hallucinations by only generating answers based on document content."

## Future Improvements

- [ ] Multi-document support (process entire directories)
- [ ] Conversation history and context retention
- [ ] Custom prompt templates for different use cases
- [ ] Streaming responses for real-time feedback
- [ ] Cost optimization (smaller models, batching)
- [ ] Add confidence scores to answers
- [ ] Deploy to cloud (Hugging Face Spaces, Streamlit Cloud)
- [ ] Fine-tune embedding model for domain-specific content

## Potential Use Cases

- **Research Assistant:** Answer questions from academic papers
- **Customer Support:** Instant answers from documentation
- **Knowledge Base:** Search large policy/manual documents
- **Legal Document Analysis:** Q&A on contracts/regulations
- **Medical Information:** Answer health questions from medical literature

## Author

**Najeetha Banu**
- M.Tech in AI & Decision Sciences, Manipal Institute of Technology
- Interested in LLMs, RAG systems, and Generative AI
- 10-month internship at SABIC (Data Science)

## Contact

📧 Email: najeetha2002@gmail.com
🔗 LinkedIn: [https://linkedin.com/in/najeetha-banu](https://www.linkedin.com/in/najeetha-banu-37314820a/)
🐙 GitHub: https://github.com/najeetha-banu



---

*Project completed: June 2026*
*For questions, collaborations, or improvements, feel free to reach out!*
