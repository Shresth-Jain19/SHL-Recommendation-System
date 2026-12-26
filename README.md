# SHL Assessment Recommendation System

![SHL Recommender](https://img.shields.io/badge/AI-Powered-brightgreen) ![Python](https://img.shields.io/badge/Python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-Latest-009688) ![ChromaDB](https://img.shields.io/badge/ChromaDB-Latest-purple)

An AI-powered system for recommending SHL assessments based on job descriptions, using vector search and natural language processing.

## 🚀 Features

- **Natural Language Search**: Enter job descriptions in plain text format
- **URL Parsing**: Automatically extract relevant details from job posting URLs
- **Vector Similarity**: Find the most semantically relevant assessments
- **User-Friendly Interface**: Clean Streamlit frontend for easy interaction
- **API Access**: Fully documented FastAPI backend for programmatic access

## 📊 Evaluation Results

These scores come from **one test query**, so they show how the system behaves on a single example. They are not a measure of overall accuracy.

**Test query:** "I am hiring for Java developers who can also collaborate effectively with my business teams. Looking for an assessment(s) that can be completed in 40 minutes."

The recommendations were compared with a predefined list of 8 relevant assessments. Names were matched with fuzzy matching at an 80% threshold, to allow for small differences in spelling.

| Top K | Relevant results returned | Recall | Precision |
|---|---|---|---|
| 3 | 3 of 3 | 0.375 | 1.0 |
| 5 | 5 of 5 | 0.625 | 1.0 |
| 10 | 7 of 10 | 0.875 | 0.7 |

- **Recall:** the share of the 8 relevant assessments that were returned. With only 3 results, the highest possible recall is 0.375.
- **Precision:** the share of returned assessments that were relevant.

`evaluation/evaluate.py` also defines a second text query and a job URL query. Their results are not included here.

## 🔧 Technology Stack

- **Backend**: FastAPI, ChromaDB, Sentence-Transformers
- **NLP**: Google's Gemini AI for URL parsing and context understanding
- **Vector Search**: ChromaDB with MPNet embeddings
- **Frontend**: Streamlit with responsive design
- **Data**: Curated SHL assessment catalog

## 📋 Prerequisites

- Python 3.11+
- Google Gemini API key

## 💻 Installation

1. Clone the repository
   ```bash
   git clone https://github.com/Shresth-Jain19/SHL-Recommendation-System
   cd SHL-Recommendation-System
   ```

2. Install dependencies
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your API key
   ```bash
   echo "GEMINI_API_KEY=your_api_key_here" > .env
   ```

4. Build the vector database
   ```bash
   python build_chroma_db.py
   ```

## 🏃‍♂️ Running the Application

1. Start the API server
   ```bash
   uvicorn app.main:app --reload
   ```

2. Launch the frontend (in a new terminal)
   ```bash
   streamlit run frontend/streamlit_app.py
   ```

3. Open your browser and navigate to http://localhost:8501

## 🔍 Usage

1. **Text Query**: Enter a job description or requirements in the text area
2. **URL Query**: Paste a public job posting URL for automatic analysis
3. **Configure Results**: Adjust the number of recommendations (1-10)
4. **View Recommendations**: Explore SHL assessments with direct links

## 🏗️ Architecture

```
SHL-Recommendation-System/
├── app/                     # Backend application code
│   ├── data_loader.py       # Loads and preprocesses SHL assessment data
│   ├── embeddings.py        # Embedding utilities for semantic search
│   ├── gemini_utils.py      # Google Gemini API integration and prompt handling
│   ├── main.py              # FastAPI application with /recommend endpoint
│   └── recommender.py       # Core logic for retrieving and ranking recommendations
│
├── data/                    # Local data storage
│   ├── chroma_db/           # ChromaDB vector database files
│   └── SHL_RAW.json         # Raw assessment catalog from SHL
│
├── frontend/                # Streamlit UI for interactive usage
│   └── streamlit_app.py     # Frontend interface for querying and viewing results
│
├── build_chroma_db.py       # One-time script to embed SHL data into ChromaDB
├── requirements.txt         # Python dependencies
└── .env                     # API keys and environment variables
```

## 🧠 Implementation Details

- **Vector Database**: Assessment descriptions are encoded using the MPNet model and stored in ChromaDB for semantic search
- **Query Processing**: Job descriptions are analyzed semantically to extract key skills and requirements
- **URL Processing**: Gemini AI parses job URLs to extract relevant information for assessment matching
- **Top-K Search**: Cosine similarity between query and assessment embeddings determines the best matches

---

Built with ❤️ by Shresth Jain

