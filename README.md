# SHL Assessment Recommendation System

![SHL Recommender](https://img.shields.io/badge/AI-Powered-brightgreen) ![Python](https://img.shields.io/badge/Python-3.11+-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-Latest-009688) ![ChromaDB](https://img.shields.io/badge/ChromaDB-Latest-purple)

An AI-powered system for recommending SHL assessments based on job descriptions, using vector search and natural language processing.

## 🚀 Features

- **Natural Language Search**: Enter job descriptions in plain text format
- **URL Parsing**: Automatically extract relevant details from job posting URLs
- **Vector Similarity**: Find the most semantically relevant assessments
- **User-Friendly Interface**: Clean Streamlit frontend for easy interaction
- **API Access**: Fully documented FastAPI backend for programmatic access

## 📊 Evaluation

The search is scored on 25 hiring queries. For each one, `evaluation/queries.json` lists the assessments that should come back (115 in total). Results are matched on assessment URL, and each correct assessment counts once.

| Method | What it does |
|---|---|
| `mpnet-200` | The search the app uses: MPNet embeddings, descriptions cut at 200 characters |
| `mpnet-full` | The same, with full descriptions |
| `bm25-200`, `bm25-full` | Keyword search without embeddings, as a baseline |

### Results

| Method | Recall@3 | Recall@5 | Recall@10 | Precision@3 | First correct result (mean reciprocal rank) |
|---|---|---|---|---|---|
| `mpnet-200` (the app) | 0.531 | 0.702 | 0.846 | 0.653 | 0.868 |
| `mpnet-full` | 0.468 | 0.664 | 0.818 | 0.587 | 0.781 |
| `bm25-200` | 0.535 | 0.686 | 0.861 | 0.720 | 0.904 |
| `bm25-full` | 0.542 | 0.711 | 0.802 | 0.720 | 0.850 |

- **MPNet and keyword search are effectively tied.** Recall@10 differs by 0.014, well within the noise for 25 queries (95% bootstrap interval for the difference: -0.13 to +0.09).
- **They fail on different queries.** MPNet finds 9 of 12 relevant assessments for "Java developers who can also collaborate", against 3 for keyword search. For "Executive assistant who uses Word, Excel and PowerPoint", MPNet finds 1 of 10, against 8: it returns administrative job tests and misses the named tools.
- **Full descriptions did not help MPNet.** It scored lower on every measure than with the 200-character cut, though most of those gaps are also within the noise.
- **Next step to test:** combining both rankings, since their mistakes differ.

All scores: [evaluation/results.md](evaluation/results.md)

```bash
pip install -r evaluation/requirements.txt
python evaluation/evaluate.py
```

**LLM explanations:** `evaluation/llm_eval.py` asks one or more LLMs to explain the top 3 results using only the catalog text. A person then scores each reason for relevance and grounding without seeing which model wrote it. The report compares quality, consistency between runs, format errors, speed and tokens. Instructions are at the top of the file. It has not been run with real models yet, so there are no LLM scores to report.

**Limits**
- 25 queries is a small set, so small differences between methods may not mean much.
- Many queries use words that appear in assessment names, which favors keyword search.
- The app does not filter by duration, so a time limit in a query is not enforced.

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
├── evaluation/              # Labelled queries, search scoring and LLM comparison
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

