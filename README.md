# 🔍 Vector Space Model — Search Engine
### Text Analysis & Natural Language Processing Assignment

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google-Colab-F9AB00?logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![NLP](https://img.shields.io/badge/NLP-TF--IDF%20%7C%20Cosine%20Similarity-purple)

---

## 📌 Overview

This project implements a **Vector Space Model (VSM)** based search engine **from scratch** — without using any NLP libraries like scikit-learn or NLTK. It is built as part of the *Text Analysis & Natural Language Processing* course assignment.

The engine:
- Indexes a corpus of 10 documents
- Converts text into **TF-IDF vectors**
- Accepts any user query and returns **ranked results** using **Cosine Similarity**
- Generates **4 visualisations** to explain the model

---

## 📂 Repository Structure

```
vsm-search-engine/
│
├── vsm_search_engine.ipynb     # Main Jupyter Notebook (run this!)
├── README.md                   # This file
│
└── outputs/                    # Generated after running the notebook
    ├── vsm_heatmap.png             # TF-IDF weight matrix heatmap
    ├── vsm_similarity_matrix.png   # Document-document cosine similarity
    ├── vsm_search_results.png      # Ranked search results bar chart
    └── vsm_idf_distribution.png    # IDF distribution chart
```

---

## 🧠 What is the Vector Space Model?

The **Vector Space Model** is a mathematical framework used in Information Retrieval where:

- Every **document** is represented as a vector in an N-dimensional space (one dimension per unique term)
- Every **query** is converted into the same vector space
- **Similarity** between a query and a document is measured using the **cosine** of the angle between their vectors

### Pipeline

```
Raw Text → Preprocessing → TF Computation → IDF Computation → TF-IDF Vectors → Cosine Similarity → Ranked Results
```

---

## 📐 Key Formulas

| Formula | Expression | Purpose |
|---|---|---|
| Term Frequency | `TF(t, d) = log(1 + count(t, d))` | How often term appears in a doc |
| Inverse Document Frequency | `IDF(t) = log(N / df(t))` | How rare the term is across corpus |
| TF-IDF Weight | `w(t, d) = TF(t, d) × IDF(t)` | Final term weight in document vector |
| Cosine Similarity | `sim(q, d) = (q · d) / (‖q‖ × ‖d‖)` | Similarity score between query & doc |

---

## 🚀 Getting Started

### Option 1 — Google Colab (Recommended, zero setup)

1. Open [Google Colab](https://colab.research.google.com)
2. Click **File → Upload notebook**
3. Upload `vsm_search_engine.ipynb`
4. Click **Runtime → Run all** or press `Ctrl + F9`

### Option 2 — Jupyter Notebook (Local)

**Prerequisites:**
```bash
pip install notebook matplotlib numpy pandas
```

**Run:**
```bash
git clone https://github.com/your-username/vsm-search-engine.git
cd vsm-search-engine
jupyter notebook vsm_search_engine.ipynb
```

Then go to **Kernel → Restart & Run All**.

---

## 📓 Notebook Walkthrough

The notebook is divided into **10 clear steps**:

| Step | Title | Description |
|---|---|---|
| 1 | Import Libraries | `math`, `re`, `collections`, `matplotlib`, `numpy` |
| 2 | Define Corpus | 10 documents across ML, NLP, IR, CV, and DB topics |
| 3 | Text Preprocessing | Lowercase → remove punctuation → tokenise → filter stopwords |
| 4 | Term Frequency (TF) | Log-normalised TF with live demo output |
| 5 | Inverse Document Frequency (IDF) | Shows most and least informative terms |
| 6 | TF-IDF Vectors | Builds document vectors, shows top terms per document |
| 7 | Cosine Similarity | Formula implementation + correctness test |
| 8 | VSMSearchEngine Class | Full object-oriented search engine |
| 9 | Sample Queries | 4 pre-built queries + your own custom query cell |
| 10 | Visualisations | 4 charts generated and saved as PNG files |

---

## 🔎 Running a Query

Inside the notebook, find **Step 9** and modify the custom query cell:

```python
# ✏️ YOUR OWN QUERY — Change the text below and run!
my_query = "your query here"
engine.display_results(my_query, top_k=5)
```

**Example output:**
```
============================================================
 QUERY: "machine learning algorithms"
============================================================

  #1  [D1] Introduction to Machine Learning
       Score: 0.8821  |██████████████████████████████|
       Machine learning is a subset of artificial intelligence...

  #2  [D8] Supervised and Unsupervised Learning
       Score: 0.5234  |████████████████░░░░░░░░░░░░░░|
       Supervised learning trains models on labelled data...

  #3  [D9] Text Classification and Sentiment Analysis
       Score: 0.4102  |████████████░░░░░░░░░░░░░░░░░░|
       Text classification assigns predefined categories...
============================================================
```

---

## 📊 Visualisations

After running the notebook, four charts are saved automatically:

### 1. TF-IDF Weight Heatmap
Shows the TF-IDF weight matrix — documents (rows) × top terms (columns). Deeper blue = higher weight.

### 2. Document–Document Cosine Similarity Matrix
A 10×10 grid showing how similar each pair of documents is. Useful to spot topically related documents.

### 3. Ranked Search Results Bar Chart
Horizontal bar chart of cosine similarity scores for a query — visually shows ranking.

### 4. IDF Distribution
Side-by-side comparison of highest IDF (rare, informative) vs lowest IDF (common, weak) terms.

---

## 🏗️ VSMSearchEngine — Class API

```python
# Initialise and index the corpus
engine = VSMSearchEngine(corpus)

# Search and get results as a list of dicts
results = engine.search(query="machine learning", top_k=5)

# Search and pretty-print results to console
engine.display_results(query="neural networks", top_k=5)
```

Each result dictionary contains:
```python
{
    'rank'  : 1,
    'doc_id': 'D1',
    'title' : 'Introduction to Machine Learning',
    'score' : 0.8821,        # cosine similarity score
    'text'  : '...'          # original document text
}
```

---

## 📚 Document Corpus

| ID | Title | Topic |
|---|---|---|
| D1 | Introduction to Machine Learning | ML Basics |
| D2 | Deep Learning and Neural Networks | Deep Learning |
| D3 | Natural Language Processing Basics | NLP |
| D4 | Information Retrieval and Search Engines | IR |
| D5 | Vector Space Model in Text Analysis | VSM |
| D6 | Database Management Systems | Databases |
| D7 | Computer Vision and Image Processing | CV |
| D8 | Supervised and Unsupervised Learning | ML Methods |
| D9 | Text Classification and Sentiment Analysis | NLP/ML |
| D10 | Clustering Algorithms and Data Mining | Unsupervised |

---

## ⚖️ Advantages & Limitations

### ✅ Advantages
- Simple, interpretable, and explainable
- No labelled training data required
- Efficient with sparse vector storage
- Works well for keyword-based queries
- Language-agnostic

### ⚠️ Limitations
- Ignores word order — "dog bites man" = "man bites dog"
- Synonyms treated as unrelated terms
- Cannot capture semantic meaning or context
- Modern approaches (Word2Vec, BERT) overcome these limitations

---

## 🛠️ Built With

| Library | Purpose |
|---|---|
| `math` | TF, IDF, cosine calculations |
| `re` | Regular expression text cleaning |
| `collections` | `Counter` for term frequency, `defaultdict` for IDF |
| `matplotlib` | All 4 visualisation charts |
| `numpy` | Matrix construction for heatmap |
| `pandas` | (optional) tabular display |

> ⚡ **No external NLP libraries used** — everything is implemented from scratch.

---

## 📖 References

- Salton, G. & McGill, M.J. (1983). *Introduction to Modern Information Retrieval*. McGraw-Hill.
- Manning, C.D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval*. Cambridge University Press. ([Free online](https://nlp.stanford.edu/IR-book/))
- Jurafsky, D. & Martin, J.H. (2023). *Speech and Language Processing* (3rd ed.). ([Free online](https://web.stanford.edu/~jurafsky/slp3/))

---
---

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<div align="center">
  <sub>Built from scratch for the Text Analysis & NLP assignment · No black boxes, just math 📐</sub>
</div>
