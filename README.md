# Diabetes Risk Assessment Agent

An AI-powered assistant that answers diabetes-related questions and provides educational risk estimates using three main sources: a Neo4j knowledge graph, diabetes documents searched through ChromaDB, and a trained XGBoost model.

The agent is built with LangGraph and uses Google Gemini to understand user questions, select the appropriate tools, and generate evidence-based responses.

The project provides a Streamlit graphical user interface (GUI). Docker Compose runs the application and its Neo4j database together, while a one-time initialization service imports the knowledge graph and builds the ChromaDB document index.


## Main Features

- **AI Agent:** Built with LangGraph to manage conversations and decide which action to take.
- **Knowledge Graph:** Uses Neo4j to retrieve information about diabetes symptoms, risk factors, screening tests, and relationships between conditions.
- **Document Retrieval (RAG):** Searches 10 diabetes-related PDF documents through ChromaDB and returns relevant passages with their source file and page number.
- **ML Risk Prediction:** Uses trained XGBoost models to estimate diabetes risk from 8 health-related input values.
- **Missing Input Collection:** Asks the user for missing information before running an ML prediction. BMI can be calculated from weight and height.
- **Source-based Answers:** Generates responses using retrieved information, with numbered citations and notes about information that was not found.
- **Input Validation:** Validates tool inputs and handles tool errors without crashing the agent.
- **Safety Checks:** Includes keyword checks for urgent symptoms in English and Arabic, and handles diagnosis or treatment requests appropriately.
- **Activity Logging:** Records agent steps in `logs/agent_log.jsonl`.

## System Architecture

The system combines an AI agent with three main tools: a knowledge graph, a document retrieval pipeline, and an ML prediction module.

```mermaid
flowchart LR
    User["User / Streamlit GUI"] --> Agent["LangGraph Agent"]
    Agent <--> LLM["Google Gemini"]
    Agent --> KG["Knowledge Graph Tool"]
    Agent --> RAG["Document Search Tool"]
    Agent --> ML["ML Risk Prediction Tool"]
    KG --> Neo4j[("Neo4j")]
    RAG --> Chroma[("ChromaDB")]
    PDFs["PDF Documents"] -. "Ingestion" .-> Chroma
    CSV["Graph CSV Files"] -. "Import" .-> Neo4j
    ML --> Models["Trained XGBoost Models"]
```

### Docker Deployment Architecture

Docker Compose coordinates three services:

- **`app`**: runs the Streamlit interface and LangGraph agent.
- **`neo4j`**: runs Neo4j 5 and stores the knowledge graph.
- **`initialize-data`**: imports the graph CSV files into Neo4j and ingests the PDF documents into ChromaDB before the application starts.

The application connects to Neo4j through the internal Compose hostname `neo4j`, not `localhost`. ChromaDB is embedded in the Python application and persisted in a named Docker volume.

| Component | Responsibility |
|---|---|
| `agent/` | LangGraph workflow, LLM interaction, tool execution, final answers, prompts, and logging |
| `knowledge_graph/` | Neo4j connection, schema, data import, and graph queries |
| `rag/` | PDF loading, chunking, embeddings, ChromaDB storage, and retrieval |
| `ml/` | ML prediction functions, model configuration, and trained models |
| `data/` | Source documents and datasets |
| `neo4j/data/` | Knowledge graph nodes and relationships |

The three tools are implemented as Python functions. `agent/tools.py` provides their wrappers, while `agent/tool_node.py` handles their execution through a shared tool node.

## Agent Workflow

The agent does not call every tool for every question. Gemini decides which action is appropriate based on the user's request and the available information.

```mermaid
flowchart TD
    A["User Question"] --> B{"Urgent Symptoms?"}
    B -- Yes --> F["Final Response"]
    B -- No --> C["Gemini Selects an Action"]

    C --> D{"Selected Action"}
    D -- "Graph Query" --> G["Query Neo4j"]
    D -- "Document Search" --> H["Search ChromaDB"]
    D -- "Risk Prediction" --> I{"All Required Inputs Available?"}
    D -- "Missing Information" --> Q["Ask the User"]
    D -- "Finish" --> F

    I -- No --> Q
    I -- Yes --> M["Run ML Prediction"]

    G --> R["Add Tool Result to Agent State"]
    H --> R
    M --> R

    R --> J{"Continue or Finish?"}
    J -- Continue --> C
    J -- Finish --> F

    Q --> W["Wait for User Reply"]
    W --> C

    F --> Z["Answer with Sources and Disclaimer"]
```

### How It Works

Based on the implementation in `agent/graph.py`, `llm_node.py`, `tool_node.py`, and `final_node.py`:

1. The user submits a question, and the agent starts processing it.
2. The safety module checks for urgent symptom-related wording before normal processing.
3. Gemini analyzes the question and selects one action at a time.
4. Depending on the question, the agent can query Neo4j, search the PDF documents, request missing information, or run an ML prediction.
5. Tool results are added to the agent state and can be used in the next step.
6. The agent can continue processing until it has enough information or reaches the maximum of 5 iterations.
7. The final response is generated using the available evidence, with citations, retrieval notes, and an educational disclaimer.

For ML requests, `ml_inputs.gate` collects and validates the required values. It can calculate BMI from weight and height. If information is missing or invalid, the agent asks the user instead of filling in default values.

The agent also supports follow-up messages when it is waiting for additional user information.

## Knowledge Graph

The project uses Neo4j to represent diabetes-related information and the relationships between different medical concepts.

The graph currently contains **44 nodes and 44 relationships**, imported from:

- `neo4j/data/nodes.csv`
- `neo4j/data/relationships.csv`

### Node Categories

| Node Label | Count | Examples |
|---|---:|---|
| `Condition` | 15 | Type 1 diabetes, Prediabetes, DKA, Stroke |
| `Symptom` | 14 | Increased urination, Excessive thirst, Fruity-smelling breath |
| `RiskFactor` | 8 | Genetic factors, Infection, Stress |
| `ScreeningTest` | 7 | A1C test, Autoantibody test, C-peptide test |

### Relationship Types

| Relationship | From → To | Count |
|---|---|---:|
| `HAS_SYMPTOM` | Condition → Symptom | 15 |
| `HAS_RISK_FACTOR` | Condition → RiskFactor | 8 |
| `TESTED_BY` | Condition → ScreeningTest | 9 |
| `CAN_LEAD_TO` | Condition → Condition | 10 |
| `ASSOCIATED_WITH` | Condition → Condition | 2 |

### Example Graph Relationships

```mermaid
flowchart LR
    Pre["Prediabetes"] -- CAN_LEAD_TO --> T2["Type 2 Diabetes"]
    T1["Type 1 Diabetes"] -- HAS_SYMPTOM --> S["Increased Urination"]
    T1 -- HAS_RISK_FACTOR --> R["Parent or Sibling with Type 1 Diabetes"]
    T1 -- TESTED_BY --> T["A1C Test"]
    T1 -- CAN_LEAD_TO --> DKA["Diabetic Ketoacidosis"]
```

These examples are based on the graph CSV files.

Each relationship includes source information such as `source_document`, `source_page`, and `supporting_evidence`. Some relationships are marked `[VERIFY]` and are treated as unverified by the agent. For example, the Type 1 Diabetes → A1C Test relationship is marked for verification.

### Importing and Querying the Graph

The graph can be populated using:

```powershell
python -m knowledge_graph.populate
```

The import script validates the CSV files, creates uniqueness constraints, and uses `UNWIND` and `MERGE` to import the data.

The query function is available in `knowledge_graph/queries.py`:

```python
query_diabetes_graph(condition, query_type)
```

Supported query types include:

- `symptoms`
- `risk_factors`
- `screening_tests`
- `overview`

The Cypher queries are predefined and read-only. The LLM does not generate or execute arbitrary Cypher queries.

The graph query tool can return statuses such as `ok`, `no_data`, `not_found`, `ambiguous`, `invalid_input`, and `error`.

## RAG Pipeline

The Retrieval-Augmented Generation (RAG) component allows the agent to search diabetes-related PDF documents and use relevant passages when answering questions.

### Retrieval Process

1. **Document Loading:** `rag/ingestion.py` reads PDF documents from `data/rag/documents/` using pypdf.
2. **Text Chunking:** `rag/chunking.py` cleans and splits the extracted text into chunks of approximately 800 characters with 100 characters of overlap.
3. **Embeddings:** `rag/embeddings.py` uses ChromaDB's default embedding function.
4. **Vector Storage:** The generated chunks are stored in a persistent ChromaDB collection named `diabetes_docs`.
5. **Retrieval:** `rag/retrieval.py` searches for relevant chunks based on the user's question.
6. **Relevance Check:** The agent checks whether retrieved passages contain important terms from the query before using them as evidence.

Each retrieved chunk includes metadata such as the source PDF name and page number.

The final response uses the retrieved passages as evidence and references them through numbered citations.

### Building the Document Index

```powershell
python -m rag.ingestion
```

The first run may download the default embedding model and therefore requires an internet connection.

## Machine Learning Module

The ML component uses XGBoost for binary classification to estimate whether the supplied health values are associated with a higher or lower diabetes risk according to the trained model.

### Input Features

The prediction model uses 8 features:

| Feature | Description |
|---|---|
| `age` | Age |
| `gender` | Gender |
| `hypertension` | Hypertension status |
| `heart_disease` | Heart disease status |
| `smoking_history` | Smoking history |
| `bmi` | Body Mass Index |
| `HbA1c_level` | HbA1c level |
| `blood_glucose_level` | Blood glucose level |

### Available Experiments

Two model experiments are available under `ml/models/`:

| Experiment | Features | Test Precision | Test Recall | Test ROC-AUC |
|---|---|---:|---:|---:|
| `full_features` | All 8 features | 0.757 | 0.780 | 0.979 |
| `without_lab_features` | Without HbA1c and glucose | 0.213 | 0.785 | 0.834 |

The metrics are taken from `ml/evaluation/feature_experiment_comparison.csv`.

Each model has its own metadata file containing information such as the feature columns and decision threshold. The default experiment is `full_features`.

The experiment can be changed through the `ML_EXPERIMENT` environment variable.

### Prediction Flow

```mermaid
flowchart TD
    A["Risk Assessment Request"] --> B["Collect Input Values"]
    B --> C{"Inputs Complete and Valid?"}
    C -- No --> D["Ask for Missing Information"]
    D --> B
    C -- Yes --> E["ML Prediction Module"]
    E --> F["Load Trained XGBoost Model"]
    F --> G["Generate Prediction"]
    G --> H["Return Result to Agent"]
    H --> I["Generate Final Response"]
```

The prediction function can also be used independently:

```python
from ml.predict import predict_diabetes_risk

result = predict_diabetes_risk({
    "age": 50,
    "gender": "Male",
    "hypertension": 0,
    "heart_disease": 0,
    "smoking_history": "never",
    "bmi": 27.5,
    "HbA1c_level": 5.8,
    "blood_glucose_level": 120,
})
```

The function returns information including the prediction, prediction label, probability, threshold, experiment, and feature columns.

The agent adds additional information such as `risk_category`, `score`, and `inputs_used`.

**Important:** The model has not been clinically validated. It was trained using a single dataset, and its predictions should not be interpreted as medical diagnoses.

## Project Structure

```text
Diabetes-Risk-Assessment-Agent/
│
├── agent/                 # LangGraph agent and workflow
│   ├── graph.py           # Agent graph and routing
│   ├── state.py           # Agent state
│   ├── llm_node.py        # Gemini decision-making
│   ├── tool_node.py       # Tool execution
│   ├── final_node.py      # Final response generation
│   ├── tools.py           # Tool definitions and wrappers
│   ├── grounding.py       # Evidence and citations
│   ├── prompts.py         # Agent prompts
│   ├── safety.py          # Safety checks
│   ├── cli.py             # Command-line development interface
│   └── tests/             # Agent tests
│
├── knowledge_graph/       # Neo4j connection, import, and queries
│
├── neo4j/
│   └── data/              # Graph nodes and relationships CSV files
│
├── rag/                   # PDF ingestion, chunking, embeddings, retrieval
│
├── data/
│   ├── rag/documents/     # Source PDF documents
│   └── ml/                # Additional datasets
│
├── ml/                    # Prediction functions and trained models
│
├── config/                # Project configuration
│
├── tests/                 # Additional tests
│
├── logs/                  # Agent execution logs
│
├── Dockerfile              # Builds the application image
├── docker-compose.yml      # Coordinates app, Neo4j, and initialization
├── requirements.txt
├── .env.example
└── README.md
```

Some files and directories may vary depending on the Git branch and locally generated artifacts.

## Installation and Setup

### Recommended: Run with Docker Compose

#### Requirements

- Docker Desktop with the Docker Engine running.
- A Google Gemini API key.
- Git, if you are cloning the repository.

#### 1. Clone the Repository

```powershell
git clone <repository-url>
cd Diabetes-Risk-Assessment-Agent
```

Run the following commands from the directory containing `Dockerfile` and `docker-compose.yml`.

#### 2. Create the Environment File

```powershell
Copy-Item .env.example .env
```

Edit `.env` and provide your values:

```env
GOOGLE_API_KEY=your_google_api_key
GENERATION_MODEL_NAME=gemini-3.5-flash-lite

NEO4J_URI=bolt://neo4j:7687
NEO4J_USERNAME=neo4j
NEO4J_PASSWORD=
NEO4J_DATABASE=neo4j
```

Use `bolt://neo4j:7687` for the application running inside Docker Compose. The hostname `neo4j` is the Neo4j service name on the Compose network. Do not use `localhost` for the app-to-database connection.

Keep `.env` private. It contains credentials and must not be committed or pushed to GitHub. Commit `.env.example` instead.

#### 3. Build and Start the Project

```powershell
docker compose up --build
```

Docker Compose builds the application image, starts Neo4j, runs the data initialization service, and starts the Streamlit application after its dependencies are ready.

The first startup can take longer because Docker must download images and Python dependencies. RAG initialization may also download the embedding model, so an internet connection is required.

#### 4. Open the Services

- **Streamlit application:** http://localhost:8501
- **Neo4j Browser:** http://localhost:7474

Use the Neo4j username and password configured in `.env` to sign in to Neo4j Browser.

#### 5. Stop the Project

Press `Ctrl+C` in the terminal, then run:

```powershell
docker compose down
```

This stops and removes the containers and Compose network but preserves named volumes, including Neo4j data and the ChromaDB index.

To remove the persisted volumes as well:

```powershell
docker compose down -v
```

**Warning:** `docker compose down -v` permanently deletes data stored in Compose volumes. Use it only when you intentionally want to reset the local database and persisted application data.

#### 6. Useful Docker Commands

```powershell
docker compose ps
docker compose logs -f app
docker compose logs -f neo4j
```

Run data initialization manually:

```powershell
docker compose run --rm initialize-data
```

Rebuild and restart after changing application code or dependencies:

```powershell
docker compose up --build
```

### ML Model Artifacts

The application requires trained model files under `ml/models/` for ML risk predictions. If these files are not included in the repository, the ML prediction feature will remain unavailable until the models are generated or supplied.

If the training files are available in your checkout, run:

```powershell
docker compose run --rm app python -m ml.compare_features
docker compose restart app
```

Generated model files are persisted through the configured ML models volume.

### Alternative: Local Development Without Docker

For development directly on the host machine, Python 3.10 or newer is required.

Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
pip install -r requirements.txt
pip install xgboost joblib
```

Create `.env` from `.env.example` and configure the credentials. When running the Python application directly on your computer, use:

```env
NEO4J_URI=bolt://localhost:7687
```

Start Neo4j separately, then populate the graph and build the RAG index:

```powershell
python -m knowledge_graph.populate
python -m rag.ingestion
```

The local-development setup is separate from Docker Compose. Do not use the host's `localhost` Neo4j address for the application container.

## Running and Testing

### Streamlit GUI

The recommended interface is the Streamlit application, started by Docker Compose. Open http://localhost:8501 after the services are healthy.

To run the GUI directly during local development:

```powershell
streamlit run app/streamlit_app.py
```

### Command-Line Interface

The CLI remains available for development and component testing:

```powershell
python -m agent.cli
```

The CLI supports commands such as:

- `/new` — Start a new conversation.
- `exit` or `quit` — End the session.

### Example Questions

The following questions can be used to test the assistant:

- What are the symptoms of type 1 diabetes?
- What are the risk factors for type 1 diabetes?
- How long does it take for prediabetes to develop into type 2 diabetes?
- Which screening tests are associated with diabetes?
- What are the symptoms of diabetic ketoacidosis (DKA)?
- Estimate my diabetes risk.

The agent may select different tools depending on the question.

### Running Tests

```powershell
python -m pytest agent/tests -v
python -m pytest tests/test_rag -v
```

Some tests use mock LLM responses and mock tools, while ML integration tests may require the trained models and additional dependencies.

Live tests require the `RUN_LIVE_TESTS=1` environment variable.

Additional component checks include:

```powershell
python -m agent.check_graph_coverage
```

The current development interface and the tests are intended to help validate the backend components before integrating a graphical interface.

## Technologies Used

| Technology | Role |
|---|---|
| Python | Main programming language |
| LangGraph | Agent workflow and state management |
| LangChain | LLM integration and tool schemas |
| Google Gemini | Action selection and response generation |
| Neo4j | Knowledge graph database |
| Cypher | Graph query language |
| ChromaDB | Vector database |
| pypdf | PDF text extraction |
| XGBoost | Machine learning classification |
| scikit-learn | ML preprocessing and evaluation |
| pandas | Data processing |
| joblib | Saving and loading trained models |
| Pydantic | Input validation |
| Streamlit | Graphical user interface |
| Docker | Application containerization |
| Docker Compose | Multi-service orchestration |
| pytest | Testing |

## Important Artifacts

The project uses several local and generated files.

| Artifact | Path | Purpose |
|---|---|---|
| Source PDFs | `data/rag/documents/` | Documents used by the RAG pipeline |
| Graph Nodes | `neo4j/data/nodes.csv` | Knowledge graph node data |
| Graph Relationships | `neo4j/data/relationships.csv` | Knowledge graph relationship data |
| ChromaDB Database | `rag/chroma_db/` | Persistent vector collection |
| Full Features Model | `ml/models/full_features.joblib` | Main trained ML model |
| No-Lab Model | `ml/models/without_lab_features.joblib` | Model without laboratory features |
| Model Metadata | `ml/models/*_metadata.json` | Model configuration and evaluation information |
| Evaluation Results | `ml/evaluation/` | Model comparison and evaluation outputs |
| Agent Logs | `logs/agent_log.jsonl` | Agent execution history |
| Environment Template | `.env.example` | Required environment variable names |
| Docker Image Definition | `Dockerfile` | Builds the Python application image |
| Compose Configuration | `docker-compose.yml` | Runs the application, Neo4j, and data initialization services |
| Docker Build Exclusions | `.dockerignore` | Excludes local environments, secrets, and generated files from the build context |

Some artifacts are generated locally and are excluded from Git, including the ChromaDB database, trained models, evaluation outputs, and logs.

### Training Data

The current ML experiments use `diabetes_prediction_dataset.csv`, containing 100,000 rows and the features used by the prediction models.

In the current repository setup, the training dataset and full training code are available on the `ml` Git branch rather than the main branch.

The checked-in `data/ml/cdc_diabetes.csv` is a separate dataset and is not used by the current prediction pipeline.

### Regenerating the ML Models

If the required training files are available on the `ml` branch, they can be restored using:

```powershell
git checkout ml -- ml/preprocessing.py ml/train.py ml/compare_features.py ml/diabetes_prediction_dataset.csv ml/requirements.txt
```

Install the training dependencies:

```powershell
pip install -r ml/requirements.txt
```

Then run:

```powershell
python -m ml.compare_features
```

This generates the two model experiments and their metadata under `ml/models/`.

Use compatible dependency versions when loading previously saved models.

## Limitations and Future Development

- The project is intended for educational purposes and does not provide medical diagnoses or treatment recommendations.
- The ML model was trained on one dataset and has not been clinically validated.
- The Knowledge Graph currently contains a limited number of nodes and relationships.
- Some diabetes-related information may not be available in the graph and may require document retrieval.
- Document retrieval quality depends on the available PDF documents and the relevance filtering process.
- Final answer quality depends partly on the Gemini model.
- The training code and dataset are maintained on a separate Git branch.
- Docker Compose provides a convenient local deployment. Production deployment still requires environment-specific configuration, secret management, monitoring, and operational hardening.
