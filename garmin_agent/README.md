# Garmin Analytics Agent

A conversational AI agent that ingests your Garmin training data into a Memgraph graph database and lets you query it with natural language via a Streamlit chat interface.

## Stack

| Layer | Technology |
|---|---|
| LLM | Anthropic Claude (claude-sonnet-5-5) |
| Agent | LangGraph |
| Graph DB | Neo4j Desktop (native Mac) |
| Data ingestion | garminconnect / CSV |
| UI | Streamlit |

## Setup

### 1. Prerequisites

- Python 3.11+
- [Poetry](https://python-poetry.org/docs/#installation)
- Docker

### 2. Install dependencies

```bash
cd garmin_agent
poetry install
```

### 3. Configure environment

```bash
cp .env.example .env
# Edit .env and fill in your credentials
```

### 4. Start Neo4j

Download and install **Neo4j Desktop** from [neo4j.com/download](https://neo4j.com/download/) (free, native Mac ARM build).

1. Open Neo4j Desktop → Create a new project → Add a local DBMS
2. Set a password, start the DBMS
3. Copy the password into your `.env` as `NEO4J_PASSWORD`

Neo4j Browser is available at `http://localhost:7474`.

### 5. Ingest data

**From Garmin Connect API (recommended):**
```bash
poetry run python scripts/ingest.py --days 730
```

**From CSV export:**
1. Go to Garmin Connect → Activities → Export CSV
2. Run:
```bash
poetry run python scripts/ingest.py --csv path/to/Activities.csv
```

**With seed/test data (no Garmin account needed):**
```bash
poetry run python scripts/seed_test_data.py
```

### 6. Launch the UI

```bash
poetry run streamlit run ui/app.py
```

### 7. Ask from the terminal (optional)

Runs the same agent without Streamlit, which is handy for debugging:

```bash
poetry run python scripts/ask.py "How many runs did I do last month?"   # one question
poetry run python scripts/ask.py                                        # interactive prompt
poetry run python scripts/ask.py -d "..."                               # show plan, Cypher queries and results per step
poetry run python scripts/ask.py -v "..."                               # also show INFO logs
```

Errors print a full traceback, including which agent node failed.

## Usage

Open `http://localhost:8501` and ask questions like:

- *"How has my VO2 max trended this year?"*
- *"Am I overtraining? Show me my last 8 weeks of load."*
- *"How does my running efficiency vary with my cadence?"*
- *"Which training weeks led to my biggest VO2 max gains?"*
- *"Does swimming have any impact on my VO2 Max?"*
- *"What was my average pace in the 4 weeks before my 5K PR?"*

You can also use the sidebar to sync data and browse pre-built charts in the Data Panel.

## Running Tests

```bash
poetry run pytest tests/test_ingestion.py tests/test_agent_nodes.py -v
```

Graph integration tests require a running Memgraph instance:
```bash
MEMGRAPH_HOST=localhost poetry run pytest tests/ -v
```

## Project Structure

```
garmin_agent/
├── ingestion/          # Garmin API client, CSV loader, field normalizer
├── graph/              # Memgraph connection, schema, loader, query library
├── agent/              # LangGraph state machine (planner → cypher → query → analyzer)
├── ui/                 # Streamlit app and chart components
├── scripts/            # CLI ingestion and test data seeding
└── tests/              # Unit and integration tests
```
