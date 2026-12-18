# Garmin Analytics Agent — Project Specification

> **Purpose:** This document is a reference spec for Claude Code to use when helping build the Garmin Analytics Agent. It defines architecture, data models, memory schema, agent design, and setup instructions.

---

## 1. Project Overview

Build a conversational AI agent that ingests personal Garmin running and workout data, stores it in a Memgraph graph database as structured memory, and exposes a Streamlit web UI for querying trends, surfacing insights, and performing multi-hop reasoning across training history.

**Core goals:**
- Programmatically ingest Garmin data via the unofficial `garminconnect` Python library (CSV export as fallback)
- Model workout data as a property graph in Memgraph for relationship-aware retrieval
- Use LangGraph to orchestrate an agentic loop with memory-augmented tool calls
- Power reasoning with Anthropic Claude (claude-sonnet-4-5 or claude-opus-4-5 recommended)
- Expose a Streamlit chat interface for natural-language queries

---

## 2. Intended Use Cases & Multi-Hop Reasoning Examples

The agent should be able to answer questions that require traversing multiple graph hops or correlating across time:

| Query | Hops Required |
|---|---|
| "What was my average pace 2 weeks before my PR?" | Activity → PRs → preceding Activities |
| "Which training weeks led to my biggest VO2 max gains?" | Week → Activities → MetricDeltas |
| "How does my cadence trend change after rest days?" | RestDay → FollowingActivity → CadenceMetric |
| "Show me my 3 highest training load weeks and what followed" | TrainingLoad → Week → NextWeek outcomes |
| "What's my typical pace degradation over long runs?" | LongRun → SplitSegment → PaceOverTime |
| "Compare my race-week tapers across all events" | Race → PrecedingWeeks → LoadPattern |

---

## 3. Tech Stack

| Layer | Technology | Notes |
|---|---|---|
| Language | Python 3.11+ | Use `pyproject.toml` with Poetry or `requirements.txt` |
| Agent framework | [LangGraph](https://github.com/langchain-ai/langgraph) 0.2+ | State machine-based agent orchestration |
| LLM | [Anthropic Claude](https://docs.anthropic.com) | `claude-sonnet-4-5` default; `claude-opus-4-5` for deep analysis |
| Graph DB (memory) | [Memgraph](https://memgraph.com) | In-memory graph DB, Cypher query language, Docker deployment |
| Graph ORM | [GQLAlchemy](https://github.com/memgraph/gqlalchemy) | Python OGM for Memgraph |
| Memgraph + LangChain | [langchain-memgraph](https://github.com/memgraph/langchain-memgraph) | Official Memgraph toolkit for LangGraph agents |
| Data ingestion | [garminconnect](https://github.com/cyberjunky/python-garminconnect) | Unofficial Garmin Connect API wrapper |
| UI | [Streamlit](https://streamlit.io) | Chat-style web interface |
| Env management | `python-dotenv` | Store API keys and credentials |
| Data processing | `pandas`, `numpy` | Normalize and transform Garmin data |

---

## 4. Data Ingestion

### 4.1 Programmatic Ingestion (Preferred)

Use the `garminconnect` library, which authenticates via Garth OAuth and exposes 105+ API methods.

```python
from garminconnect import Garmin

client = Garmin(email="YOUR_GARMIN_EMAIL", password="YOUR_GARMIN_PASSWORD")
client.login()

# Fetch recent activities
activities = client.get_activities(0, 100)  # offset, limit

# Fetch a specific activity's details
details = client.get_activity(activity_id)

# Fetch training status
training_status = client.get_training_status(activity_id)

# Personal records
prs = client.get_personal_record()

# VO2 max
vo2 = client.get_vo2max_summary(date)
```

Credentials should be stored in `.env` and never committed to version control. Tokens are cached to `~/.garminconnect` automatically.

### 4.2 CSV Fallback

If programmatic access is unavailable (e.g., MFA issues), manually export from Garmin Connect:

- **Path:** Garmin Connect Web → Activities → Export to CSV
- **File format:** `Activities.csv` with columns including `Activity Type`, `Date`, `Distance`, `Calories`, `Time`, `Avg HR`, `Max HR`, `Avg Pace`, `Best Pace`, `Elev Gain`, `Avg Run Cadence`, `VO2 Max`

Provide a `load_csv()` utility function that normalizes the CSV schema to match the programmatic schema.

### 4.3 Data Types to Ingest (Running / Workout Focus)

| Garmin Field | Description | Graph Property |
|---|---|---|
| `activityId` | Unique activity identifier | Node ID |
| `startTimeLocal` | Start timestamp | `start_time` |
| `distance` | Total distance (meters) | `distance_m` |
| `duration` | Total time (seconds) | `duration_s` |
| `averageSpeed` | Avg speed → convert to pace | `avg_pace_min_km` |
| `maxSpeed` | Best pace during run | `best_pace_min_km` |
| `averageHR` | Average heart rate | `avg_hr` |
| `maxHR` | Peak heart rate | `max_hr` |
| `avgRunCadence` | Average cadence (spm) | `avg_cadence` |
| `elevationGain` | Elevation gained (m) | `elevation_gain_m` |
| `vo2MaxValue` | Estimated VO2 max | `vo2_max` |
| `trainingEffect` | Aerobic training effect | `aerobic_effect` |
| `activityTrainingLoad` | Training load score | `training_load` |
| `calories` | Active calories | `calories` |
| `activityType` | Run subtype (trail, track, etc.) | `activity_type` |

---

## 5. Memgraph Graph Schema

### 5.1 Node Labels

```cypher
// A single workout/run
(:Activity {
  id: String,
  start_time: DateTime,
  activity_type: String,
  distance_m: Float,
  duration_s: Float,
  avg_pace_min_km: Float,
  best_pace_min_km: Float,
  avg_hr: Int,
  max_hr: Int,
  avg_cadence: Int,
  elevation_gain_m: Float,
  training_load: Float,
  aerobic_effect: Float,
  calories: Int
})

// A calendar week (aggregation node)
(:TrainingWeek {
  week_start: Date,
  total_distance_m: Float,
  total_duration_s: Float,
  total_training_load: Float,
  num_activities: Int,
  avg_vo2_max: Float
})

// A performance milestone
(:PersonalRecord {
  distance_label: String,    // e.g. "5K", "10K", "Half Marathon"
  best_time_s: Float,
  achieved_on: Date,
  activity_id: String
})

// A VO2 max reading snapshot
(:VO2MaxSnapshot {
  date: Date,
  value: Float
})

// Implicit rest / recovery day
(:RestPeriod {
  start_date: Date,
  end_date: Date,
  duration_days: Int
})
```

### 5.2 Relationship Types

```cypher
(:Activity)-[:BELONGS_TO_WEEK]->(:TrainingWeek)
(:Activity)-[:ACHIEVED_PR]->(:PersonalRecord)
(:TrainingWeek)-[:FOLLOWED_BY]->(:TrainingWeek)
(:Activity)-[:PRECEDED_BY]->(:RestPeriod)
(:VO2MaxSnapshot)-[:RECORDED_AFTER]->(:Activity)
(:Activity)-[:SIMILAR_EFFORT_TO]->(:Activity)   // computed similarity edge
```

### 5.3 Multi-hop Query Examples (Cypher)

```cypher
// All activities in the 4 weeks leading up to a PR
MATCH (pr:PersonalRecord {distance_label: "5K"})
MATCH (a:Activity)-[:BELONGS_TO_WEEK]->(w:TrainingWeek)
WHERE w.week_start >= pr.achieved_on - duration({weeks: 4})
  AND w.week_start < pr.achieved_on
RETURN w.week_start, collect(a.distance_m), sum(a.training_load)
ORDER BY w.week_start

// Activities immediately following a rest period
MATCH (rest:RestPeriod)<-[:PRECEDED_BY]-(a:Activity)
WHERE rest.duration_days >= 2
RETURN rest.duration_days, a.avg_pace_min_km, a.avg_hr
ORDER BY rest.end_date DESC
```

---

## 6. LangGraph Agent Architecture

### 6.1 State Schema

```python
from typing import TypedDict, Annotated, List
from langchain_core.messages import BaseMessage
import operator

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], operator.add]
    query_plan: str                  # LLM-generated Cypher plan
    cypher_queries: List[str]        # Queries to run against Memgraph
    graph_results: List[dict]        # Raw results from Memgraph
    analysis: str                    # LLM analysis of results
    final_response: str              # Response to display in UI
```

### 6.2 Node Definitions

```
┌─────────────────────────────────────────────────────────┐
│                     LangGraph Nodes                     │
├─────────────┬──────────────┬──────────────┬─────────────┤
│   planner   │ cypher_gen   │ graph_query  │  analyzer   │
│             │              │              │             │
│ Interprets  │ Generates    │ Executes     │ Claude      │
│ user query  │ Cypher from  │ queries on   │ synthesizes │
│ + decides   │ plan using   │ Memgraph +   │ results     │
│ query path  │ schema ctx   │ returns data │ into answer │
└─────────────┴──────────────┴──────────────┴─────────────┘
```

**Node responsibilities:**

- `planner_node`: Takes the user's natural language question and produces a structured query plan (which entities, relationships, and time ranges are relevant). Uses Claude with the graph schema in system context.
- `cypher_gen_node`: Translates the query plan into one or more Cypher queries. Claude has access to the full schema definition.
- `graph_query_node`: Executes Cypher queries against Memgraph via GQLAlchemy/langchain-memgraph. Returns structured results.
- `analyzer_node`: Claude receives the raw graph results and synthesizes a natural language answer with supporting statistics, trends, and any follow-up suggestions.

### 6.3 Graph Edges

```
START → planner_node → cypher_gen_node → graph_query_node → analyzer_node → END
                              ↑                    |
                              └── retry on error ──┘
```

Include a conditional edge from `graph_query_node` back to `cypher_gen_node` if the query returns empty results (up to 2 retries with error context fed back to Claude).

### 6.4 Tools Available to the Agent

| Tool | Description |
|---|---|
| `run_cypher_query(query: str)` | Execute a Cypher query on Memgraph and return results |
| `get_schema_context()` | Return the full graph schema as a string for LLM context |
| `get_activity_summary(activity_id: str)` | Fetch all properties of a specific activity |
| `compute_training_load_trend(weeks: int)` | Return weekly training load as a time series |
| `find_similar_activities(activity_id: str, n: int)` | Find N most similar activities by effort profile |
| `get_pr_history(distance_label: str)` | Return all PRs for a given distance over time |

---

## 7. Streamlit UI

### 7.1 Layout

```
┌──────────────────────────────────────────────────────┐
│  🏃 Garmin Analytics Agent                 [Settings]│
├─────────────────────────┬────────────────────────────┤
│                         │                            │
│   Chat Window           │   Data Panel               │
│                         │                            │
│   User: How has my      │   📊 Chart / Table         │
│   VO2 max trended       │   (rendered from graph     │
│   this year?            │   query results)           │
│                         │                            │
│   Agent: Based on 38    │                            │
│   activities since...   │                            │
│                         │                            │
│   [_________________]   │                            │
│   [     Send       ]    │                            │
└─────────────────────────┴────────────────────────────┘
```

### 7.2 Streamlit Components

- `st.chat_message` / `st.chat_input` for the conversation interface
- `st.dataframe` for tabular graph results
- `st.line_chart` / `plotly_chart` for trend visualization
- Session state (`st.session_state`) to maintain conversation history
- Sidebar for: ingestion controls (sync from Garmin, load CSV), graph stats (total activities, date range), and model selector

---

## 8. Project Directory Structure

```
garmin-agent/
├── .env                          # ANTHROPIC_API_KEY, GARMIN_EMAIL, GARMIN_PASSWORD
├── .env.example                  # Template for env vars (commit this)
├── .gitignore                    # Exclude .env, __pycache__, etc.
├── pyproject.toml                # Dependencies (or requirements.txt)
├── README.md
│
├── ingestion/
│   ├── __init__.py
│   ├── garmin_client.py          # garminconnect wrapper + auth
│   ├── csv_loader.py             # CSV fallback loader
│   └── normalizer.py             # Normalize all fields to common schema
│
├── graph/
│   ├── __init__.py
│   ├── connection.py             # Memgraph connection via GQLAlchemy
│   ├── schema.py                 # Node/relationship model definitions (OGM)
│   ├── loader.py                 # Ingest normalized data into Memgraph
│   └── queries.py                # Pre-built Cypher query library
│
├── agent/
│   ├── __init__.py
│   ├── state.py                  # AgentState TypedDict
│   ├── nodes.py                  # All LangGraph node functions
│   ├── tools.py                  # Tool definitions for the agent
│   ├── graph.py                  # LangGraph StateGraph construction
│   └── prompts.py                # System/node-level prompt templates
│
├── ui/
│   ├── app.py                    # Streamlit entry point
│   └── components.py             # Reusable UI components
│
├── scripts/
│   ├── ingest.py                 # CLI: run data ingestion
│   └── seed_test_data.py         # Load sample activities for dev/test
│
└── tests/
    ├── test_ingestion.py
    ├── test_graph_queries.py
    └── test_agent_nodes.py
```

---

## 9. Setup & Configuration

### 9.1 Environment Variables (`.env`)

```env
# Anthropic
ANTHROPIC_API_KEY=sk-ant-...

# Garmin Connect (unofficial API)
GARMIN_EMAIL=your@email.com
GARMIN_PASSWORD=yourpassword

# Memgraph (Docker default)
MEMGRAPH_HOST=localhost
MEMGRAPH_PORT=7687
MEMGRAPH_USERNAME=           # leave blank for default local
MEMGRAPH_PASSWORD=           # leave blank for default local
```

### 9.2 Memgraph via Docker

```bash
docker run -it -p 7687:7687 -p 7444:7444 \
  -v mg_lib:/var/lib/memgraph \
  memgraph/memgraph-platform
```

Access the Memgraph Lab UI at `http://localhost:3000` for visual graph exploration.

### 9.3 Install Dependencies

```bash
pip install langgraph langchain-anthropic langchain-memgraph \
            gqlalchemy garminconnect streamlit pandas numpy \
            python-dotenv plotly
```

### 9.4 Run the Agent

```bash
# Step 1: Ingest data from Garmin Connect
python scripts/ingest.py --days 365

# Step 2: Launch Streamlit UI
streamlit run ui/app.py
```

---

## 10. Memory Layer Design Notes

### 10.1 Why Memgraph Over a Vector Store

A vector store excels at semantic similarity retrieval but cannot natively express relationships between entities. Garmin analysis is inherently relational:
- "What happened *after* this rest period?" → temporal edge traversal
- "Which weeks *led to* a PR?" → causal path queries
- "Find runs *similar to* my best 10K effort" → property-based graph similarity

Memgraph is in-memory, supports Cypher (same as Neo4j), and has a first-party `langchain-memgraph` toolkit with LangGraph support.

### 10.2 Optional: Add a Vector Layer Later

If semantic search over workout notes or natural language metadata becomes useful, add a vector store (e.g., Chroma or Qdrant) as a secondary memory layer. The graph and vector store can be queried in parallel and results fused in the `analyzer_node`.

### 10.3 Session vs. Long-Term Memory

| Type | Implementation | Scope |
|---|---|---|
| Short-term | `AgentState.messages` (in-memory list) | Single chat session |
| Long-term | Memgraph graph DB | Persisted across sessions |
| Episodic (optional) | LangGraph's `MemorySaver` checkpoint | Conversation history across sessions |

---

## 11. Things You Still Need to Provide / Decide

Before Claude Code begins implementation, clarify or provide the following:

1. **Garmin account credentials** — needed at runtime; confirm you'll store in `.env` locally and never commit. If your account uses MFA/SSO, you may need to use the CSV fallback initially.  
- Confirmed I will sroe these credentials in a .env file, I do not have MFA or SSO enabled.

2. **Historical data window** — How far back do you want to ingest? (e.g., last 12 months, all-time). This affects graph size and initial load time.  
- Let's look at the past two years.

3. **Specific analysis questions** — What are the top 3–5 questions you most want to answer? These will drive the initial tool and query library design. Examples:
   - "Am I overtraining?"
   - "How does my running effieicency vary with my cadence?"
   - "Which training weeks led to my biggest VO2 max gains?"
   - "What's my typical pace degradation over long runs?"
   - "Does swimming have any impact on my VO2 Max?"   

4. **Python environment preference** — `venv`, `conda`, or `Poetry`?
- Poetry

5. **Memgraph persistence** — Do you want Memgraph data to persist across Docker restarts (using a volume), or is re-ingesting each session acceptable?
- Let's start with re-ingesting each session

6. **Activity type filtering** — Should the agent handle only running activities, or also include cycling, strength, etc. from Garmin?
- Please pull running, cycling, swimming, and strength activities

7. **Deployment target** — Is this running entirely locally on your machine, or do you eventually want to host it (e.g., on a cloud VM or Railway)?
- This app should run entirely on my local macbook air M1

---

## 12. Key References

- [garminconnect Python library (cyberjunky)](https://github.com/cyberjunky/python-garminconnect)
- [LangGraph documentation](https://langchain-ai.github.io/langgraph/)
- [langchain-memgraph toolkit](https://memgraph.com/blog/introducing-updated-langchain-integration-and-memgraph-toolkit-for-agents)
- [Memgraph docs](https://memgraph.com/docs)
- [GQLAlchemy OGM](https://memgraph.github.io/gqlalchemy/)
- [Anthropic Claude API docs](https://docs.anthropic.com)
- [Streamlit docs](https://docs.streamlit.io)

---

*Generated: 2026-03-17 | Stack: LangGraph + Claude + Memgraph + Streamlit*