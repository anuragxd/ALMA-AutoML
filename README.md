# 🤖 AMLA: Autonomous Machine Learning Agent

AMLA is an intelligent, fully autonomous orchestration loop that automatically detects dataset problem types, selects optimal machine learning models, tunes hyperparameters, and generates reproducible Jupyter Notebooks. 

Powered by Groq's high-speed LLMs and a strict Pydantic state manager, AMLA writes, sandboxes, and executes Scikit-Learn code iteratively until it finds a model that meets your performance thresholds.

## ✨ Key Features

* **Deterministic Problem Detection:** Automatically determines if a dataset requires Classification or Regression based on target column data types and cardinality.
* **LLM-Powered Planner:** Uses Llama 3.3 (via Groq) to analyze experiment history and propose intelligent model families and hyperparameter pivots.
* **Adaptive Sampling:** Starts training on 20% data samples for rapid prototyping, automatically scaling to 100% data once a promising model is found.
* **Sandboxed Execution:** Safely executes generated Python code in a secure, timeout-controlled subprocess to prevent system hangs.
* **Jupyter Notebook Export:** Automatically compiles the best-performing model, its hyperparameters, and the data preprocessing pipeline into a clean, human-readable `best_model.ipynb` file.

---

## 📂 Architecture

The system is highly modular, separating business logic from LLM calls and execution environments.

```text
amla_agent/
├── .env                  # API Keys (GROQ_API_KEY)
├── config.py             # Performance thresholds, timeouts, and limits
├── main.py               # Entry point & Orchestrator loop
├── schema.py             # Pydantic models for strict state management
└── core/
    ├── llm_client.py     # Pluggable LLM interface with retry logic
    ├── planner.py        # Proposes models based on historical state
    ├── generator.py      # Uses templates to generate safe sklearn code
    ├── executor.py       # Subprocess sandbox with strict timeouts
    └── reporter.py       # Generates the final Jupyter Notebook
