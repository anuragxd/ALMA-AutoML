from schema import AgentState
from core.llm_client import LLMClient

PLANNER_SYSTEM_PROMPT = """
You are an expert AutoML Planner. Your job is to select a scikit-learn or xgboost model and hyperparameters.
Constraints:
1. ONLY return valid JSON.
2. Schema required: {"module": "sklearn.ensemble", "class_name": "RandomForestClassifier", "params": {"n_estimators": 100}}
3. For classification, use classifiers. For regression, use regressors.
4. If previous trials failed or score is stagnant, pivot to a completely different model family (e.g., from Linear to Tree-based to Gradient Boosting).
"""

class Planner:
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client

    def propose_configuration(self, state: AgentState) -> dict:
        history_str = "\n".join([
            f"Iter {t.iteration}: {t.model_class} | Params: {t.params} | Score: {t.score} | Status: {t.status}"
            for t in state.history
        ])
        
        user_prompt = f"""
        Dataset target: '{state.target_col}'
        Problem Type: {state.problem_type}
        Target Metric: {state.metric_name} (Maximize this)
        
        History of trials:
        {history_str if history_str else "No history yet. Start with a robust baseline."}
        
        Based on the history, suggest the next optimal model and hyperparameters.
        """
        return self.llm.generate_json(PLANNER_SYSTEM_PROMPT, user_prompt)