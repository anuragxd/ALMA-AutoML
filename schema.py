from pydantic import BaseModel, Field
from typing import List, Dict, Any, Literal, Optional

class Trial(BaseModel):
    iteration: int
    model_module: str
    model_class: str
    params: Dict[str, Any]
    score: float
    metric_name: str
    status: Literal["success", "failed"]
    error_log: Optional[str] = None

class AgentState(BaseModel):
    dataset_path: str
    target_col: str
    problem_type: Literal["classification", "regression"]
    metric_name: str
    sampling_rate: float = 0.2
    history: List[Trial] = []
    best_score: float = -float('inf')
    iteration: int = 1  # <-- This is the missing line that caused the crash!