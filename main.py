import pandas as pd
import logging
from config import Config
from schema import AgentState, Trial
from core.llm_client import LLMClient
from core.planner import Planner
from core.generator import CodeGenerator
from core.executor import Executor
from core.reporter import NotebookGenerator

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

class AMLAOrchestrator:
    def __init__(self):
        self.llm = LLMClient()
        self.planner = Planner(self.llm)
        self.generator = CodeGenerator()
        self.executor = Executor()

    def _detect_problem(self, df: pd.DataFrame, target: str) -> tuple[str, str]:
        """Deterministically identify problem and appropriate metric."""
        unique_vals = df[target].nunique()
        
        # 1. If it's explicitly a float, it's almost always regression
        if pd.api.types.is_float_dtype(df[target]):
            return "regression", "R2 Score"
            
        # 2. If it's text, or has 5 or fewer unique values (like 0/1), it's classification
        if df[target].dtype == 'object' or unique_vals <= 5:
            return "classification", "F1 Macro"
            
        # 3. Default to regression for continuous integers (like our 12 unique house prices)
        return "regression", "R2 Score"

    def run(self, dataset_path: str, target_col: str):
        logging.info(f"Starting AMLA on {dataset_path}, target: {target_col}")
        
        # Initialize State
        df = pd.read_csv(dataset_path)
        prob_type, metric = self._detect_problem(df, target_col)
        
        state = AgentState(
            dataset_path=dataset_path,
            target_col=target_col,
            problem_type=prob_type,
            metric_name=metric,
            sampling_rate=0.2 # Start with 20%
        )
        
        logging.info(f"Detected: {prob_type.upper()}. Optimizing for {metric}.")
        
        while state.iteration <= Config.MAX_ITERATIONS:
            logging.info(f"\n--- Iteration {state.iteration} (Data Sample: {state.sampling_rate*100}%) ---")
            
            # 1. Plan
            plan = self.planner.propose_configuration(state)
            logging.info(f"Proposed Model: {plan.get('class_name')} with params: {plan.get('params')}")
            
            # 2. Generate Code
            code = self.generator.generate_script(plan, state)
            
            # 3. Execute
            result = self.executor.execute(code)
            
            # 4. Parse Results & Update State
            trial = Trial(
                iteration=state.iteration,
                model_module=plan['module'],
                model_class=plan['class_name'],
                params=plan['params'],
                score=result.get('score', 0.0),
                metric_name=state.metric_name,
                status=result.get('status', 'failed'),
                error_log=result.get('error')
            )
            state.history.append(trial)
            
            if trial.status == "success":
                logging.info(f"Success! {state.metric_name}: {trial.score:.4f}")
                if trial.score > state.best_score:
                    state.best_score = trial.score
            else:
                logging.warning(f"Failed. Error: {trial.error_log}")
            
            # 5. Check Stopping Criteria
            threshold = Config.CLF_THRESHOLD_F1 if state.problem_type == "classification" else Config.REG_THRESHOLD_R2
            if state.best_score >= threshold:
                logging.info(f"Performance threshold ({threshold}) met! Stopping early.")
                break
                
            # 6. Adaptive Sampling Logic
            state.iteration += 1
            if state.iteration > 2:
                state.sampling_rate = 1.0 # Scale up to full dataset
                
        # ... end of the while loop ...
                
        logging.info("\n=== AMLA Run Complete ===")
        if state.best_score > -float('inf'):
            logging.info(f"Best {state.metric_name}: {state.best_score:.4f}")
            
            # --- NEW EXPORT LOGIC ---
            exporter = NotebookGenerator()
            exporter.export_best_model(state, "best_model.ipynb")
            # ------------------------
        else:
            logging.error("Agent failed to find any successful models.")
            
        return state

if __name__ == "__main__":
    # 1. Initialize the agent
    agent = AMLAOrchestrator()
    
    # 2. Run it! 
    # IMPORTANT: You must replace these with your actual CSV file name and target column
    dataset_file = "sample_r.csv"       # e.g., "housing.csv"
    target_column = "price"    # e.g., "Price"
    
    try:
        final_state = agent.run(dataset_file, target_column)
        print("Agent finished successfully!")
    except FileNotFoundError:
        print(f"Error: Could not find the file '{dataset_file}'. Make sure it is in the Auto-Yaml folder.")