from schema import AgentState

class CodeGenerator:
    def generate_script(self, plan: dict, state: AgentState) -> str:
        # Determine scoring metric function based on problem type
        if state.problem_type == "classification":
            metric_import = "from sklearn.metrics import f1_score"
            metric_calc = "score = f1_score(y_test, preds, average='macro')"
        else:
            metric_import = "from sklearn.metrics import r2_score"
            metric_calc = "score = r2_score(y_test, preds)"

        code = f"""
import pandas as pd
import json
import traceback
from sklearn.model_selection import train_test_split
{metric_import}
from {plan['module']} import {plan['class_name']}

def main():
    try:
        # 1. Load Data
        df = pd.read_csv('{state.dataset_path}')
        df = df.sample(frac={state.sampling_rate}, random_state=42)
        
        X = df.drop('{state.target_col}', axis=1)
        y = df['{state.target_col}']
        
        # 2. Basic robust preprocessing (Handle categoricals and NaNs)
        X = pd.get_dummies(X, drop_first=True)
        X = X.fillna(X.mean(numeric_only=True))
        
        # 3. Split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # 4. Train Model
        model = {plan['class_name']}(**{plan['params']})
        model.fit(X_train, y_train)
        
        # 5. Evaluate
        preds = model.predict(X_test)
        {metric_calc}
        
        # 6. Output strict JSON
        print(json.dumps({{"status": "success", "score": score}}))
        
    except Exception as e:
        print(json.dumps({{"status": "failed", "error": str(e), "traceback": traceback.format_exc()}}))

if __name__ == "__main__":
    main()
"""
        return code