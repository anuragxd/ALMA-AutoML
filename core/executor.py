import subprocess
import json
import tempfile
import sys
from config import Config

class Executor:
    def execute(self, python_code: str) -> dict:
        # Write to temporary file safely
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write(python_code)
            temp_path = f.name

        try:
            # Execute safely using the current python environment
            proc = subprocess.run(
                [sys.executable, temp_path],
                capture_output=True,
                text=True,
                timeout=Config.TIMEOUT_SECONDS
            )
            
            # Parse the last line of stdout which should be our JSON
            lines = [line.strip() for line in proc.stdout.split('\n') if line.strip()]
            if lines:
                return json.loads(lines[-1])
            else:
                return {"status": "failed", "error": "No output from script.", "traceback": proc.stderr}
                
        except subprocess.TimeoutExpired:
            return {"status": "failed", "error": f"Execution timed out after {Config.TIMEOUT_SECONDS}s."}
        except json.JSONDecodeError:
            return {"status": "failed", "error": "Failed to parse script output.", "traceback": proc.stdout}
        finally:
            import os
            os.remove(temp_path) # Clean up sandbox