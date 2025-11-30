from pathlib import Path

import uvicorn
import yaml

logging_config_path = Path(__file__).parent / "logging_configs.yaml"
logging_config = yaml.safe_load(logging_config_path.read_text())

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_config=logging_config,
    )
