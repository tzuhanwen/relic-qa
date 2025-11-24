from pathlib import Path

import uvicorn
import yaml

logging_config = yaml.safe_load(Path("logging_configs.yaml").read_text())

if __name__ == "__main__":
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8080,
        reload=True,
        log_config=logging_config,
    )
