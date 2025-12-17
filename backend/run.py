import uvicorn

from trinket.logging import YamlConfig


if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        # reload=True,
        log_config=YamlConfig("logging_configs.yaml").config,
    )
