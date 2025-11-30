import asyncio
import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar, TypedDict

from langchain_core.runnables import Runnable, RunnableParallel, RunnableLambda
from langchain_core.runnables.config import RunnableConfig

inputT = TypeVar("inputT")
dictT = TypeVar("dictT", bound=dict[str, Any])
conditionT = TypeVar("conditionT")
outputT = TypeVar("outputT")

logger = logging.getLogger(__name__)


class RoutingCondition(Generic[inputT, conditionT]):

    def __init__(self, preprocess: Callable[[inputT], conditionT]):
        self.preprocess = preprocess

    def get(
        self,
        condition: conditionT,
    ) -> Callable[[inputT], bool]:
        return lambda x: self.preprocess(x) == condition


class LoggedOutput(TypedDict, Generic[outputT]):
    original_output: outputT
    _log_process: Any


def pick_original_output(logged_output: LoggedOutput[outputT]) -> outputT:
    return logged_output["original_output"]


class RunnableLogger:

    def __init__(self) -> None:
        LOG_DIR = os.getenv("LOG_DIR")
        if LOG_DIR is None:
            raise RuntimeError("LOG_DIR unset")
        log_path = Path(LOG_DIR)
        log_path.mkdir(parents=True, exist_ok=True)

        self.log_path = log_path

    def logging_input(
        self, runnable: Runnable[inputT, outputT], file_name: str
    ) -> Runnable[inputT, outputT]:

        handler = RotatingFileHandler(
            filename=self.log_path / f"{file_name}.log",
            maxBytes=10 * 1024 * 1024,
            backupCount=5,
        )

        logger = logging.getLogger(f"qa_logging/{file_name}")
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)

        parallel = RunnableParallel[inputT](
            {
                "original_output": runnable,
                "_log_process": lambda x: logger.info(x),
            }
        ) | RunnableLambda[LoggedOutput[outputT], outputT](pick_original_output)

        return parallel
