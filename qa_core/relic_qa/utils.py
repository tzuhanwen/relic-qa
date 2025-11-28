import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Callable, Generic, TypeVar, TypedDict

from langchain_core.runnables import Runnable, RunnableParallel, RunnableLambda

inputT = TypeVar("inputT")
dictT = TypeVar("dictT", bound=dict[str, Any])
conditionT = TypeVar("conditionT")
outputT = TypeVar("outputT")

LOG_DIR = os.getenv("LOG_DIR")
if LOG_DIR is None:
    raise RuntimeError("env parameters need to be set")
log_path = Path(LOG_DIR)
log_path.mkdir(exist_ok=True)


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


def logging_input(
    runnable: Runnable[inputT, outputT], file_name: str
) -> Runnable[inputT, outputT]:

    handler = RotatingFileHandler(
        filename=log_path / f"{file_name}.log",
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
