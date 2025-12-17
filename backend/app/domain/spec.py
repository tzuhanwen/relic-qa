from dataclasses import dataclass


@dataclass
class FileSpec:
    filename: str
    content: str
