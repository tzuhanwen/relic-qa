from ..base_types import Query
from .rag_types import QueryDBFn


class KNNStrategy:

    def __init__(
        self,
        query_fn: QueryDBFn,
        confidence: float = 0.75,
        num_neighbors: int = 10,
    ) -> None:
        self.query_fn = query_fn

        if confidence > 1 or confidence < 0:
            raise ValueError("confidence should be between 0 and 1")
        self.confidence = confidence
        self.num_neighbors = num_neighbors

    async def __call__(self, query: Query) -> bool | None:

        votes = (await self.query_fn(query)).decisions
        if len(votes) < self.num_neighbors:
            return None  # not sure when dataset is not big enough

        num_positive_votes = votes.count(True)

        if num_positive_votes > self.num_neighbors * self.confidence:
            return True

        if num_positive_votes < self.num_neighbors * (1 - self.confidence):
            return False

        return None
