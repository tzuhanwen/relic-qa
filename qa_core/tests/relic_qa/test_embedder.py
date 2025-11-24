from typing import Any
from unittest.mock import patch, Mock


@patch("relic_qa.embedder.httpx.post")
def test_embedder_post_correctly(post: Mock):

    embedding = [0.1, 0.2, 0.3, 0.4, 0.5]
    fake_json = {"embedding": embedding}

    post.return_value.json.return_value = fake_json
    post.raise_for_status.return_value = None

    from relic_qa.embedder import DataHouse

    result = DataHouse("http://fake-host.com:8000")(["hi"])

    (url,), kwargs = post.call_args

    assert url.endswith("embed")
    assert "corpus" in kwargs["json"]

    assert result == [embedding]
