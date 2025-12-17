from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import ParrotFakeChatModel

from ..utils import AsyncRunner

load_dotenv()

from langchain_core.callbacks import BaseCallbackHandler


class DebugPromptCallback(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print("====== REAL LLM PROMPT ======")
        for p in prompts:
            print(p)
        print("==============================")


llm = ParrotFakeChatModel()
agent = create_agent(model=llm, system_prompt="this is the prompt")
runner = AsyncRunner(agent)

for chunk in runner.astream(
    {
        "messages": [
            {"role": "user", "content": "test"},
            {"role": "user", "content": "test2"},
        ]
    },
    stream_mode="values",
    config={"callbacks": [DebugPromptCallback()]},
):

    print(f"{chunk=}")

agent.astream
