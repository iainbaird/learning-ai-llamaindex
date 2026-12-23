# Demonstrates a ReActAgent combining RAG and calculation tools.
# Tests dependent tool calls using the Reasoning and Acting approach.
# Compares agent behaviour against the FunctionAgent implementation.

import os
import asyncio
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool
from llama_index.core.agent.workflow import ReActAgent
from llama_index.core.agent.workflow import ToolCall, ToolCallResult
from llama_index.core.agent.workflow import AgentStream

load_dotenv()

# Configure the embedding model and LLM.
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

# Reload the existing vector index.
storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)

# Create the RAG query engine.
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3
)

# Expose the query engine as a tool.
policy_tool = QueryEngineTool.from_defaults(
    query_engine=query_engine,
    name="vehicle_leasing_policy",
    description=(
        "Provides vehicle leasing policy information, "
        "including annual mileage allowances, insurance "
        "requirements and early termination conditions."
    )
)


def calculate_mileage_charge(excess_miles: int) -> float:
    """Calculate the excess mileage charge in pounds (GBP)."""

    if type(excess_miles) is not int:
        raise TypeError("Excess mileage must be an integer.")

    if excess_miles < 0:
        raise ValueError("Excess mileage cannot be negative.")

    print("Mileage tool executed:", excess_miles)

    return round(excess_miles * 0.15, 2)


# Create an agent with access to both tools.
agent = ReActAgent(
    tools=[policy_tool, calculate_mileage_charge],
    llm=llm,
    system_prompt=(
        "You are a helpful vehicle leasing assistant. "
        "Use the policy tool to establish mileage allowances. "
        "Do not assume policy information. "
        "Use the calculation tool for excess mileage charges. "
        "All monetary values are in GBP."
    )
)


async def main():
    handler = agent.run(
        user_msg=(
            "I drove 11250 miles during the first year "
            "of my standard lease. "
            "How much will I be charged for excess mileage?"
        )
    )

    async for event in handler.stream_events():

        if isinstance(event, ToolCall):
            print("Tool selected:", event.tool_name)
            print("Arguments:", event.tool_kwargs)

        elif isinstance(event, ToolCallResult):
            print("Tool result:", event.tool_output)

        elif isinstance(event, AgentStream):
            print(event.delta, end="", flush=True)

    response = await handler

    print("Agent response:", response)


if __name__ == "__main__":
    asyncio.run(main())

