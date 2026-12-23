# Reloads the stored vector index and creates a RAG query engine.
# Wraps the query engine in a QueryEngineTool.
# Provides a name and description to support LLM tool selection.
# Tests the tool directly before introducing automated selection.

import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.tools import QueryEngineTool

load_dotenv()

embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)

query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3
)

# Create the QueryEngineTool
policy_tool = QueryEngineTool.from_defaults(
    query_engine=query_engine,
    name="vehicle_leasing_policy",
    description=(
        "Provides information about vehicle leasing policies, "
        "including mileage allowances, insurance requirements "
        "and early termination conditions."
    )
)

# Test the tool directly
response = policy_tool.call(
    input="What is the annual mileage allowance?"
)

print("Response:", response)

# Examine how the tool describes itself to the LLM.
print("Tool name:", policy_tool.metadata.name)
print("Tool description:", policy_tool.metadata.description)
print("Tool schema:", policy_tool.metadata.get_parameters_dict())