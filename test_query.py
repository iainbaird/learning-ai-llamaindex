# Reloads the previously stored vector index.
# Creates a query engine combining semantic retrieval and an LLM.
# Filters retrieved nodes using a similarity threshold.
# Passes the retrieved text and question to the LLM
# to generate a context-based natural language response.
# Demonstrates the complete RAG querying process.

import os
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.postprocessor import SimilarityPostprocessor

# Load API credentials
load_dotenv()

# Initialise embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Initialise LLM
llm = OpenAI(
    model="gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"]
)

# Load existing index
storage_context = StorageContext.from_defaults(
    persist_dir="storage"
)

index = load_index_from_storage(
    storage_context,
    embed_model=embed_model
)

# Create RAG query engine
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3,
    node_postprocessors=[
        SimilarityPostprocessor(
            similarity_cutoff=0.71
        )
    ]
)

# Submit customer question
query = "How much does early termination cost and how much notice must I provide?"

response = query_engine.query(query)

print("Query:", query)
print("\nResponse:", response)

# Display retrieved source nodes
for i, source in enumerate(response.source_nodes):
    print("\nSource:", i + 1)
    print("Similarity score:", source.score)
    print("Filename:", source.node.metadata["file_name"])
    print("Content:", source.node.text)