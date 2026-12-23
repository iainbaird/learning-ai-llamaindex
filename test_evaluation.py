# Evaluates the RAG pipeline using predefined test questions
# and expected answers from evaluation_dataset.json.
# Examines retrieved nodes, similarity scores and LLM responses.
# Supports assessment of retrieval relevance, answer correctness
# and handling of questions outside the knowledge base.

import os
import json
from dotenv import load_dotenv
from llama_index.core import StorageContext, load_index_from_storage
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai import OpenAI
from llama_index.core.postprocessor import SimilarityPostprocessor

load_dotenv()

# Initialise models
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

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

# Create query engine
query_engine = index.as_query_engine(
    llm=llm,
    similarity_top_k=3,
    node_postprocessors=[
        SimilarityPostprocessor(
            similarity_cutoff=0.0
        )
    ]
)

# Load evaluation dataset
with open("evaluation_dataset.json", encoding="utf-8-sig") as file:
    test_cases = json.load(file)

# Execute evaluation
for test in test_cases:

    response = query_engine.query(test["question"])

    retrieved_sources = [
        source.node.metadata["file_name"]
        for source in response.source_nodes
    ]

    print("\n" + "=" * 60)
    print("Test:", test["id"])
    print("Question:", test["question"])
    print("Expected answer:", test["expected_answer"])
    print("Actual answer:", response)
    print("Expected source:", test["expected_source"])
    print("Retrieved sources:", retrieved_sources)

    if test["answerable"]:
        source_match = test["expected_source"] in retrieved_sources
        print("Source validation:", "PASS" if source_match else "FAIL")
    else:
        print("No nodes retained:", len(retrieved_sources) == 0)

    for source in response.source_nodes:
        print("Similarity:", round(source.score, 4))
        print("Content:", source.node.text)

print("\nEvaluation completed.")