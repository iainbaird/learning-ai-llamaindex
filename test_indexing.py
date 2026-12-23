# Loads documents and splits them into smaller nodes.
# Generates embeddings for each node and builds a vector index.
# Saves the vectors, text chunks and index information to disk
# so they can be reused without repeating the indexing process.

from llama_index.core import SimpleDirectoryReader, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Load documents
documents = SimpleDirectoryReader("data").load_data()

# Create nodes
splitter = SentenceSplitter(
    chunk_size=64,
    chunk_overlap=10
)

nodes = splitter.get_nodes_from_documents(documents)

# Initialise embedding model
embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5"
)

# Generate embeddings and construct index
index = VectorStoreIndex(
    nodes,
    embed_model=embed_model,
    show_progress=True
)

print("Documents:", len(documents))
print("Nodes:", len(nodes))
print("Vector index created successfully.")

index.storage_context.persist(persist_dir="storage")

print("Index saved to storage.")