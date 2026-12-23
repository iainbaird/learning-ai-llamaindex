# Loads documents and splits them into smaller text chunks (nodes).
# Uses a chunk size of 64 tokens and an overlap of 10 tokens.
# Prepares the text for embedding and semantic retrieval.

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter

documents = SimpleDirectoryReader("data").load_data()

splitter = SentenceSplitter(
    chunk_size=64,
    chunk_overlap=10
)

nodes = splitter.get_nodes_from_documents(documents)

print("Number of documents:", len(documents))
print("Number of nodes:", len(nodes))

for i, node in enumerate(nodes):
    print("\nNode:", i + 1)
    print("Source:", node.metadata["file_name"])
    print("Content:", node.text)