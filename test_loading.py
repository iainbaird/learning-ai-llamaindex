# Tests loading text files from the data directory.
# Converts each file into a LlamaIndex Document object
# containing the original text and associated metadata.

from llama_index.core import SimpleDirectoryReader

#DIR "data" files in that DIR 
documents = SimpleDirectoryReader("data").load_data()

print("Number of documents:", len(documents))

for document in documents:
    print("\nFilename:", document.metadata["file_name"])
    print("Content:", document.text)