\# Learning AI — LlamaIndex



A practical exploration of LlamaIndex, following the Hugging Face Agents Course and extending the course material through independent implementation and experimentation.



The project uses a fictional vehicle leasing scenario to explore Retrieval-Augmented Generation (RAG), tool calling and agentic AI workflows.



\## Objectives



\- Understand document loading, chunking, embeddings and vector indexing.

\- Implement and evaluate a complete RAG pipeline.

\- Investigate the impact of retrieval configuration on response accuracy.

\- Explore LlamaIndex tools and LLM-driven function calling.

\- Examine security considerations at the boundary between the LLM and application.



\## Technologies



\- Python

\- LlamaIndex

\- OpenAI GPT-4o-mini

\- Hugging Face embeddings

\- BAAI/bge-small-en-v1.5

\- Python-dotenv



\## Project Structure



| File | Description |

|---|---|

| `test\_llm.py` | OpenAI connectivity test |

| `test\_embeddings.py` | Local embedding generation |

| `test\_similarity.py` | Semantic similarity comparison |

| `test\_loading.py` | Document loading |

| `test\_chunking.py` | Document segmentation |

| `test\_indexing.py` | Vector index creation and persistence |

| `test\_reload.py` | Loading a persisted index |

| `test\_retrieval.py` | Independent vector retrieval |

| `test\_query.py` | RAG querying and similarity filtering |

| `test\_evaluation.py` | RAG evaluation |

| `evaluation\_dataset.json` | Evaluation questions and expected answers |

| `test\_function\_tool.py` | FunctionTool creation and input validation |

| `test\_llm\_tool.py` | LLM-driven tool calling and response synthesis |

| `data/` | Fictional vehicle leasing policy documents |



\## RAG Implementation



The RAG pipeline covers five stages:



1\. Loading

2\. Indexing

3\. Storing

4\. Querying

5\. Evaluation



The current implementation uses three policy documents, divided into nine nodes and represented using 384-dimensional embeddings.



The vector index is generated locally and persisted to disk.



\### RAG Configuration



| Parameter | Value |

|---|---|

| Embedding model | BAAI/bge-small-en-v1.5 |

| Embedding dimensions | 384 |

| Chunk size | 64 tokens |

| Chunk overlap | 10 tokens |

| Similarity top-k | 3 |

| LLM | GPT-4o-mini |



\### Evaluation Results



An eight-question evaluation dataset was created to investigate retrieval accuracy, response correctness and abstention when information is unavailable.



| Metric | Threshold 0.71 | Threshold 0.00 |

|---|---:|---:|

| Answerable questions answered correctly | 5/7 | 7/7 |

| Retrieval precision | 55.6% | 29.2% |

| Retrieval recall | 71.4% | 100% |

| Overall expected answer behaviour | 75% | 100% |



The experiments demonstrated that a fixed similarity threshold can reject relevant information while retaining irrelevant information.



Removing the restrictive threshold improved answer accuracy despite reducing retrieval precision.



These results are preliminary and based on a small evaluation dataset. Retrieval relevance was assessed manually at node level, and some evaluation questions were previously used during threshold selection.



\## FunctionTool Implementation



Two Python functions were exposed to the LLM using LlamaIndex FunctionTool:



\- `calculate\_mileage\_charge`

\- `calculate\_lease\_cost`



The experiments demonstrated:



\- Automatic tool metadata and JSON schema generation.

\- LLM-driven tool selection.

\- Argument extraction from natural language.

\- Multiple tool calls within a single model response.

\- Natural language response synthesis using tool results.



\### Security Observations



Direct FunctionTool invocation demonstrated that generated parameter schemas do not automatically enforce Python parameter types.



Application-level validation was therefore introduced to reject invalid mileage values.



This highlights the distinction between describing expected tool arguments and enforcing application security and business rules.



The current implementation is a learning prototype, not a production-ready financial or security application.



\## Installation



Clone the repository:



```bash

git clone https://github.com/iainbaird/learning-ai-llamaindex.git

cd learning-ai-llamaindex

```



Create and activate a virtual environment on Windows:



```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

```



Install dependencies:



```powershell

pip install -r requirements.txt

```



Copy the environment template:



```powershell

Copy-Item .env.example .env

```



Add your own OpenAI API key to the `.env` file.



\## Running the Examples



Test LLM connectivity:



```powershell

python test\_llm.py

```



Generate the vector index:



```powershell

python test\_indexing.py

```



Run a RAG query:



```powershell

python test\_query.py

```



Execute the evaluation:



```powershell

python test\_evaluation.py

```



Test LLM-driven tool calling:



```powershell

python test\_llm\_tool.py

```



The embedding model is downloaded automatically when first required. Generated vector storage and API credentials are excluded from version control.



Examples involving OpenAI may incur API usage charges.



\## Development Roadmap



\- \[x] Local embedding generation

\- \[x] Document loading and chunking

\- \[x] Vector indexing and persistence

\- \[x] Retrieval and response synthesis

\- \[x] RAG evaluation

\- \[x] FunctionTool implementation

\- \[x] LLM-driven tool selection

\- \[x] Multiple tool calls

\- \[x] Natural language response synthesis

\- \[ ] QueryEngineTool

\- \[ ] ToolSpec

\- \[ ] Agent implementation

\- \[ ] Agent workflows



\## Acknowledgements



This project is based on learning material from the \[Hugging Face Agents Course](https://huggingface.co/learn/agents-course/), with independent examples and experiments using LlamaIndex.

