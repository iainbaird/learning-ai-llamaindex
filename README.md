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

\- \[x] QueryEngineTool

\- \[x] ToolSpec

\- \[ ] Agent implementation

\- \[ ] Agent workflows

## Extended Tool Integration

### QueryEngineTool

Implemented in `test_query_engine_tool.py`.

The existing RAG query engine is exposed as a tool, allowing an
LLM or agent to retrieve vehicle leasing policy information.

The implementation reloads the persisted vector index without
regenerating document embeddings.

### ToolSpec

Implemented in `test_tool_spec.py`.

Related vehicle leasing functions are grouped using BaseToolSpec:

- Excess mileage charge calculation.
- Total lease payment calculation.

The experiment demonstrates tool registration, metadata generation,
parameter schemas, direct execution and LLM-driven tool selection.

An additional LLM call generates a natural language response.
Currency information is explicitly provided to avoid incorrect
currency assumptions during response synthesis.

## Agent Implementation

### FunctionAgent

Implemented in `test_function_agent.py`.

FunctionAgent uses the LLM's native function-calling capabilities
to select tools, execute requests and generate a final response.

Two scenarios were successfully tested:

| Scenario | Expected | Actual |
|---|---:|---:|
| Excess mileage charge | £187.50 | £187.50 |
| Combined lease and mileage cost | £9,187.50 | £9,187.50 |

Unlike the earlier predict_and_call implementation, FunctionAgent
manages subsequent LLM interactions automatically.

### FunctionAgent with RAG

Implemented in `test_function_agent_rag.py`.

This experiment combines a QueryEngineTool with a calculation tool
to demonstrate sequential, dependent tool calling.

Customer question:

> I drove 11250 miles during the first year of my standard lease.
> How much will I be charged for excess mileage?

Observed execution flow:

1. FunctionAgent provides the question, system prompt and tool
   definitions to the LLM.
2. LLM requests the vehicle leasing policy tool.
3. FunctionAgent executes the policy tool.
4. QueryEngine retrieves relevant text chunks.
5. QueryEngine's LLM establishes the annual mileage allowance
   of 10,000 miles.
6. FunctionAgent returns the policy result to the agent's LLM.
7. LLM determines the excess mileage of 1,250 miles and requests
   the calculation tool.
8. FunctionAgent executes the calculation tool and returns 187.5.
9. LLM generates the final customer response of £187.50.

The order of tool execution is determined dynamically rather than
being explicitly programmed.

### ReActAgent

Implemented in `test_react_agent.py`.

ReAct (Reasoning and Acting) uses a text-based
Thought-Action-Observation cycle to coordinate tool execution.

The same RAG system, calculation tool, LLM and customer question
were used to compare behaviour against FunctionAgent.

The agent successfully retrieved the mileage allowance,
determined the excess mileage and calculated the charge.

Final response: £187.50.

AgentStream events were used to observe the generated Thought,
Action and Action Input text during execution.

These statements provide visibility into the generated execution
pattern but are not necessarily a reliable representation of
the model's internal reasoning.

## Agent Comparison

| Feature | FunctionAgent | ReActAgent |
|---|---|---|
| Tool selection | Native function calling | Structured text generation |
| Tool request interpretation | Structured function calls | Text parsing |
| Iterative execution | Supported | Supported |
| Dependent tool calls | Supported | Supported |
| RAG integration | Supported | Supported |
| Observed final charge | £187.50 | £187.50 |

Both agents act as an orchestration layer between the LLM
and the available tools.

The LLM makes the decisions, the agent coordinates execution,
and the tools perform the work.

## Execution Monitoring

The agent implementations use workflow events to observe
tool selection and execution:

- ToolCall: selected tool and supplied arguments.
- ToolCallResult: returned tool result.
- AgentStream: incremental LLM-generated text.

Numbered execution flows are included within the agent scripts
to document the interaction between the LLM, agent and tools.

## Security Observations and Limitations

- Tool schemas do not replace runtime input validation.
- System prompts guide behaviour but do not enforce security.
- Agent orchestration provides an opportunity to enforce
  authorisation and validate tool requests.
- ReAct introduces additional text-parsing considerations.
- Retrieved RAG content should be treated as untrusted data.
- The LLM currently performs the excess mileage subtraction.
- The excess mileage rate remains hardcoded within the tool.
- Lease calculations do not include additional contractual charges.
- Successful individual experiments do not establish general
  agent reliability or security.

These implementations are educational prototypes rather than
production-ready vehicle leasing systems.

## Additional Concepts Reviewed

The following LlamaIndex capabilities were reviewed conceptually
but have not yet been implemented:

- Model Context Protocol (MCP).
- OnDemandLoaderTool.
- LoadAndSearchToolSpec.

## Next Steps

- Explore advanced agent implementations.
- Investigate agent context and state management.
- Explore LlamaIndex workflows.
- Undertake the dedicated Hugging Face MCP course.


\## Acknowledgements



This project is based on learning material from the \[Hugging Face Agents Course](https://huggingface.co/learn/agents-course/), with independent examples and experiments using LlamaIndex.

