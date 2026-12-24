# Learning AI — LlamaIndex

A practical exploration of LlamaIndex, following the Hugging Face
Agents Course and extending it through independent experiments
using a fictional vehicle leasing scenario.

## Technologies

- Python and LlamaIndex
- OpenAI GPT-4o-mini
- Hugging Face embeddings (BAAI/bge-small-en-v1.5)

## Implementations

| Component | Description |
|---|---|
| RAG | Document loading, chunking, embeddings, indexing and retrieval |
| RAG Evaluation | Retrieval precision, recall and response accuracy |
| FunctionTool | Function calling and input validation |
| QueryEngineTool | Exposing RAG as an agent-accessible tool |
| ToolSpec | Grouping related tools |
| FunctionAgent | Native function calling and automated tool execution |
| FunctionAgent + RAG | Sequential, dependent tool calls |
| ReActAgent | Thought-Action-Observation execution |
| Execution Monitoring | Tool calls, arguments, results and streamed events |
| Agents as Tools | Delegation to specialist agents |
| AgentWorkflow | Multi-agent coordination and handoffs |
| Workflow Branching | Conditional event-driven execution |
| Workflow Loops | Bounded retries and termination |
| Workflow Visualisation | Automatically generated HTML diagrams |

## Experimental Results

### RAG Evaluation

| Metric | Threshold 0.71 | Threshold 0.00 |
|---|---:|---:|
| Retrieval precision | 55.6% | 29.2% |
| Retrieval recall | 71.4% | 100% |
| Expected answer behaviour | 75% | 100% |

Removing the restrictive similarity threshold improved answer
accuracy despite reducing retrieval precision.

Results are preliminary and based on eight evaluation questions.

### Agent Evaluation

FunctionAgent and ReActAgent successfully combined policy
retrieval and calculation tools to determine excess mileage
charges.

Both retrieved the annual allowance of 10,000 miles and
calculated the correct charge of £187.50 for 1,250 excess miles.

## Security Considerations

- Application-level input validation.
- Tool authorisation and least privilege.
- Trust boundaries between LLMs and applications.
- Untrusted RAG content and tool outputs.
- Limitations of prompt-based security controls.
- Deterministic validation, restricted handoffs and bounded retries.

These are educational prototypes, not production-ready systems.

## Installation

```powershell
git clone https://github.com/iainbaird/learning-ai-llamaindex.git
cd learning-ai-llamaindex
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Add your OpenAI API key to `.env`.

## Running the Examples

```powershell
python test_indexing.py
python test_evaluation.py
python test_function_agent.py
python test_function_agent_rag.py
python test_react_agent.py
```

Individual scripts contain implementation comments and execution
flows. API credentials and generated vector storage are excluded
from version control. OpenAI API usage may incur charges.

## Roadmap

- [x] RAG implementation and evaluation
- [x] Tools and function calling
- [x] FunctionAgent and ReActAgent
- [x] Multi-agent delegation and handoffs
- [x] Event-driven workflows, branching and loops
- [x] Workflow visualisation
- [ ] Context and state management
- [ ] MCP integration

## Acknowledgements

Based on the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/),
with independent vehicle leasing implementations and experiments.
