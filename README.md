# Agent Harness

A tiny Python agent harness built on the OpenAI chat completions API.

The project keeps the core agent loop small while adding a practical harness layer
with web search, website fetching, file loading, file editing, file saving,
folder creation, workspace command execution, subagent delegation, CLI task
input, and retained multi-task context.

## Features

- Chat-completions agent loop with tool calling
- Reddit-like CLI thread output for turns, tool calls, subagents, and tool results
- Web search tool using DuckDuckGo Instant Answer with DuckDuckGo Lite fallback
- URL fetch tool for reading specific web pages:
  - `fetch_url`
- Workspace-scoped file tools:
  - `load_file`
  - `create_folder`
  - `edit_file`
  - `save_file`
- Workspace-scoped CLI command tool:
  - `run_cli_command`
- Synchronous subagent tool:
  - `spawn_subagent`
- Harness API for adding follow-up tasks into the same agent context

## Setup

Create a virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install openai python-dotenv
```

Create a `.env` file:

```bash
OPENAI_API_KEY=your_api_key_here
```

## Run

Start the interactive harness:

```bash
python3 harness.py
```

Use `/exit` to leave the interactive harness.

Or pass a single task:

```bash
python3 harness.py "Create a folder called notes and save a short hello.txt file inside it."
```

## Python Usage

```python
from harness import Harness

harness = Harness(model_name="gpt-5.4-mini", verbose=True)

harness.add_task("Who is the current president of the United States?")
harness.add_task("Summarize the previous answer in five words.")
```

The same `Harness` instance keeps the agent memory, so follow-up tasks can use the
prior conversation, tool calls, and loaded file context.

## Files

- `agent.py`: core agent loop and OpenAI tool-call dispatch
- `harness.py`: user-facing harness and CLI
- `tools.py`: web and file-management tools
- `test_agent.py`: small example script

## Notes

File tools and CLI command working directories are scoped to the current workspace
root. Commands return stdout, stderr, exit code, duration, and timeout status.
Subagents run with isolated conversation memory, receive the same base tools as
the main agent, and are capped by a configurable delegation depth.
