import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from tools import FileTools, web_search


DEFAULT_SYSTEM_PROMPT = """
You are a small coding harness assistant.
Use web_search whenever the answer may require current, recent, external, or
factual information that is not already present in the conversation.
If web_search returns no results or warnings, say that the search did not return
usable results instead of guessing from memory.
Use load_file before editing an existing file.
Use create_folder before saving files into a new folder.
Use edit_file to modify loaded file context.
Use save_file to write changes to disk.
Keep answers concise and mention files you changed.
""".strip()


class Harness:
    """
    Small harness that wires the Agent runtime to web and file-management tools.
    """

    def __init__(
        self,
        client: OpenAI | None = None,
        workspace_root: str | Path = ".",
        model_name: str = "gpt-5.4-mini",
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        verbose: bool = True,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.task_count = 0
        self.tasks: list[str] = []
        self.file_tools = FileTools(self.workspace_root)
        self.agent = Agent(
            model=client or OpenAI(),
            system_prompt=system_prompt,
            tools=[
                web_search,
                self.file_tools.load_file,
                self.file_tools.create_folder,
                self.file_tools.edit_file,
                self.file_tools.save_file,
            ],
            model_name=model_name,
            verbose=verbose,
        )

    def run(
        self,
        prompt: str,
        max_iterations: int = 10,
        force_tool: str | None = None,
    ) -> str:
        return self.add_task(
            prompt,
            max_iterations=max_iterations,
            force_tool=force_tool,
        )

    def add_task(
        self,
        task: str,
        max_iterations: int = 10,
        force_tool: str | None = None,
    ) -> str:
        """
        Add a new task to the existing agent context and run it.
        """
        self.task_count += 1
        self.tasks.append(task)
        contextual_task = f"Task {self.task_count}: {task}"
        return self.agent.run(
            contextual_task,
            max_iterations=max_iterations,
            force_tool=force_tool,
        )

    def context_summary(self) -> dict[str, object]:
        """
        Return a small summary of the currently retained harness context.
        """
        return {
            "tasks": self.tasks,
            "loaded_files": sorted(self.file_tools.context),
            "memory_messages": len(self.agent.memory),
        }


def main() -> None:
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Please set OPENAI_API_KEY before running the harness.")

    harness = Harness(workspace_root=Path.cwd())
    prompt = " ".join(sys.argv[1:]).strip()
    if prompt:
        harness.add_task(prompt)
        return

    print("Agent harness started. Enter a task, or 'exit' to quit.")
    while True:
        prompt = input("\nTask: ").strip()
        if prompt.lower() in {"exit", "quit", "q"}:
            break
        if not prompt:
            continue
        harness.add_task(prompt)


if __name__ == "__main__":
    main()
