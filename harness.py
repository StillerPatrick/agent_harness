import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from agent import Agent
from tools import CliTools, FileTools, fetch_url, web_search


APP_NAME = "Agent Harness"

DEFAULT_SYSTEM_PROMPT = """
You are a small coding harness assistant.
Use web_search whenever the answer may require current, recent, external, or
factual information that is not already present in the conversation.
If web_search returns no results or warnings, say that the search did not return
usable results instead of guessing from memory.
Use fetch_url to read a specific web page after finding or receiving its URL.
Use load_file before editing an existing file.
Use create_folder before saving files into a new folder.
Use edit_file to modify loaded file context.
Use save_file to write changes to disk.
Use run_cli_command for project-local shell commands, tests, and checks.
Prefer short, bounded commands and inspect stdout, stderr, and exit_code.
Use spawn_subagent to orchestrate focused subtasks that would otherwise add too
much detail to your own context.
For web-heavy work, prefer spawning a subagent that uses web_search and fetch_url
to inspect sources, then summarizes only the parts needed for the main task.
Give each subagent a narrow system_prompt and a clear task. Ask it to return a
concise, source-aware summary instead of raw page text.
Wait for the subagent result, then use its final output to continue the main
task.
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
        max_subagent_depth: int = 2,
    ):
        self.workspace_root = Path(workspace_root).resolve()
        self.task_count = 0
        self.tasks: list[str] = []
        self.file_tools = FileTools(self.workspace_root)
        self.cli_tools = CliTools(self.workspace_root)
        self.agent = Agent(
            model=client or OpenAI(),
            system_prompt=system_prompt,
            tools=[
                web_search,
                fetch_url,
                self.file_tools.load_file,
                self.file_tools.create_folder,
                self.file_tools.edit_file,
                self.file_tools.save_file,
                self.cli_tools.run_cli_command,
            ],
            model_name=model_name,
            verbose=verbose,
            allow_subagents=True,
            max_subagent_depth=max_subagent_depth,
            subagent_verbose=verbose,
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


def print_welcome(workspace_root: Path, model_name: str) -> None:
    width = min(shutil.get_terminal_size((82, 24)).columns, 96)
    subtitle = "A focused workspace for web research, file edits, and small tasks."
    lines = [
        _accent(APP_NAME),
        subtitle,
        "",
        f"Model      {model_name}",
        f"Workspace  {workspace_root}",
        "",
        "Start with a task, keep adding follow-ups, and use /exit when you are done.",
    ]

    print()
    print(_top_border("Welcome", width))
    for line in lines:
        for wrapped_line in _wrap_text(line, width - 4):
            print(_panel_line(wrapped_line, width - 4))
    print(_bottom_border(width))


def _prompt() -> str:
    return "\n" + _border("Task") + _muted(" > ")


def _supports_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _top_border(title: str, width: int) -> str:
    max_title_width = max(1, width - 6)
    if len(title) > max_title_width:
        title = title[: max_title_width - 3].rstrip() + "..."
    label = f" {title} "
    remaining = max(0, width - len(label) - 2)
    return _border("+" + label + ("-" * remaining) + "+")


def _bottom_border(width: int) -> str:
    return _border("+" + ("-" * (width - 2)) + "+")


def _panel_line(content: str, width: int) -> str:
    visible_length = _visible_len(content)
    padding = " " * max(0, width - visible_length)
    return f"{_border('|')} {content}{padding} {_border('|')}"


def _wrap_text(content: str, width: int) -> list[str]:
    if not content.strip():
        return [""]
    return textwrap.wrap(
        content,
        width=width,
        break_long_words=True,
        break_on_hyphens=False,
    ) or [""]


def _visible_len(text: str) -> int:
    return len(re.sub(r"\033\[[0-9;]*m", "", text))


def _border(text: str) -> str:
    if not _supports_color():
        return text
    return f"\033[38;5;29m{text}\033[0m"


def _accent(text: str) -> str:
    if not _supports_color():
        return text
    return f"\033[1;38;5;47m{text}\033[0m"


def _muted(text: str) -> str:
    if not _supports_color():
        return text
    return f"\033[38;5;65m{text}\033[0m"


def main() -> None:
    load_dotenv()
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Please set OPENAI_API_KEY before running the harness.")

    workspace_root = Path.cwd()
    prompt = " ".join(sys.argv[1:]).strip()
    harness = Harness(workspace_root=workspace_root, verbose=True)
    if prompt:
        harness.add_task(prompt)
        return

    print_welcome(workspace_root, harness.agent.model_name)
    while True:
        prompt = input(_prompt()).strip()
        if prompt.lower() == "/exit":
            print("\nSession closed.")
            break
        if not prompt:
            continue
        harness.add_task(prompt)


if __name__ == "__main__":
    main()
