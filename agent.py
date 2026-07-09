import json
import inspect
import os
import re
import shutil
import sys
import textwrap
from collections.abc import Callable, Iterable
from typing import Any, get_origin

from openai import Client


class Agent:

    def __init__(
        self,
        model: Client,
        system_prompt: str,
        tools: dict[str, Callable[..., Any]] | Iterable[Callable[..., Any]] | None = None,
        model_name: str = "gpt-4o-mini",
        verbose: bool = False,
        allow_subagents: bool = False,
        subagent_depth: int = 0,
        max_subagent_depth: int = 2,
        subagent_max_iterations: int = 8,
        subagent_verbose: bool = False,
        trace_callback: Callable[[dict[str, Any]], None] | None = None,
    ):
        """
        Constructor of the Agent runtime
        """
        self.model = model
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.base_tools = self._normalize_tools(tools)
        self.tools = dict(self.base_tools)
        self.verbose = verbose
        self.allow_subagents = allow_subagents
        self.subagent_depth = subagent_depth
        self.max_subagent_depth = max_subagent_depth
        self.subagent_max_iterations = subagent_max_iterations
        self.subagent_verbose = subagent_verbose
        self.trace_callback = trace_callback
        if self.allow_subagents and self.subagent_depth < self.max_subagent_depth:
            self.tools["spawn_subagent"] = self.spawn_subagent
        self._use_color = sys.stdout.isatty() and not os.environ.get("NO_COLOR")
        self.memory = [
            {
                "role": "system",
                "content": self.system_prompt,
            }
        ]

    def run(
        self,
        user_prompt: str,
        max_iterations: int = 5,
        verbose: bool | None = None,
        force_tool: str | None = None,
    ) -> str:
        """
        Runs agent for multiple iterations to finish job defined
        in the user prompt

        :param user_prompt: task to do
        :param max_iterations: maximum amount of iterations
        :param verbose: whether to print each turn and tool call
        :param force_tool: force a specific tool on the first model turn
        """

        show_trace = self.verbose if verbose is None else verbose
        self.memory.append(
            {
                "role": "user",
                "content": user_prompt,
            }
        )
        if show_trace:
            self._print_user_message(user_prompt)
        self._emit_trace("task", content=user_prompt)

        for iteration in range(1, max_iterations + 1):
            if show_trace:
                self._print_turn_start(iteration, max_iterations)
            self._emit_trace(
                "turn",
                iteration=iteration,
                max_iterations=max_iterations,
                model=self.model_name,
            )

            request = {
                "model": self.model_name,
                "messages": self.memory,
            }
            if self.tools:
                request["tools"] = self._tool_schemas()
                request["tool_choice"] = "auto"
            if force_tool and iteration == 1:
                request["tool_choice"] = {
                    "type": "function",
                    "function": {"name": force_tool},
                }

            response = self.model.chat.completions.create(**request)
            message = response.choices[0].message
            self.memory.append(message.model_dump(exclude_none=True))

            if not message.tool_calls:
                if show_trace:
                    self._print_assistant_message(message.content or "")
                self._emit_trace("assistant", content=message.content or "")
                return message.content or ""

            if show_trace and message.content:
                self._print_assistant_message(message.content)
            if message.content:
                self._emit_trace("assistant", content=message.content)

            for tool_call in message.tool_calls:
                if show_trace:
                    self._print_tool_call(tool_call)
                self._emit_trace(
                    "tool_call",
                    tool_call_id=tool_call.id,
                    name=tool_call.function.name,
                    summary=self._summarize_mapping(
                        self._parse_json(tool_call.function.arguments or "{}")
                    ),
                )
                result = self._execute_tool_call(tool_call)
                serialized_result = self._serialize_tool_result(result)
                if show_trace:
                    self._print_tool_result(tool_call, serialized_result)
                self._emit_trace(
                    "tool_result",
                    tool_call_id=tool_call.id,
                    name=tool_call.function.name,
                    summary=self._summarize_tool_result(
                        self._parse_json(serialized_result)
                    ),
                )
                self.memory.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": serialized_result,
                })

        raise RuntimeError(
            f"Agent did not finish within {max_iterations} iterations."
        )

    def _normalize_tools(
        self,
        tools: dict[str, Callable[..., Any]] | Iterable[Callable[..., Any]] | None,
    ) -> dict[str, Callable[..., Any]]:
        """
        Converts tool lists like [web_search] into {"web_search": web_search}.
        """
        if tools is None:
            return {}
        if isinstance(tools, dict):
            return tools

        normalized = {}
        for tool in tools:
            normalized[tool.__name__] = tool
        return normalized

    def spawn_subagent(
        self,
        system_prompt: str,
        task: str,
        max_iterations: int = 8,
    ) -> dict[str, Any]:
        """
        Spawn a synchronous subagent for a focused subtask. Provide the subagent
        system prompt and the task it should complete. The main agent waits for
        the subagent to finish and receives only the final result.
        """
        if self.subagent_depth >= self.max_subagent_depth:
            return {
                "error": "Maximum subagent depth reached.",
                "depth": self.subagent_depth,
                "max_depth": self.max_subagent_depth,
            }

        max_iterations = max(1, min(max_iterations, self.subagent_max_iterations))
        self._emit_trace(
            "subagent_start",
            system_prompt=system_prompt,
            task=task,
            max_iterations=max_iterations,
        )
        subagent = Agent(
            model=self.model,
            system_prompt=system_prompt,
            tools=self.base_tools,
            model_name=self.model_name,
            verbose=self.subagent_verbose,
            allow_subagents=self.allow_subagents,
            subagent_depth=self.subagent_depth + 1,
            max_subagent_depth=self.max_subagent_depth,
            subagent_max_iterations=self.subagent_max_iterations,
            subagent_verbose=self.subagent_verbose,
            trace_callback=self.trace_callback,
        )

        try:
            output = subagent.run(task, max_iterations=max_iterations)
            self._emit_trace(
                "subagent_finish",
                status="completed",
                depth=subagent.subagent_depth,
                output=output,
            )
            return {
                "subagent": "completed",
                "depth": subagent.subagent_depth,
                "iterations_limit": max_iterations,
                "messages": len(subagent.memory),
                "output": output,
            }
        except Exception as exc:
            self._emit_trace(
                "subagent_finish",
                status="failed",
                depth=subagent.subagent_depth,
                error=str(exc),
            )
            return {
                "subagent": "failed",
                "depth": subagent.subagent_depth,
                "iterations_limit": max_iterations,
                "error": str(exc),
            }

    def _emit_trace(self, event_type: str, **payload: Any) -> None:
        if self.trace_callback is None:
            return

        event = {
            "type": event_type,
            "depth": self.subagent_depth,
            **payload,
        }
        self.trace_callback(event)

    def _tool_schemas(self) -> list[dict[str, Any]]:
        """
        Builds OpenAI-compatible function tool schemas from registered callables.
        """
        schemas = []
        for name, function in self.tools.items():
            signature = inspect.signature(function)
            properties = {}
            required = []

            for parameter_name, parameter in signature.parameters.items():
                properties[parameter_name] = {
                    "type": self._json_schema_type(parameter.annotation),
                }
                if parameter.default is inspect.Parameter.empty:
                    required.append(parameter_name)

            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": name,
                        "description": function.__doc__ or "",
                        "parameters": {
                            "type": "object",
                            "properties": properties,
                            "required": required,
                            "additionalProperties": False,
                        },
                    },
                }
            )
        return schemas

    def _json_schema_type(self, annotation: Any) -> str:
        """
        Converts common Python annotations into JSON schema scalar types.
        """
        origin = get_origin(annotation)
        if origin is not None:
            annotation = origin

        if annotation is str:
            return "string"
        if annotation is int:
            return "integer"
        if annotation is float:
            return "number"
        if annotation is bool:
            return "boolean"
        if annotation is list:
            return "array"
        if annotation is dict:
            return "object"
        return "string"

    def _execute_tool_call(self, tool_call: Any) -> Any:
        """
        Executes a model-requested tool call and returns either its result or an error payload.
        """
        name = tool_call.function.name
        function = self.tools.get(name)
        if function is None:
            return {"error": f"Tool '{name}' is not registered."}

        try:
            arguments = json.loads(tool_call.function.arguments or "{}")
        except json.JSONDecodeError as exc:
            return {"error": f"Invalid JSON arguments for tool '{name}': {exc}"}

        if not isinstance(arguments, dict):
            return {"error": f"Tool '{name}' arguments must be a JSON object."}

        try:
            return function(**arguments)
        except Exception as exc:
            return {"error": f"Tool '{name}' failed: {exc}"}

    def _serialize_tool_result(self, result: Any) -> str:
        """
        Serializes tool output into the string content expected by chat completions.
        """
        if isinstance(result, str):
            return result

        try:
            return json.dumps(result, ensure_ascii=False)
        except TypeError:
            return str(result)

    def _print_user_message(self, content: str) -> None:
        self._print_panel("Task", content)

    def _print_turn_start(self, iteration: int, max_iterations: int) -> None:
        content = f"Turn {iteration:02d}/{max_iterations:02d} | model {self.model_name}"
        self._print_panel("Trace", content, compact=True)

    def _print_assistant_message(self, content: str) -> None:
        self._print_panel("Action", content or "(no text content)")

    def _print_tool_call(self, tool_call: Any) -> None:
        name = tool_call.function.name
        arguments = self._parse_json(tool_call.function.arguments or "{}")

        content = "\n".join(
            [
                self._muted(f"id {tool_call.id}"),
                self._summarize_mapping(arguments),
            ]
        )
        self._print_panel(f"Tool Action: {name}", content, compact=True)

    def _print_tool_result(self, tool_call: Any, result: str) -> None:
        parsed_result = self._parse_json(result)
        content = "\n".join(
            [
                self._muted(f"id {tool_call.id}"),
                self._summarize_tool_result(parsed_result),
            ]
        )
        self._print_panel("Trace Result", content, compact=True)

    def _parse_json(self, value: str) -> Any:
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value

    def _format_json(self, value: str) -> str:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return json.dumps(parsed, ensure_ascii=False, indent=2)

    def _summarize_mapping(self, value: Any) -> str:
        if not isinstance(value, dict):
            return self._short_text(str(value))

        if not value:
            return self._muted("no arguments")

        parts = []
        for key, item in value.items():
            parts.append(f"{key}={self._short_value(item)}")
        return " | ".join(parts)

    def _summarize_tool_result(self, value: Any) -> str:
        if not isinstance(value, dict):
            return self._short_text(str(value))

        if value.get("error"):
            return f"error={self._short_value(value['error'])}"

        summary = []
        if "subagent" in value:
            summary.append(f"subagent={value.get('subagent')}")
        if "depth" in value:
            summary.append(f"depth={value.get('depth')}")
        if "exit_code" in value:
            summary.append(f"exit_code={value.get('exit_code')}")
        if "status" in value:
            summary.append(f"status={value.get('status')}")
        if value.get("timed_out") is True:
            summary.append("timed_out=true")
        if value.get("saved") is True:
            summary.append("saved=true")
        if value.get("loaded") is True:
            summary.append("loaded=true")
        if value.get("created") is True:
            summary.append("created=true")
        if "path" in value:
            summary.append(f"path={self._short_value(value['path'])}")
        if "cwd" in value:
            summary.append(f"cwd={self._short_value(value['cwd'])}")
        if "url" in value:
            summary.append(f"url={self._short_value(value['url'])}")
        if "title" in value and value["title"]:
            summary.append(f"title={self._short_value(value['title'])}")
        if "results" in value and isinstance(value["results"], list):
            summary.append(f"results={len(value['results'])}")
        if "replacements" in value:
            summary.append(f"replacements={value['replacements']}")
        if "characters" in value:
            summary.append(f"characters={value['characters']}")
        if "stdout" in value and value["stdout"]:
            summary.append(f"stdout={self._short_value(value['stdout'])}")
        if "stderr" in value and value["stderr"]:
            summary.append(f"stderr={self._short_value(value['stderr'])}")
        if "output" in value and value["output"]:
            summary.append(f"output={self._short_value(value['output'])}")
        if value.get("warnings"):
            summary.append(f"warnings={len(value['warnings'])}")

        return " | ".join(summary) or "ok"

    def _short_value(self, value: Any, limit: int = 96) -> str:
        if isinstance(value, list):
            return f"[{len(value)} items]"
        if isinstance(value, dict):
            return f"{{{len(value)} keys}}"
        return self._short_text(str(value), limit)

    def _short_text(self, text: str, limit: int = 96) -> str:
        text = " ".join(text.split())
        if len(text) <= limit:
            return text
        return text[: limit - 3].rstrip() + "..."

    def _print_panel(self, title: str, content: str, compact: bool = False) -> None:
        author, flair = self._comment_identity(title)
        body = content.rstrip() if content else ""
        header_prefix, body_prefix = self._comment_prefixes()
        width = self._terminal_width() - self._visible_len(body_prefix)
        width = max(24, width)

        print()
        print(f"{header_prefix}{self._accent(author)} {self._muted('·')} {self._muted(flair)}")
        if body:
            lines = self._wrap_text(body, width).splitlines()
            for line in lines:
                print(f"{body_prefix}{line}")

    def _comment_identity(self, title: str) -> tuple[str, str]:
        if title == "Task":
            if self.subagent_depth == 0:
                return "u/you", "task"
            return f"u/subagent_{self.subagent_depth}", "task"
        if title == "Action":
            return self._agent_username(), "answer"
        if title == "Trace":
            return self._agent_username(), "thinking"
        if title.startswith("Tool Action: "):
            return self._agent_username(), title.replace("Tool Action: ", "calls ")
        if title == "Trace Result":
            return "u/tool", "result"
        return self._agent_username(), title.lower()

    def _agent_username(self) -> str:
        if self.subagent_depth == 0:
            return "u/main_agent"
        return f"u/subagent_{self.subagent_depth}"

    def _comment_prefixes(self) -> tuple[str, str]:
        if self.subagent_depth == 0:
            return "", f"{self._muted('|')} "

        indent = "    " * self.subagent_depth
        return (
            f"{indent}{self._muted('|--')} ",
            f"{indent}{self._muted('|  ')} ",
        )

    def _terminal_width(self) -> int:
        return min(shutil.get_terminal_size((88, 24)).columns, 96)

    def _wrap_text(self, content: str, width: int | None = None) -> str:
        width = width or self._terminal_width()
        wrapped_lines = []
        for line in content.splitlines():
            if not line.strip():
                wrapped_lines.append("")
                continue
            wrapped_lines.extend(
                textwrap.wrap(
                    line,
                    width=width,
                    break_long_words=True,
                    break_on_hyphens=False,
                )
                or [""]
            )
        return "\n".join(wrapped_lines)

    def _indent(self, content: str) -> str:
        return textwrap.indent(content, "  ")

    def _subtle_label(self, text: str) -> str:
        return self._muted(text.title())

    def _top_border(self, title: str, width: int) -> str:
        max_title_width = max(1, width - 6)
        title = self._short_text(title, max_title_width)
        label = f" {title} "
        remaining = max(0, width - len(label) - 2)
        return self._border("+" + label + ("-" * remaining) + "+")

    def _bottom_border(self, width: int) -> str:
        return self._border("+" + ("-" * (width - 2)) + "+")

    def _panel_line(self, content: str, width: int) -> str:
        visible_length = self._visible_len(content)
        padding = " " * max(0, width - visible_length)
        return f"{self._border('|')} {content}{padding} {self._border('|')}"

    def _visible_len(self, text: str) -> int:
        return len(re.sub(r"\033\[[0-9;]*m", "", text))

    def _border(self, text: str) -> str:
        if not self._use_color:
            return text
        return f"\033[38;5;29m{text}\033[0m"

    def _accent(self, text: str) -> str:
        if not self._use_color:
            return text
        return f"\033[1;38;5;47m{text}\033[0m"

    def _muted(self, text: str) -> str:
        if not self._use_color:
            return text
        return f"\033[38;5;65m{text}\033[0m"
