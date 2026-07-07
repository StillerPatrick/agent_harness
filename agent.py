import json
import inspect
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
    ):
        """
        Constructor of the Agent runtime
        """
        self.model = model
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.tools = self._normalize_tools(tools)
        self.verbose = verbose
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

        for iteration in range(1, max_iterations + 1):
            if show_trace:
                self._print_turn_start(iteration, max_iterations)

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
                return message.content or ""

            if show_trace and message.content:
                self._print_assistant_message(message.content)

            for tool_call in message.tool_calls:
                if show_trace:
                    self._print_tool_call(tool_call)
                result = self._execute_tool_call(tool_call)
                serialized_result = self._serialize_tool_result(result)
                if show_trace:
                    self._print_tool_result(tool_call, serialized_result)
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
        print("\n" + "=" * 72)
        print("USER")
        print("-" * 72)
        print(content)

    def _print_turn_start(self, iteration: int, max_iterations: int) -> None:
        print("\n" + "=" * 72)
        print(f"TURN {iteration}/{max_iterations} | model={self.model_name}")
        print("=" * 72)

    def _print_assistant_message(self, content: str) -> None:
        print("\nASSISTANT")
        print("-" * 72)
        print(content or "(no text content)")

    def _print_tool_call(self, tool_call: Any) -> None:
        name = tool_call.function.name
        arguments = self._format_json(tool_call.function.arguments or "{}")

        print("\nTOOL CALL")
        print("-" * 72)
        print(f"id:   {tool_call.id}")
        print(f"name: {name}")
        print("args:")
        print(arguments)

    def _print_tool_result(self, tool_call: Any, result: str) -> None:
        print("\nTOOL RESULT")
        print("-" * 72)
        print(f"tool_call_id: {tool_call.id}")
        print(self._format_json(result))

    def _format_json(self, value: str) -> str:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return value
        return json.dumps(parsed, ensure_ascii=False, indent=2)
