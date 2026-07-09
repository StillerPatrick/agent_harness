import json
import re
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any


def web_search(query: str, max_results: int = 3) -> dict[str, Any]:
    """
    Search the web for current, recent, external, or factual information.
    Use this before answering questions about current public facts, news, people,
    organizations, software versions, prices, laws, or anything that may have changed.
    """
    params = urllib.parse.urlencode(
        {
            "q": query,
            "format": "json",
            "no_html": "1",
            "skip_disambig": "1",
        }
    )
    request = urllib.request.Request(
        f"https://api.duckduckgo.com/?{params}",
        headers={"User-Agent": "agent-harness-test/1.0"},
    )

    errors = []
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        errors.append(f"Instant answer request failed: {exc}")
        data = {}
    except TimeoutError as exc:
        errors.append(f"Instant answer request timed out: {exc}")
        data = {}
    except json.JSONDecodeError as exc:
        errors.append(f"Instant answer returned invalid JSON: {exc}")
        data = {}

    results = []
    if data.get("AbstractText"):
        results.append(
            {
                "title": data.get("Heading") or query,
                "snippet": data["AbstractText"],
                "url": data.get("AbstractURL"),
            }
        )

    for topic in data.get("RelatedTopics", []):
        if len(results) >= max_results:
            break

        nested_topics = topic["Topics"] if "Topics" in topic else [topic]
        for nested_topic in nested_topics:
            if len(results) >= max_results:
                break
            if nested_topic.get("Text"):
                results.append(
                    {
                        "title": nested_topic.get("FirstURL", "").rsplit("/", 1)[-1],
                        "snippet": nested_topic["Text"],
                        "url": nested_topic.get("FirstURL"),
                    }
                )

    if not results:
        lite_results = _duckduckgo_lite_search(query, max_results)
        errors.extend(lite_results.get("errors", []))
        results = lite_results["results"]

    output = {
        "query": query,
        "results": results[:max_results],
    }
    if errors:
        output["warnings"] = errors
    return output


def fetch_url(url: str, max_characters: int = 12000) -> dict[str, Any]:
    """
    Fetch a specific HTTP or HTTPS URL and return readable page text. Use this
    after web_search when you need to inspect a result page directly.
    """
    parsed_url = urllib.parse.urlparse(url)
    if parsed_url.scheme not in {"http", "https"}:
        return {
            "url": url,
            "error": "Only http and https URLs can be fetched.",
        }

    max_characters = max(1000, min(max_characters, 30000))
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "agent-harness-test/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            raw_content = response.read(max_characters * 4)
            final_url = response.geturl()
            status = response.status
            content_type = response.headers.get("Content-Type", "")
    except urllib.error.HTTPError as exc:
        return {
            "url": url,
            "status": exc.code,
            "error": f"HTTP request failed: {exc.reason}",
        }
    except urllib.error.URLError as exc:
        return {
            "url": url,
            "error": f"URL request failed: {exc}",
        }
    except TimeoutError as exc:
        return {
            "url": url,
            "error": f"URL request timed out: {exc}",
        }

    encoding = _encoding_from_content_type(content_type) or "utf-8"
    decoded_content = raw_content.decode(encoding, errors="replace")
    if "html" in content_type.lower():
        parser = ReadableHTMLParser()
        parser.feed(decoded_content)
        title = parser.title
        text = parser.text()
    else:
        title = ""
        text = decoded_content

    text = _clean_whitespace(text)
    truncated = len(text) > max_characters
    if truncated:
        text = text[:max_characters].rstrip()

    return {
        "url": final_url,
        "status": status,
        "content_type": content_type,
        "title": title,
        "text": text,
        "characters": len(text),
        "truncated": truncated,
    }


def _encoding_from_content_type(content_type: str) -> str | None:
    match = re.search(r"charset=([\w.-]+)", content_type, re.IGNORECASE)
    if match:
        return match.group(1)
    return None


def _clean_whitespace(text: str) -> str:
    lines = []
    for line in text.splitlines():
        cleaned = re.sub(r"\s+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _duckduckgo_lite_search(query: str, max_results: int) -> dict[str, Any]:
    params = urllib.parse.urlencode({"q": query})
    request = urllib.request.Request(
        f"https://lite.duckduckgo.com/lite/?{params}",
        headers={"User-Agent": "agent-harness-test/1.0"},
    )

    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            html = response.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as exc:
        return {"results": [], "errors": [f"Lite search request failed: {exc}"]}
    except TimeoutError as exc:
        return {"results": [], "errors": [f"Lite search request timed out: {exc}"]}

    parser = DuckDuckGoLiteParser(max_results=max_results)
    parser.feed(html)
    return {"results": parser.results, "errors": []}


class DuckDuckGoLiteParser(HTMLParser):
    def __init__(self, max_results: int):
        super().__init__()
        self.max_results = max_results
        self.results: list[dict[str, str]] = []
        self._current_link: str | None = None
        self._current_title: list[str] = []
        self._capture_link = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if len(self.results) >= self.max_results:
            return

        attrs_dict = dict(attrs)
        href = attrs_dict.get("href")
        if tag == "a" and href and "/l/?" in href:
            self._capture_link = True
            self._current_link = self._clean_url(href)
            self._current_title = []

    def handle_data(self, data: str) -> None:
        if self._capture_link:
            text = data.strip()
            if text:
                self._current_title.append(text)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or not self._capture_link or not self._current_link:
            return

        title = " ".join(self._current_title).strip()
        if title:
            self.results.append(
                {
                    "title": unescape(title),
                    "snippet": "",
                    "url": self._current_link,
                }
            )

        self._capture_link = False
        self._current_link = None
        self._current_title = []

    def _clean_url(self, href: str) -> str:
        parsed_href = urllib.parse.urlparse(unescape(href))
        query_params = urllib.parse.parse_qs(parsed_href.query)
        target = query_params.get("uddg", [""])[0]
        if target:
            return urllib.parse.unquote(target)

        href = re.sub(r"^//", "https://", href)
        return href


class ReadableHTMLParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.title = ""
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self._skip_depth = 0
        self._capture_title = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag == "title":
            self._capture_title = True

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1
        if tag == "title":
            self._capture_title = False
            self.title = unescape(" ".join(self._title_parts).strip())

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return

        text = data.strip()
        if not text:
            return

        if self._capture_title:
            self._title_parts.append(text)
        else:
            self._text_parts.append(text)

    def text(self) -> str:
        return unescape("\n".join(self._text_parts))


TOOLS = {
    "fetch_url": fetch_url,
    "web_search": web_search,
}


class FileTools:
    """
    File management tools scoped to a single workspace root.
    """

    def __init__(self, workspace_root: str | Path = "."):
        self.workspace_root = Path(workspace_root).resolve()
        self.context: dict[str, str] = {}

    def load_file(self, path: str) -> dict[str, Any]:
        """
        Load a workspace file into the agent context and return its text content.
        """
        try:
            file_path = self._resolve_workspace_path(path)
            if not file_path.is_file():
                return {"path": path, "error": "File does not exist."}

            content = file_path.read_text(encoding="utf-8")
            relative_path = self._relative_path(file_path)
            self.context[relative_path] = content
            return {
                "path": relative_path,
                "content": content,
                "characters": len(content),
                "loaded": True,
            }
        except Exception as exc:
            return {"path": path, "error": str(exc)}

    def create_folder(self, path: str) -> dict[str, Any]:
        """
        Create a folder inside the workspace.
        """
        try:
            folder_path = self._resolve_workspace_path(path)
            folder_path.mkdir(parents=True, exist_ok=True)
            return {
                "path": self._relative_path(folder_path),
                "created": True,
                "exists": folder_path.is_dir(),
            }
        except Exception as exc:
            return {"path": path, "error": str(exc)}

    def edit_file(
        self,
        path: str,
        old_text: str,
        new_text: str,
        replace_all: bool = False,
    ) -> dict[str, Any]:
        """
        Edit a loaded file in context by replacing exact text.
        """
        try:
            file_path = self._resolve_workspace_path(path)
            relative_path = self._relative_path(file_path)
            content = self.context.get(relative_path)

            if content is None:
                return {
                    "path": relative_path,
                    "error": "File is not loaded. Call load_file first.",
                }
            if old_text == "":
                return {
                    "path": relative_path,
                    "error": "old_text must not be empty.",
                }

            matches = content.count(old_text)
            if matches == 0:
                return {
                    "path": relative_path,
                    "error": "old_text was not found in the loaded file.",
                }

            count = matches if replace_all else 1
            self.context[relative_path] = content.replace(old_text, new_text, count)
            return {
                "path": relative_path,
                "replacements": count,
                "saved": False,
                "message": "Edit applied in context. Call save_file to write it.",
            }
        except Exception as exc:
            return {"path": path, "error": str(exc)}

    def save_file(
        self,
        path: str,
        content: str = "",
        use_context: bool = True,
    ) -> dict[str, Any]:
        """
        Save content to a workspace file, using loaded context by default.
        """
        try:
            file_path = self._resolve_workspace_path(path)
            relative_path = self._relative_path(file_path)

            if use_context:
                content_to_save = self.context.get(relative_path)
                if content_to_save is None:
                    if content == "":
                        return {
                            "path": relative_path,
                            "error": "No loaded context found. Provide content or call load_file first.",
                        }
                    content_to_save = content
            else:
                content_to_save = content

            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(content_to_save, encoding="utf-8")
            self.context[relative_path] = content_to_save
            return {
                "path": relative_path,
                "characters": len(content_to_save),
                "saved": True,
            }
        except Exception as exc:
            return {"path": path, "error": str(exc)}

    def _resolve_workspace_path(self, path: str) -> Path:
        file_path = (self.workspace_root / path).resolve()
        try:
            file_path.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError("Path must stay inside the workspace root.") from exc
        return file_path

    def _relative_path(self, path: Path) -> str:
        return str(path.relative_to(self.workspace_root))


class CliTools:
    """
    CLI command tools scoped to a single workspace root.
    """

    def __init__(self, workspace_root: str | Path = "."):
        self.workspace_root = Path(workspace_root).resolve()

    def run_cli_command(
        self,
        command: str,
        cwd: str = ".",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """
        Run a CLI command from inside the workspace and return stdout, stderr,
        and the exit code. Use this for checks, tests, file inspection, and
        project-local commands.
        """
        started_at = time.monotonic()
        timeout_seconds = max(1, min(timeout_seconds, 120))

        try:
            working_directory = self._resolve_workspace_path(cwd)
            if not working_directory.is_dir():
                return {
                    "command": command,
                    "cwd": cwd,
                    "error": "cwd must be an existing directory inside the workspace.",
                }

            completed = subprocess.run(
                command,
                cwd=working_directory,
                shell=True,
                text=True,
                capture_output=True,
                timeout=timeout_seconds,
            )
            return {
                "command": command,
                "cwd": self._relative_path(working_directory),
                "exit_code": completed.returncode,
                "stdout": self._truncate(completed.stdout),
                "stderr": self._truncate(completed.stderr),
                "duration_seconds": round(time.monotonic() - started_at, 3),
                "timed_out": False,
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "command": command,
                "cwd": cwd,
                "exit_code": None,
                "stdout": self._truncate(exc.stdout or ""),
                "stderr": self._truncate(exc.stderr or ""),
                "duration_seconds": round(time.monotonic() - started_at, 3),
                "timed_out": True,
                "error": f"Command timed out after {timeout_seconds} seconds.",
            }
        except Exception as exc:
            return {
                "command": command,
                "cwd": cwd,
                "error": str(exc),
            }

    def _resolve_workspace_path(self, path: str) -> Path:
        directory = (self.workspace_root / path).resolve()
        try:
            directory.relative_to(self.workspace_root)
        except ValueError as exc:
            raise ValueError("cwd must stay inside the workspace root.") from exc
        return directory

    def _relative_path(self, path: Path) -> str:
        return str(path.relative_to(self.workspace_root)) or "."

    def _truncate(self, text: str | bytes, limit: int = 12000) -> str:
        if isinstance(text, bytes):
            text = text.decode("utf-8", errors="replace")
        if len(text) <= limit:
            return text
        return text[:limit] + "\n... output truncated ..."
