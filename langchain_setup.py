from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import os
import re
import urllib.request
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from xtts_voice import XTTSVoice

ROOT = Path(__file__).resolve().parent


def load_env(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


load_env()


def workspace_path(path: str) -> Path:
    resolved = (ROOT / (path or ".")).resolve()
    if resolved != ROOT and ROOT not in resolved.parents:
        raise ValueError("Path must stay inside the workspace.")
    return resolved


def calculate(expression: str) -> str:
    operators: dict[type[ast.AST], Callable[..., Any]] = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv,
        ast.Mod: operator.mod,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }
    functions = {
        "abs": abs,
        "round": round,
        "sqrt": math.sqrt,
        "sin": math.sin,
        "cos": math.cos,
        "tan": math.tan,
        "log": math.log,
        "log10": math.log10,
        "floor": math.floor,
        "ceil": math.ceil,
    }
    constants = {"pi": math.pi, "e": math.e}

    def visit(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.left), visit(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in operators:
            return operators[type(node.op)](visit(node.operand))
        if isinstance(node, ast.Name) and node.id in constants:
            return constants[node.id]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in functions:
                raise ValueError(f"Unsupported function: {node.func.id}")
            return functions[node.func.id](*[visit(arg) for arg in node.args])
        raise ValueError("Only arithmetic expressions are supported.")

    return str(visit(ast.parse(expression, mode="eval").body))


def list_workspace(path: str) -> str:
    return "\n".join(item.name for item in sorted(workspace_path(path).iterdir()))


def read_workspace_file(path: str) -> str:
    return workspace_path(path).read_text(encoding="utf-8")[:8000]


def search_workspace(query: str) -> str:
    query = query.strip().lower()
    if not query:
        raise ValueError("Search query is required.")

    ignored = {"__pycache__", ".git", ".venv", "venv", "node_modules"}
    matches: list[str] = []
    for path in ROOT.rglob("*"):
        if any(part in ignored for part in path.parts) or not path.is_file():
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for line_no, line in enumerate(lines, start=1):
            if query in line.lower():
                rel = path.relative_to(ROOT)
                matches.append(f"{rel}:{line_no}: {line.strip()[:220]}")
                if len(matches) >= 30:
                    return "\n".join(matches)
    return "\n".join(matches) if matches else "No matches found."


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    func: Callable[[str], str]

    def run(self, value: str) -> str:
        try:
            return self.func(value)
        except Exception as exc:
            return f"Tool error: {exc}"


def build_tools() -> dict[str, Tool]:
    return {
        "calculator": Tool("calculator", "Evaluate arithmetic like 'sqrt(144) + 8'.", calculate),
        "current_time": Tool("current_time", "Return the current local date and time.", lambda _: datetime.now().astimezone().isoformat(timespec="seconds")),
        "list_workspace": Tool("list_workspace", "List files in a workspace path like '.'.", list_workspace),
        "read_workspace_file": Tool("read_workspace_file", "Read a UTF-8 file in the workspace.", read_workspace_file),
        "search_workspace": Tool("search_workspace", "Search workspace text files for a phrase.", search_workspace),
    }


class OllamaClient:
    def __init__(self) -> None:
        self.model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
        self.temperature = float(os.getenv("TEMPERATURE", "0.2"))
        self.max_tokens = int(os.getenv("MAX_NEW_TOKENS", "512"))

    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        if json_mode:
            payload["format"] = "json"

        request = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=300) as response:
            data = json.loads(response.read().decode("utf-8"))
        return str(data.get("message", {}).get("content", "")).strip()


class Agent:
    def __init__(self, llm: OllamaClient | None = None, tools: dict[str, Tool] | None = None) -> None:
        self.llm = llm or OllamaClient()
        self.tools = tools or build_tools()
        self.max_iterations = int(os.getenv("AGENT_MAX_ITERATIONS", "5"))
        self.history: list[dict[str, str]] = []
        self.last_tool_calls: list[dict[str, str]] = []

    def invoke(self, prompt: str) -> str:
        scratchpad = ""
        self.last_tool_calls = []

        for _ in range(self.max_iterations):
            messages = [
                {"role": "system", "content": self.system_prompt()},
                *self.history,
                {"role": "user", "content": prompt},
            ]
            if scratchpad:
                messages.append({"role": "user", "content": f"Tool results so far:\n{scratchpad}"})

            action = self.parse_action(self.llm.chat(messages, json_mode=True))
            if "final" in action:
                return self.remember(prompt, str(action["final"]).strip())

            tool_name = str(action.get("tool", "")).strip()
            tool_input = str(action.get("tool_input", "")).strip()
            tool = self.tools.get(tool_name)
            observation = tool.run(tool_input) if tool else f"Unknown tool: {tool_name}"
            self.last_tool_calls.append({"tool": tool_name, "tool_input": tool_input, "observation": observation})
            scratchpad += f"\nTool: {tool_name}\nInput: {tool_input}\nObservation: {observation}\n"

        final = self.llm.chat(
            [
                {"role": "system", "content": "Answer the user using the tool observations. Be concise."},
                {"role": "user", "content": f"Question: {prompt}\nObservations:{scratchpad}"},
            ]
        )
        return self.remember(prompt, final)

    def system_prompt(self) -> str:
        tools = "\n".join(f"- {tool.name}: {tool.description}" for tool in self.tools.values())
        return (
            "You are a local tool-using agent. Use tools when they help.\n"
            f"Available tools:\n{tools}\n\n"
            "Return exactly one JSON object and no markdown.\n"
            'Use a tool: {"thought":"why","tool":"calculator","tool_input":"2 + 2"}\n'
            'Finish: {"thought":"why","final":"answer"}'
        )

    def remember(self, prompt: str, answer: str) -> str:
        self.history.extend([{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}])
        return answer

    @staticmethod
    def parse_action(text: str) -> dict[str, Any]:
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {"final": text}
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, flags=re.DOTALL)
            if match:
                try:
                    parsed = json.loads(match.group(0))
                    return parsed if isinstance(parsed, dict) else {"final": text}
                except json.JSONDecodeError:
                    pass
        return {"final": text}


def create_agent() -> Agent:
    return Agent()


def build_langchain_tools() -> list[Any]:
    try:
        from langchain_core.tools import StructuredTool
    except ImportError:
        return list(build_tools().values())

    return [
        StructuredTool.from_function(func=tool.run, name=tool.name, description=tool.description)
        for tool in build_tools().values()
    ]


def chat_loop(agent: Agent, voice: XTTSVoice | None = None, play_voice: bool = True) -> None:
    print("Agent ready. Type 'exit' to quit.")
    turn = 1
    while True:
        prompt = input("You: ").strip()
        if prompt.lower() in {"exit", "quit"}:
            break
        if prompt:
            answer = agent.invoke(prompt)
            print(f"Agent: {answer}")
            if voice:
                path = voice.synthesize(answer, name=f"turn_{turn:03d}", play=play_voice)
                print(f"Audio: {path}")
            turn += 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local Ollama agent.")
    parser.add_argument("prompt", nargs="*", help="Prompt to send. Omit for interactive chat.")
    parser.add_argument("--list-tools", action="store_true", help="Show available tools and exit.")
    parser.add_argument("--voice", action="store_true", help="Speak agent replies with Coqui XTTS-v2.")
    parser.add_argument("--speaker-wav", default=None, help="Reference voice WAV for XTTS-v2 cloning.")
    parser.add_argument("--speaker", default=None, help="Built-in XTTS speaker name, for example 'Ana Florence'.")
    parser.add_argument("--language", default=None, help="XTTS language code. Defaults to XTTS_LANGUAGE or en.")
    parser.add_argument("--audio-dir", default=None, help="Directory for generated reply WAV files.")
    parser.add_argument("--no-play", action="store_true", help="Save audio without playing it.")
    args = parser.parse_args()

    if args.list_tools:
        for tool in build_tools().values():
            print(f"{tool.name}: {tool.description}")
        return 0

    agent = create_agent()
    voice = XTTSVoice(args.speaker_wav, args.speaker, args.language, args.audio_dir) if args.voice else None
    prompt = " ".join(args.prompt).strip()
    if prompt:
        answer = agent.invoke(prompt)
        print(answer)
        if voice:
            path = voice.synthesize(answer, play=not args.no_play)
            print(f"Audio: {path}")
    else:
        chat_loop(agent, voice=voice, play_voice=not args.no_play)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
