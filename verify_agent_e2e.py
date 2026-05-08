from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request


class MockLLM:
    def chat(self, messages: list[dict[str, str]], json_mode: bool = False) -> str:
        text = "\n".join(message["content"] for message in messages)
        if "Observation:" not in text:
            return json.dumps({"tool": "calculator", "tool_input": "25 * 4 + 10"})
        return json.dumps({"final": "110"})


def verify_fast() -> None:
    from langchain_setup import Agent, build_langchain_tools, build_tools

    tools = build_tools()
    assert tools["calculator"].run("sqrt(144) + 8") == "20.0"
    assert "langchain_setup.py" in tools["list_workspace"].run(".")
    assert "110" in Agent(llm=MockLLM(), tools=tools).invoke("What is 25 * 4 + 10?")
    assert len(build_langchain_tools()) >= 3


def verify_ollama() -> None:
    from langchain_setup import create_agent

    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    model = os.getenv("OLLAMA_MODEL", "qwen3:1.7b")

    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=5) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ollama is not reachable at {base_url}. Run: ollama pull {model}") from exc

    installed = {item.get("name") or item.get("model") for item in payload.get("models", [])}
    if model not in installed:
        raise RuntimeError(f"Ollama model '{model}' is not installed. Run: ollama pull {model}")

    answer = create_agent().invoke("Use the calculator tool: what is sqrt(144) plus 8?")
    assert "20" in answer, answer
    print(answer)


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify the local Ollama agent.")
    parser.add_argument("--real", action="store_true", help="Also call the real Ollama model.")
    args = parser.parse_args()

    verify_fast()
    print("Fast checks passed.")
    if args.real:
        verify_ollama()
        print("Real Ollama check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
