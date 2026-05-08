# Local Ollama Agent

Compact local agent using Ollama-hosted Qwen and a small tool loop.

## Files

- `langchain_setup.py` - agent runtime and CLI
- `verify_agent_e2e.py` - fast checks, plus optional real Ollama check
- `xtts_voice.py` - Coqui XTTS-v2 voice output
- `setup_ollama.ps1` - pulls and smoke-tests the configured model
- `requirements.txt` - Python dependencies
- `.env.example` - configuration template

## Setup

```powershell
Copy-Item .env.example .env
python -m pip install -r requirements.txt
.\setup_ollama.ps1
```

Default model:

```env
OLLAMA_MODEL=qwen3:1.7b
OLLAMA_BASE_URL=http://localhost:11434
```

## Run

Single prompt:

```powershell
python langchain_setup.py "What is sqrt(144) plus 8?"
```

Interactive chat:

```powershell
python langchain_setup.py
```

List tools:

```powershell
python langchain_setup.py --list-tools
```

Voice conversation with Coqui XTTS-v2:

```powershell
python langchain_setup.py --voice --speaker "Ana Florence"
```

Single voiced reply:

```powershell
python langchain_setup.py --voice --speaker "Ana Florence" "Tell me the current time."
```

You can also clone a specific voice with `--speaker-wav .\voice_sample.wav`.
Generated replies are saved under `audio/` by default and played automatically
on Windows. Use `--no-play` to only save the WAV files.

On first XTTS-v2 download, Coqui asks you to confirm either a commercial license
or the non-commercial CPML terms. After you confirm, the model files are cached
locally.

## Verify

```powershell
python verify_agent_e2e.py
python verify_agent_e2e.py --real
```

## What Makes It An Agent

The Qwen model generates the next action. The Python loop executes tools, feeds
the observation back to the model, and asks for a final answer.

Available tools:

- `calculator`
- `current_time`
- `list_workspace`
- `read_workspace_file`
- `search_workspace`
