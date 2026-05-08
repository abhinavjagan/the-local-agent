param(
    [string]$Model = "qwen3:1.7b"
)

$ErrorActionPreference = "Stop"

if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "Ollama is not installed or not on PATH."
    Write-Host "Install it from https://ollama.com/download, reopen PowerShell, then rerun:"
    Write-Host "  .\setup_ollama.ps1 -Model $Model"
    exit 1
}

Write-Host "Pulling Ollama model: $Model"
ollama pull $Model

Write-Host ""
Write-Host "Quick model smoke test:"
ollama run $Model "What is sqrt(144) plus 8?"

Write-Host ""
Write-Host "Then verify the agent with:"
Write-Host "  python verify_agent_e2e.py --real"
