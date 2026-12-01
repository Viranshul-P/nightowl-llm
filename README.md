# nightowl-llm

A small local AI playground that runs entirely on a laptop GPU.

## The agent (`agi.py`)

A command-line assistant that thinks with a model served by [Ollama](https://ollama.com) and acts
through tools: PowerShell, reading/writing files, web search, fetching pages and a long-term memory file.
Anything that runs commands, writes files or goes online asks for permission first.

```powershell
pip install -r requirements.txt
ollama pull qwen3:8b
python agi.py                 # chat
python agi.py "<goal>"        # one goal, then exit
$env:AGI_MODEL="qwen3:4b-instruct"   # use another model
```

Tests (no model needed): `python test_agi.py`
