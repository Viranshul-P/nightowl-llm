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

## The learner (`mind.py`)

A small model (Qwen3-1.7B + LoRA) that learns by changing its own weights. Awake, it reads documents and
practices code puzzles it invents. Asleep, it turns what it experienced into training data, fine-tunes,
quizzes itself on held-out questions and keeps the new weights only if it learned without forgetting.

```powershell
uv venv .venv; uv pip install -r requirements-mind.txt
.venv\Scripts\python mind.py read examples\velmora.md
.venv\Scripts\python mind.py study
.venv\Scripts\python mind.py sleep
.venv\Scripts\python mind.py chat
```

Other commands: `practice [n]`, `live`, `status`. Tests: `.venv\Scripts\python test_mind.py`

Runtime state (weights, journals, lessons) is written to `mind_data/` and is not tracked.
