"""AGI - a local autonomous agent that lives on this laptop.

It thinks with a model running on your own GPU through Ollama (free, offline, private)
and acts through tools: PowerShell, files, the web, and a long-term memory file.

  python agi.py                       chat: give it goals one after another ('exit' quits)
  python agi.py "<goal>"              do one goal, then exit
  $env:AGI_MODEL="qwen3:4b-instruct"  use another Ollama model (default qwen3:8b)

Anything that runs commands, writes files or goes online asks first:
y = yes, a = always allow that tool this session, anything else = no (what you type is passed to the agent).

Web search covers Wikipedia and news headlines out of the box. For full web search, run `ollama signin` once
(free Ollama account), or set OLLAMA_API_KEY. Long-term memory lives in memory.md next to this file.
"""
import datetime, inspect, json, os, pathlib, platform, subprocess, sys, urllib.parse
import xml.etree.ElementTree as ET
from email.utils import parsedate_to_datetime

import requests
from bs4 import BeautifulSoup
from rich.console import Console
from rich.markup import escape

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # pipes on Windows default to cp1252

OLLAMA = "http://localhost:11434"
MODEL = os.environ.get("AGI_MODEL", "qwen3:8b")
CTX = 16384       # qwen3:8b with this context fits 100% on the 8 GB RTX 4060
MAX_STEPS = 40
MAX_OUT = 6000    # chars of one tool result the model gets to see
MEMORY = pathlib.Path(__file__).with_name("memory.md")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}
console = Console(emoji=False, highlight=False)
always = set()    # tools the user allowed for the rest of the session


# ---------- tools: the docstrings are what the model reads ----------

# Prints each statement's output on its own: PowerShell renders different kinds of objects from one
# command as a single table and silently blanks the columns that don't match, which made the model invent numbers.
RUNNER = """[Console]::OutputEncoding = [Text.Encoding]::UTF8; $ProgressPreference = 'SilentlyContinue'
$tokens = $null; $errors = $null
$ast = [Management.Automation.Language.Parser]::ParseInput($env:AGI_CMD, [ref]$tokens, [ref]$errors)
if ($errors) { Invoke-Expression $env:AGI_CMD }
else { foreach ($s in $ast.EndBlock.Statements) { . ([scriptblock]::Create($s.Extent.Text)) | Out-String -Width 300 } }
exit $LASTEXITCODE"""


def run(command: str, timeout: int = 120) -> str:
    """Run a PowerShell command on this laptop. Returns the exit code and output."""
    p = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", RUNNER],
        env={**os.environ, "AGI_CMD": command}, capture_output=True, text=True, encoding="utf-8",
        errors="replace", stdin=subprocess.DEVNULL, timeout=int(timeout))
    # cmdlet errors don't change the exit code here, so label stderr to make failures unmistakable
    return f"[exit {p.returncode}]\n{p.stdout.strip()}" + (f"\n[stderr]\n{p.stderr.strip()}" if p.stderr.strip() else "")


def read_file(path: str, start: int = 0) -> str:
    """Read a text file. Long files get cut off; pass start (a character offset) to read further."""
    return pathlib.Path(path).expanduser().read_text(encoding="utf-8", errors="replace")[int(start):]


def write_file(path: str, content: str) -> str:
    """Create or overwrite a text file with exactly this content."""
    p = pathlib.Path(path).expanduser()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} chars to {p.resolve()}"


def list_dir(path: str = ".") -> str:
    """List a folder. Subfolders end with /, files show their size."""
    with os.scandir(pathlib.Path(path).expanduser()) as it:
        rows = sorted(e.name + "/" if e.is_dir() else f"{e.name}  ({e.stat().st_size:,} bytes)" for e in it)
    return "\n".join(rows) or "(empty folder)"


