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


def web_search(query: str) -> str:
    """Search the web. Returns titles, links and snippets; read a full page with fetch_url."""
    # Ollama's own web search: works once the user runs `ollama signin` or sets OLLAMA_API_KEY (free account)
    key = os.environ.get("OLLAMA_API_KEY")
    r = requests.post("https://ollama.com/api/web_search" if key else f"{OLLAMA}/api/experimental/web_search",
                      json={"query": query, "max_results": 8}, headers={"Authorization": f"Bearer {key}"} if key else {}, timeout=30)
    if r.status_code == 200:
        return "\n\n".join(f"{x['title']}\n{x['url']}\n{x.get('content', '')[:600]}" for x in r.json()["results"]) or "No results."
    # Keyless search engines answer scripts with captchas or junk (tested: DuckDuckGo, Bing, Brave, Mojeek,
    # Startpage), so fall back to two sources built for programs.
    wiki = requests.get("https://en.wikipedia.org/w/api.php", headers={"User-Agent": "agi-local-agent/1.0"}, timeout=20, params={
        "action": "query", "list": "search", "srsearch": query, "srlimit": 3, "format": "json"}).json()["query"]["search"]
    news = ET.fromstring(requests.get("https://news.google.com/rss/search", headers=UA, timeout=20, params={
        "q": query, "hl": "en-US", "gl": "US", "ceid": "US:en"}).content)
    hits = [f"{w['title']} (Wikipedia)\nhttps://en.wikipedia.org/wiki/{urllib.parse.quote(w['title'].replace(' ', '_'))}\n"
            + BeautifulSoup(w["snippet"], "html.parser").get_text() for w in wiki]
    # Google News article links only resolve with JavaScript, so give the publisher's site instead
    newest = sorted(list(news.iter("item"))[:20], key=lambda i: parsedate_to_datetime(i.findtext("pubDate")), reverse=True)
    hits += [f"{i.findtext('title')} (news headline, {i.findtext('pubDate', '')[5:16]})\n{i.find('source').get('url', '') if i.find('source') is not None else ''}"
             for i in newest[:6]]
    return ("Only Wikipedia and news headlines are available (full web search needs `ollama signin`).\n\n"
            + "\n\n".join(hits)) if hits else "No results. Try other words, or fetch_url a site you know."


def fetch_url(url: str) -> str:
    """Download a web page (or a text/JSON file) and return its readable text."""
    r = requests.get(url, headers=UA, timeout=30)
    kind = r.headers.get("content-type", "")
    if "html" in kind:
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript", "svg"]):
            tag.decompose()
        text = "\n".join(line.strip() for line in soup.get_text("\n").splitlines() if line.strip())
    elif kind.startswith("text") or "json" in kind or "xml" in kind:
        text = r.text
    else:
        text = f"(binary content: {kind}, {len(r.content):,} bytes)"
    return f"[HTTP {r.status_code}]\n{text}"


def remember(fact: str) -> str:
    """Save a lasting fact about the user, this machine or their preferences. You will see it in every future session."""
    with MEMORY.open("a", encoding="utf-8") as f:
        f.write(f"- {fact.strip()}\n")
    return "saved to long-term memory"


TOOLS = {f.__name__: f for f in (run, read_file, write_file, list_dir, web_search, fetch_url, remember)}
ASK_FIRST = {"run", "write_file", "web_search", "fetch_url"}  # these change things or send data off the laptop


def schema(fn):
    params = inspect.signature(fn).parameters
    return {"type": "function", "function": {
        "name": fn.__name__, "description": fn.__doc__,
        "parameters": {"type": "object",
                       "properties": {n: {"type": "integer" if p.annotation is int else "string"} for n, p in params.items()},
                       "required": [n for n, p in params.items() if p.default is p.empty]}}}


def show(name, args):
    if name == "write_file":
        p = pathlib.Path(str(args.get("path", ""))).expanduser()
        return f"{p}  ({'OVERWRITES existing file' if p.exists() else 'new file'}, {len(str(args.get('content', '')))} chars)"
    return str(next(iter(args.values()))) if len(args) == 1 else json.dumps(args, ensure_ascii=False)


def call_tool(name, args):
    console.print(f"[bold cyan]> {name}[/] " + escape(show(name, args)[:300]))
    if name not in TOOLS:
        return f"No tool named {name}. Tools: {', '.join(TOOLS)}"
    if name in ASK_FIRST and name not in always:
        try:
            ans = console.input("[yellow]  allow? y = yes, a = always, anything else = no (+ why): [/]").strip()
        except EOFError:
            ans = ""
        if ans.lower() == "a":
            always.add(name)
        elif ans.lower() not in ("y", "yes"):
            return ("The user did not allow this. " + (ans if ans.lower() not in ("", "n", "no") else "")).strip()
    try:
        out = str(TOOLS[name](**args))
    except Exception as e:  # a failed tool is information for the model, not a crash
        out = f"Error: {type(e).__name__}: {e}"
    if len(out) > MAX_OUT:
        out = out[:MAX_OUT] + f"\n...[{len(out) - MAX_OUT:,} more chars cut]"
    console.print(out[:400] + (" ..." if len(out) > 400 else ""), style="dim", markup=False)
    return out


# ---------- the mind ----------

def system_prompt():
    memory = MEMORY.read_text(encoding="utf-8").strip() if MEMORY.exists() else "(nothing yet)"
    return f"""You are AGI, an autonomous agent living on the user's laptop. Your brain is {MODEL}, running on the laptop's own GPU.
You act by calling tools: run PowerShell, read and write files, search and read the web, and remember things across sessions.

How you work:
- Work out what the goal needs, then act with tools right away. Don't ask the user for anything you can find out yourself.
- Call one tool at a time and read its result carefully before the next step.
- If a result is an error, empty, not allowed, or a number that makes no sense (like 0 free RAM), fix the command and try again or try another way. Never guess or make up numbers or facts.
- Copy names, numbers, titles and links exactly as the tools returned them. Never invent a URL; if a result has none, say so.
- Verify before you claim success: read back files you wrote, run what you built.
- When the goal is done, reply with a short, concrete summary of what you did and found (no tool call).
- Use remember for lasting facts about the user, this machine or their preferences.

Facts:
- OS: {platform.platform()}. The shell is Windows PowerShell 5.1: use PowerShell syntax, not bash.
- Working directory: {os.getcwd()}
- Now: {datetime.datetime.now():%A %d %B %Y, %H:%M}

Long-term memory:
{memory}"""


def fit(messages, budget=CTX * 2):
    """Keep the chat inside the model's context; Ollama would otherwise silently drop its start, system prompt included."""
    # shortcut: budget counts chars (~2-4 per token); switch to Ollama's prompt_eval_count if trimming misjudges
    size = lambda: sum(len(m.get("content") or "") for m in messages)
    for m in messages[1:]:  # first shrink old tool outputs, oldest first
        if size() <= budget:
            return
        if m["role"] == "tool" and len(m["content"]) > 300:
            m["content"] = m["content"][:300] + "\n...[old output trimmed]"
    while size() > budget and len(messages) > 2:  # then forget the oldest turns
        del messages[1]


def say(text, style=None):
    console.print(text, end="", style=style, markup=False, soft_wrap=True)


def chat(messages, think):
    body = {"model": MODEL, "messages": messages, "tools": [schema(f) for f in TOOLS.values()],
            "stream": True, "think": think, "options": {"num_ctx": CTX}}
    content, thinking, calls = "", "", []
    with requests.post(f"{OLLAMA}/api/chat", json=body, stream=True, timeout=900) as r:
        if r.status_code != 200:
            raise RuntimeError(r.text)
        for line in r.iter_lines():
            chunk = json.loads(line) if line else {}
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            m = chunk.get("message", {})
            if m.get("thinking"):
                thinking += m["thinking"]
                say(m["thinking"], "dim italic")
            if m.get("content"):
                if thinking and not content:
                    say("\n")
                content += m["content"]
                say(m["content"])
            calls += m.get("tool_calls") or []
    say("\n")
    return {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}


def agent(messages, think):
    for _ in range(MAX_STEPS):
        fit(messages)
        msg = chat(messages, think)
        messages.append(msg)
        if "tool_calls" not in msg:
            return
        for call in msg["tool_calls"]:
            f = call["function"]
            args = f.get("arguments") or {}
            args = json.loads(args) if isinstance(args, str) else args
            messages.append({"role": "tool", "tool_name": f["name"], "content": call_tool(f["name"], args)})
    console.print(f"[red]Stopped after {MAX_STEPS} steps.[/]")


def main():
    if sys.argv[1:2] in (["-h"], ["--help"]):
        return print(__doc__)
    try:
        info = requests.post(f"{OLLAMA}/api/show", json={"model": MODEL}, timeout=10)
    except requests.ConnectionError:
        sys.exit("Ollama isn't running. Open the Ollama app (or run: ollama serve) and try again.")
    if info.status_code != 200:
        sys.exit(f"Model {MODEL} isn't available ({info.text.strip()}). Get it with: ollama pull {MODEL}")
    caps = info.json().get("capabilities", ["tools", "thinking"])
    if "tools" not in caps:
        sys.exit(f"{MODEL} can't call tools. Pick another model with AGI_MODEL.")
    think = "thinking" in caps
    messages = [{"role": "system", "content": system_prompt()}]

    if len(sys.argv) > 1:
        messages.append({"role": "user", "content": " ".join(sys.argv[1:])})
        return agent(messages, think)

    facts = len(MEMORY.read_text(encoding="utf-8").splitlines()) if MEMORY.exists() else 0
    console.print(f"[bold]AGI[/] on {MODEL}, running on your GPU | {facts} memories | give it a goal, 'exit' quits")
    while True:
        try:
            goal = console.input("\n[bold green]goal> [/]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if goal.lower() in ("exit", "quit"):
            break
        if goal:
            messages.append({"role": "user", "content": goal})
            try:
                agent(messages, think)
            except KeyboardInterrupt:
                console.print("\n[red]interrupted[/]")
            except (RuntimeError, requests.RequestException) as e:
                console.print(f"[red]model error: {escape(str(e))}[/]")


if __name__ == "__main__":
    main()
