"""MIND - a small language model that learns by changing its own weights.

Awake, it reads documents and practices puzzles it invents. Asleep, it turns what it experienced into
its own training data, fine-tunes its weights (LoRA on Qwen3-1.7B, on your GPU), quizzes itself on
questions it never trained on, and keeps the new weights only if it learned without forgetting.

  python mind.py read <file>...   queue text/markdown documents to learn
  python mind.py study            write study notes + a held-out quiz for queued documents
  python mind.py practice [n]     invent n code puzzles, solve them, keep the ones at its learning edge
  python mind.py sleep            consolidate everything new into the weights
  python mind.py live             loop study -> practice -> sleep until Ctrl+C
  python mind.py chat             talk to the current weights (/learn <text> queues a lesson)
  python mind.py status           weight versions and learning curve

Use the project's venv:  .venv\\Scripts\\python mind.py <command>
"""
import ast, datetime, json, math, os, random, re, shutil, subprocess, sys, tempfile, time, urllib.request
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer, TextStreamer, get_cosine_schedule_with_warmup

BASE = "Qwen/Qwen3-1.7B"
DATA = Path(__file__).with_name("mind_data")
INBOX, READ, BRAIN = DATA / "inbox", DATA / "read", DATA / "brain"
TARGETS = ["gate_proj", "up_proj", "down_proj"]  # MLP layers hold facts; adding attention LoRA gains little
# 2e-4 x 4 epochs (20 steps) left a fresh article at 0% recall; facts need ~30-60 exposures
RANK, ALPHA, LR, MAX_EPOCHS = 32, 64, 5e-4, 6
PROBE_FLOOR = 0.97  # share of general probes (all right at birth) it must still get right
MICRO, ACCUM, MAX_LEN, GEN_BATCH = 4, 2, 512, 16   # effective batch 8 (LoRA prefers small batches); fits 8 GB
tok = model = None


def log(msg):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}", flush=True)


def load_jsonl(name):
    p = DATA / name
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def save_jsonl(name, rows):
    tmp = DATA / (name + ".tmp")  # write then swap, so Ctrl+C mid-write can't corrupt the store
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    os.replace(tmp, DATA / name)


# ---------- text checks (no model needed) ----------

def norm(s):
    return " ".join(re.sub(r"[^\w\s.]", " ", s.lower()).split()).strip(" .")


FILLER = {"a", "an", "the", "about", "approximately", "around", "of", "in", "on", "at", "every", "to", "and"}


def words(s):
    return [w.strip(".") for w in norm(s).split() if w.strip(".")]


def matches(pred, gold):
    """Most of the gold answer's content words appear as whole words in the prediction."""
    g = [w for w in words(gold) if w not in FILLER] or words(gold)
    p = set(words(pred))
    return bool(g) and sum(w in p for w in g) / len(g) >= 0.6


def parse_qa(text):
    return [(q.strip(), a.strip()) for q, a in re.findall(r"Q:\s*(.+?)\s*\n\s*A:\s*(.+)", text)]


def grounded(pairs, source):
    """Keep only Q&A whose short answer appears in the source, so it never trains on facts it made up."""
    src, seen, out = norm(source), set(), []
    for q, a in pairs:
        if 0 < len(a.split()) <= 6 and norm(a) and norm(a) in src and norm(q) not in seen \
                and not re.search(r"\b(passage|text|article)\b", q.lower()):
            seen.add(norm(q))
            out.append((q, a))
    return out


def chunk(text, size=600):
    out, cur = [], ""
    for para in re.split(r"\n\s*\n", text.strip()):
        if cur and len(cur) + len(para) > size:
            out.append(cur)
            cur = ""
        cur = (cur + "\n\n" + para).strip()
    return out + [cur] if cur else out


def answer_of(text):
    found = re.findall(r"Answer:\s*(.+)", text)
    return " ".join(found[-1].strip().strip("`'\"").split()) if found else ""


# ---------- sandbox for programs the model writes ----------

PURE = {"math", "itertools", "functools", "collections", "string", "re"}
BANNED = {"open", "exec", "eval", "compile", "__import__", "input", "globals", "locals", "vars", "getattr",
          "setattr", "delattr", "breakpoint", "exit", "quit", "help", "memoryview"}


def safe(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import) and any(a.name.split(".")[0] not in PURE for a in node.names):
            return False
        if isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] not in PURE:
            return False
        if isinstance(node, ast.Name) and node.id in BANNED or isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return False
    return True


def execute(code):
    """True single-line output of a model-written program, or None if unsafe, failing, slow or not one short line."""
    # shortcut: AST allowlist + isolated subprocess, not a real jail; fine for its own puzzles, not for hostile code
    if not safe(code):
        return None
    with tempfile.TemporaryDirectory() as d:
        try:
            p = subprocess.run([sys.executable, "-I", "-S", "-c", code], cwd=d, capture_output=True, text=True,
                               timeout=2, stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            return None
    out = p.stdout.strip()
    return out if p.returncode == 0 and out and "\n" not in out and len(out) <= 60 else None


# ---------- the brain ----------

def free_gpu():
    """Ask Ollama to unload its models; it keeps them in VRAM for minutes after use."""
    try:
        for m in json.load(urllib.request.urlopen("http://localhost:11434/api/ps", timeout=3))["models"]:
            urllib.request.urlopen(urllib.request.Request(
                "http://localhost:11434/api/generate", data=json.dumps({"model": m["name"], "keep_alive": 0}).encode(),
                headers={"Content-Type": "application/json"}), timeout=30)
    except OSError:
        pass  # Ollama isn't running: nothing to free


def wake():
    global tok, model
    free_gpu()
    log(f"waking up {BASE} on {torch.cuda.get_device_name(0)}")
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).cuda()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(base, LoraConfig(r=RANK, lora_alpha=ALPHA, target_modules=TARGETS, lora_dropout=0.0,
                                            task_type="CAUSAL_LM"))
    current = BRAIN / "current.txt"
    if current.exists():
        set_lora(load_file(BRAIN / current.read_text().strip()))
        log(f"loaded learned weights {current.read_text().strip()}")
    if not (DATA / "probes.json").exists():
        birth()


def lora_state():
    return {n: p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}


def set_lora(state):
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n])


def weight_change(old, new):
    """Frobenius norm of the change to the real MLP weights (each LoRA module adds scale * B @ A)."""
    total = 0.0
    for name in new:
        if "lora_A" in name:
            b = name.replace("lora_A", "lora_B")
            d = new[b].float() @ new[name].float() - old[b].float() @ old[name].float()
            total += d.pow(2).sum().item()
    return math.sqrt(total) * ALPHA / RANK


def prompt_text(question):
    return tok.apply_chat_template([{"role": "user", "content": question}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)


def generate(questions, max_new=256, temp=0.0, n=1):
    """Batched generation; returns n answers per question, in order."""
    texts = [prompt_text(q) for q in questions for _ in range(n)]
    sampling = dict(do_sample=True, temperature=temp, top_p=0.95, top_k=None) if temp else \
        dict(do_sample=False, temperature=None, top_p=None, top_k=None)
    model.eval()
    out = []
    for i in range(0, len(texts), GEN_BATCH):
        enc = tok(texts[i:i + GEN_BATCH], return_tensors="pt", padding=True).to("cuda")
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=max_new, pad_token_id=tok.pad_token_id, **sampling)
        out += tok.batch_decode(ids[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [o.strip() for o in out]


ASK = "Answer in a few words only.\n\nQuestion: {}"


def accuracy(pairs):
    if not pairs:
        return None
    preds = generate([ASK.format(q) for q, _ in pairs], max_new=24)
    return sum(matches(p, a) for p, (_, a) in zip(preds, pairs)) / len(pairs)


def encode(question, answer):
    p = tok(prompt_text(question), add_special_tokens=False)["input_ids"]
    t = tok(answer + "<|im_end|>", add_special_tokens=False)["input_ids"]
    return (p + t)[:MAX_LEN], ([-100] * len(p) + t)[:MAX_LEN]  # loss only on the answer


