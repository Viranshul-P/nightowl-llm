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


def train(examples, score):
    """LoRA-train on (prompt, answer) pairs; keep the epoch with the best score()."""
    data = [encode(q, a) for q, a in examples]
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
    steps = math.ceil(len(data) / (MICRO * ACCUM)) * MAX_EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps * 3 // 100), steps)
    best, best_state, stale = -math.inf, None, 0
    for epoch in range(MAX_EPOCHS):
        random.shuffle(data)
        model.train()
        t0, total = time.time(), 0.0
        for step, i in enumerate(range(0, len(data), MICRO)):
            batch = data[i:i + MICRO]
            width = max(len(x) for x, _ in batch)
            ids = torch.tensor([x + [tok.pad_token_id] * (width - len(x)) for x, _ in batch], device="cuda")
            labels = torch.tensor([y + [-100] * (width - len(y)) for _, y in batch], device="cuda")
            mask = torch.tensor([[1] * len(x) + [0] * (width - len(x)) for x, _ in batch], device="cuda")
            loss = model(input_ids=ids, attention_mask=mask, labels=labels).loss
            (loss / ACCUM).backward()
            total += loss.item()
            if (step + 1) % ACCUM == 0 or i + MICRO >= len(data):
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
        s = score()
        log(f"  epoch {epoch + 1}: loss {total / (step + 1):.3f}, score {s:.0%} ({time.time() - t0:.0f}s)")
        best, best_state, stale = (s, lora_state(), 0) if s > best else (best, best_state, stale + 1)
        if s >= 0.95 or stale >= 2:
            break
    set_lora(best_state)


# ---------- birth: what the original model knows, measured once ----------

CAPITALS = {"France": "Paris", "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Japan": "Tokyo",
            "China": "Beijing", "India": "New Delhi", "Russia": "Moscow", "Canada": "Ottawa", "Australia": "Canberra",
            "Egypt": "Cairo", "Kenya": "Nairobi", "Argentina": "Buenos Aires", "Mexico": "Mexico City", "Peru": "Lima",
            "Chile": "Santiago", "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki", "Denmark": "Copenhagen",
            "Poland": "Warsaw", "Greece": "Athens", "Portugal": "Lisbon", "Ireland": "Dublin", "Austria": "Vienna",
            "Hungary": "Budapest", "Turkey": "Ankara", "Iran": "Tehran", "Iraq": "Baghdad", "Thailand": "Bangkok",
            "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Philippines": "Manila", "South Korea": "Seoul",
            "Pakistan": "Islamabad", "Bangladesh": "Dhaka", "Nepal": "Kathmandu", "Nigeria": "Abuja",
            "Ethiopia": "Addis Ababa", "Morocco": "Rabat", "Cuba": "Havana", "Netherlands": "Amsterdam",
            "Belgium": "Brussels", "Czech Republic": "Prague", "Saudi Arabia": "Riyadh", "Afghanistan": "Kabul"}
SYMBOLS = {"hydrogen": "H", "helium": "He", "carbon": "C", "nitrogen": "N", "oxygen": "O", "sodium": "Na",
           "magnesium": "Mg", "silicon": "Si", "chlorine": "Cl", "potassium": "K", "calcium": "Ca", "iron": "Fe",
           "copper": "Cu", "zinc": "Zn", "silver": "Ag", "gold": "Au", "mercury": "Hg", "lead": "Pb", "tin": "Sn",
           "neon": "Ne", "argon": "Ar", "uranium": "U"}
REPLAY_TOPICS = ["science", "history", "cooking", "Python programming", "health", "travel", "mathematics",
                 "writing", "money", "technology", "geography", "everyday life"]
TOPICS = ["string manipulation", "list operations", "integer arithmetic", "dictionaries", "recursion", "sorting",
          "loops with conditions", "sets", "number theory", "nested lists", "counting characters", "list slicing"]
GEN_PROG = ("Write a short Python program (5 to 12 lines) about {}. It defines a function, calls it with concrete "
            "arguments and prints exactly one short line. Use only plain Python (no input, no files, no imports). "
            "Reply with only the code in a ```python block.")
PREDICT = ("What does this Python program print? Think it through step by step, briefly, then finish with the exact "
           "printed output on its own line as:\nAnswer: <output>\n\n```python\n{}\n```")


def birth():
    log("first wake: measuring what the original model knows (once)")
    rnd = random.Random(0)
    qs = [(f"What is the capital of {c}?", a) for c, a in CAPITALS.items()]
    qs += [(f"What is the chemical symbol for {e}?", s) for e, s in SYMBOLS.items()]
    for _ in range(16):
        a, b, c, d = rnd.randint(10, 99), rnd.randint(10, 99), rnd.randint(2, 12), rnd.randint(2, 12)
        qs += [(f"What is {a} + {b}?", str(a + b)), (f"What is {c} times {d}?", str(c * d))]
    preds = generate([ASK.format(q) for q, _ in qs], max_new=24)
    probes = [p for p, pred in zip(qs, preds) if matches(pred, p[1])]
    (DATA / "probes.json").write_text(json.dumps(probes, indent=0), encoding="utf-8")
    log(f"  {len(probes)}/{len(qs)} general probes answered right; these guard against forgetting")
    # general replay: its own answers to requests it writes itself, rehearsed in every sleep
    raw = generate([f"Write 8 different questions or requests a person might ask an AI assistant about {t}. "
                    "One per line, no numbering." for t in REPLAY_TOPICS], max_new=300, temp=0.8)
    asks = list(dict.fromkeys(l.strip(" -*.0123456789)") for r in raw for l in r.splitlines() if len(l.split()) >= 4))[:80]
    save_jsonl("replay.jsonl", [{"prompt": q, "answer": a} for q, a in zip(asks, generate(asks, max_new=300))])
    log(f"  recorded {len(asks)} of its own answers for replay")
    tasks = invent(64)[:40]
    (DATA / "practice_eval.json").write_text(json.dumps([{"code": c, "out": o} for c, o in tasks]), encoding="utf-8")
    log(f"  wrote {len(tasks)} held-out puzzles to measure its skill")


# ---------- awake: reading and practice ----------

QA_PROMPT = ("Read the passage, then write 8 question-and-answer pairs that test its facts. Each answer is a short "
             "phrase copied exactly from the passage (1 to 6 words). Make every question self-contained: name the "
             "people, places or things it is about, and never say 'the passage'. Include some reverse questions "
             "(give the detail, ask for the name).\nFormat:\nQ: <question>\nA: <answer>\n\nPassage:\n{}")
QUIZ_PROMPT = ("Write 5 quiz questions about the passage below, each worded differently from the passage's own "
               "sentences. Each answer is a short phrase copied exactly from the passage (1 to 6 words). Make every "
               "question self-contained: name what it is about, and never say 'the passage'.\n"
               "Format:\nQ: <question>\nA: <answer>\n\nPassage:\n{}")
PROSE_PROMPT = ("Rewrite this passage in your own words. Keep every name, number and fact; reorder sentences where "
                "it still makes sense.\n\n{}")


def study():
    docs = sorted(INBOX.glob("*"))
    if not docs:
        return log("nothing new in the inbox")
    lessons = load_jsonl("lessons.jsonl")
    fresh = []
    for doc in docs:
        text = doc.read_text(encoding="utf-8", errors="replace")
        head = re.match(r"#\s*(.+)", text)
        title = head.group(1).strip() if head else doc.stem.replace("_", " ").replace("-", " ")
        parts = chunk(text)
        log(f"reading {doc.name}: {len(parts)} passages")
        qa = generate([QA_PROMPT.format(c) for c in parts], max_new=700, temp=0.8, n=5)
        quiz = generate([QUIZ_PROMPT.format(c) for c in parts], max_new=400, temp=0.7)
        prose = generate([PROSE_PROMPT.format(c) for c in parts], max_new=500, temp=0.7, n=3)
        for k, c in enumerate(parts):
            pairs = grounded(sum((parse_qa(t) for t in qa[5 * k:5 * k + 5]), []), c)
            trained = {norm(q) for q, _ in pairs}
            held = [p for p in grounded(parse_qa(quiz[k]), c) if norm(p[0]) not in trained][:5]
            if len(pairs) < 3 or not held:
                log(f"  passage {k + 1}: too few grounded notes, skipped")
                continue
            fresh.append({"id": f"{doc.stem}#{k + 1}", "title": title, "text": c, "qa": pairs,
                          "prose": prose[3 * k:3 * k + 3], "quiz": held, "status": "new", "tries": 0})
            log(f"  passage {k + 1}: {len(pairs)} study Q&A, {len(held)} held-out quiz questions")
        shutil.move(doc, READ / doc.name)
    before = accuracy([tuple(p) for l in fresh for p in l["quiz"]])
    if before is not None:
        log(f"closed-book quiz on what it just read, before sleeping: {before:.0%}")
    save_jsonl("lessons.jsonl", lessons + fresh)


def invent(n):
    """Programs the model writes, with the true output from the sandbox."""
    tasks = []
    for o in generate([GEN_PROG.format(random.choice(TOPICS)) for _ in range(n)], max_new=300, temp=0.9):
        m = re.search(r"```(?:python)?\s*\n(.*?)```", o, re.S)
        out = execute(m.group(1).strip()) if m else None
        if out:
            tasks.append((m.group(1).strip(), out))
    return tasks


def practice(n=64, k=4):  # only ~1 in 4 invented programs runs cleanly in the sandbox
    tasks = invent(n)
    preds = generate([PREDICT.format(c) for c, _ in tasks], max_new=350, temp=0.7, n=k)
    skills, edge = load_jsonl("skills.jsonl"), 0
    for t, (code, out) in enumerate(tasks):
        good = list(dict.fromkeys(p for p in preds[t * k:(t + 1) * k] if answer_of(p) == " ".join(out.split())))
        if 0 < len(good) < k:  # solved sometimes: the edge of its ability, where practice teaches most
            edge += 1
            skills += [{"prompt": PREDICT.format(code), "answer": p, "status": "new", "tries": 0} for p in good[:2]]
    save_jsonl("skills.jsonl", skills)
    log(f"practice: {len(tasks)} runnable puzzles, {edge} at its learning edge kept for sleep")


def skill_accuracy():
    tasks = json.loads((DATA / "practice_eval.json").read_text(encoding="utf-8"))
    preds = generate([PREDICT.format(t["code"]) for t in tasks], max_new=350)
    return sum(answer_of(p) == " ".join(t["out"].split()) for p, t in zip(preds, tasks)) / max(1, len(tasks))


# ---------- asleep: consolidation into the weights ----------

def lesson_examples(l):
    ex = [(ASK.format(q) if i % 2 else q, a) for i, (q, a) in enumerate(l["qa"])]  # two phrasings, not one format
    ex += [(f"What do you know about {l['title']}?", p) for p in l["prose"]]
    return ex + [(f"Tell me what you read about {l['title']}.", l["text"])]


def measure(new_quiz, old_quiz, probes, skill):
    return {"new": accuracy(new_quiz), "old": accuracy(old_quiz), "probes": accuracy(probes),
            "skill": skill_accuracy() if skill else None}


def decide(b, a):
    """Keep new weights only if it learned something and forgot (almost) nothing."""
    # shortcut: ~100 probes only catch drops of ~3+ points; grow the probe set if subtle forgetting matters
    if a["probes"] < PROBE_FLOOR:
        return False, f"forgot general knowledge (probes {a['probes']:.0%})"
    if b["old"] is not None and a["old"] < b["old"] - 0.05:
        return False, f"forgot earlier lessons ({b['old']:.0%} -> {a['old']:.0%})"
    learned = []
    if b["new"] is not None and a["new"] >= b["new"] + 0.2:
        learned.append(f"new lessons {b['new']:.0%} -> {a['new']:.0%}")
    if b["skill"] is not None and a["skill"] >= b["skill"] + 0.05:
        learned.append(f"puzzles {b['skill']:.0%} -> {a['skill']:.0%}")
    return (True, "; ".join(learned)) if learned else (False, "did not learn enough")


def sleep():
    lessons, skills = load_jsonl("lessons.jsonl"), load_jsonl("skills.jsonl")
    new_l = [l for l in lessons if l["status"] == "new"]
    new_s = [s for s in skills if s["status"] == "new"]
    if not new_l and not new_s:
        return log("nothing new to consolidate")
    old_l = [l for l in lessons if l["status"] == "learned"]
    new_quiz = [tuple(p) for l in new_l for p in l["quiz"]]
    old_quiz = [tuple(p) for l in old_l for p in l["quiz"]]
    probes = [tuple(p) for p in json.loads((DATA / "probes.json").read_text(encoding="utf-8"))]
    log(f"sleeping: {len(new_l)} new passages, {len(new_s)} practice solutions")
    before = measure(new_quiz, old_quiz, probes, bool(new_s))

    # at most half new material; the rest rehearses old lessons and its own original general answers
    new_ex = [e for l in new_l for e in lesson_examples(l)] + [(s["prompt"], s["answer"]) for s in new_s]
    old_pool = [e for l in old_l for e in lesson_examples(l)] + \
               [(s["prompt"], s["answer"]) for s in skills if s["status"] == "learned"]
    replay = [(r["prompt"], r["answer"]) for r in load_jsonl("replay.jsonl")]
    n_old = min(len(old_pool), len(new_ex) // 2)
    mix = new_ex + random.sample(old_pool, n_old) + random.choices(replay, k=len(new_ex) - n_old)
    log(f"  training on {len(mix)} examples ({len(new_ex)} new, {n_old} old, {len(new_ex) - n_old} replay)")

    old_state = lora_state()

    def score():
        parts = [s for s in (accuracy(new_quiz) if new_quiz else None, skill_accuracy() if new_s else None)
                 if s is not None]
        return sum(parts) / len(parts)

    train(mix, score)
    candidate = lora_state()
    # tested: penalising forgetting per epoch kept only weak epochs; learning fully, then pulling the change
    # back toward the old weights (weight averaging) keeps more of what it learned
    for scale in (1.0, 0.8, 0.6, 0.4):
        set_lora({k: old_state[k] + scale * (candidate[k] - old_state[k]) for k in candidate})
        after = measure(new_quiz, old_quiz, probes, bool(new_s))
        ok, reason = decide(before, after)
        if ok or not reason.startswith("forgot"):
            break
    if ok and scale < 1:
        reason += f" (change scaled to {scale:.0%} to avoid forgetting)"

    entry = {"time": f"{datetime.datetime.now():%Y-%m-%d %H:%M}", "accepted": ok, "reason": reason,
             "before": before, "after": after, "examples": len(mix), "version": None}
    if ok:
        new_state = lora_state()
        version = f"v{len(list(BRAIN.glob('v*.safetensors'))) + 1:03d}.safetensors"
        save_file({k: v.cpu().contiguous() for k, v in new_state.items()}, BRAIN / version)
        (BRAIN / "current.txt").write_text(version)
        entry.update(version=version, weight_change=round(weight_change(old_state, new_state), 3))
        preds = generate([ASK.format(q) for q, _ in new_quiz], max_new=24) if new_quiz else []
        i = 0
        for l in new_l:  # passages it can now recall are learned; the rest get another try next sleep
            got = sum(matches(p, a) for p, (_, a) in zip(preds[i:i + len(l["quiz"])], l["quiz"]))
            i += len(l["quiz"])
            l["status"] = "learned" if got / len(l["quiz"]) >= 0.5 else "new"
        for s in new_s:
            s["status"] = "learned"
    else:
        set_lora(old_state)
    for item in new_l + new_s:
        if item["status"] == "new":
            item["tries"] += 1
            if item["tries"] >= 3:
                item["status"] = "dropped"
    save_jsonl("lessons.jsonl", lessons)
    save_jsonl("skills.jsonl", skills)
    save_jsonl("journal.jsonl", load_jsonl("journal.jsonl") + [entry])
    log(f"{'KEPT ' + entry['version'] if ok else 'ROLLED BACK'}: {reason}"
        + (f" | weights changed by {entry['weight_change']}" if ok else ""))


# ---------- talking and living ----------

def chat():
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    history = []
    print("Talking to the current weights (no documents in context). /learn <text> queues a lesson, exit quits.")
    while True:
        try:
            msg = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if msg.lower() in ("exit", "quit"):
            break
        if msg.startswith("/learn "):
            text = msg[7:].strip()
            (INBOX / f"taught-{int(time.time())}.md").write_text(f"# {' '.join(text.split()[:6])}\n\n{text}", encoding="utf-8")
            print("queued; it will study it, and learn it at the next sleep")
            continue
        history = (history + [{"role": "user", "content": msg}])[-10:]
        enc = tok(tok.apply_chat_template(history, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                  return_tensors="pt").to("cuda")
        print("mind> ", end="", flush=True)
        model.eval()
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=400, do_sample=True, temperature=0.7, top_p=0.9,
                                 streamer=streamer, pad_token_id=tok.pad_token_id)
        history.append({"role": "assistant", "content": tok.decode(ids[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)})


def live():
    cycle = 0
    while True:  # Ctrl+C stops it; only accepted weights are ever written to disk
        cycle += 1
        log(f"=== cycle {cycle} ===")
        study()
        practice()
        sleep()


def status():
    lessons, skills = load_jsonl("lessons.jsonl"), load_jsonl("skills.jsonl")
    count = lambda rows, s: sum(r["status"] == s for r in rows)
    current = (BRAIN / "current.txt").read_text().strip() if (BRAIN / "current.txt").exists() else "original weights"
    print(f"brain: {current} | passages learned {count(lessons, 'learned')}, waiting {count(lessons, 'new')}, "
          f"dropped {count(lessons, 'dropped')} | practice solutions learned {count(skills, 'learned')}, "
          f"waiting {count(skills, 'new')} | inbox {len(list(INBOX.glob('*')))}")
    pct = lambda x: "-" if x is None else f"{x:.0%}"
    for e in load_jsonl("journal.jsonl"):
        b, a = e["before"], e["after"]
        print(f"{e['time']}  {e['version'] or 'rolled back':16} new {pct(b['new'])}->{pct(a['new'])}  "
              f"old {pct(b['old'])}->{pct(a['old'])}  probes {pct(a['probes'])}  "
              f"puzzles {pct(b['skill'])}->{pct(a['skill'])}  {e['reason']}")


def main():
    cmd, *args = sys.argv[1:] or ["help"]
    for d in (INBOX, READ, BRAIN):
        d.mkdir(parents=True, exist_ok=True)
    if cmd == "read":
        for f in args:
            shutil.copy(f, INBOX / Path(f).name)
        return log(f"queued {len(args)} file(s); run study (or live) to learn them")
    if cmd == "status":
        return status()
    actions = {"study": study, "practice": lambda: practice(int(args[0]) if args else 64), "sleep": sleep,
               "live": live, "chat": chat}
    if cmd not in actions:
        return print(__doc__)
    wake()
    try:
        actions[cmd]()
    except KeyboardInterrupt:
        log("stopped; the last kept weights are safe on disk")


if __name__ == "__main__":
    main()
