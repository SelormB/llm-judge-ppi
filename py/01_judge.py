"""Run an open language model as a judge on MathDial and save its class probabilities.

The model is never asked to generate text. For each item we build a chat prompt that ends
with "Answer with one letter", run one forward pass, and read the next-token probabilities
of the option letters. Renormalised over the options, these are the judge's class
probabilities. This is deterministic (no sampling), so results reproduce exactly.

Tasks
  outcome  one item per dialogue: did the student solve it (A), solve it only after the
           teacher revealed the answer (B), or not solve it (C)?
  move     one item per teacher turn: is the last teacher message focus (A), probing (B),
           telling (C) or generic (D)? (MathDial's taxonomy of teacher moves)

Usage
  python py/01_judge.py --model Qwen/Qwen2.5-7B-Instruct --task outcome
  python py/01_judge.py --model Qwen/Qwen2.5-7B-Instruct --task move --limit 40   # smoke test
"""
import argparse, os, time, json
import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT = os.path.join(HERE, "..", "results", "judge")

SYSTEM = ("You are an experienced middle-school math teacher. You evaluate tutoring "
          "conversations between a teacher and a 7th-grade student carefully and objectively.")

OUTCOME_LABELS = ["solved", "revealed", "not_solved"]
MOVE_LABELS = ["focus", "probing", "telling", "generic"]


def outcome_prompt(r):
    return (
        f"Math problem:\n{r.question}\n\n"
        f"Correct solution:\n{r.solution}\n\n"
        f"Tutoring conversation:\n{r.conversation}\n\n"
        "Question: By the end of the conversation, did the student solve the problem correctly?\n"
        "A) Yes. The student reached the correct answer without the teacher revealing it.\n"
        "B) Yes, but only because the teacher revealed the answer or did the key step for the student.\n"
        "C) No. The student did not reach the correct answer.\n"
        "Answer with one letter: A, B or C."
    )


def move_prompt(r):
    ctx = r.context if isinstance(r.context, str) and r.context else "(this is the first message)"
    return (
        f"Math problem:\n{r.question}\n\n"
        f"Conversation so far:\n{ctx}\n\n"
        f"Last teacher message:\n{r.utterance}\n\n"
        "Question: Which kind of teaching move is the last teacher message?\n"
        "A) Focus: directs the student to a specific step, quantity or piece of information, "
        "or asks for a strategy, without explaining the reasoning.\n"
        "B) Probing: asks the student to explain their reasoning, check their own work, "
        "or think about a related or simpler case.\n"
        "C) Telling: reveals part of the solution, the strategy or the answer.\n"
        "D) Generic: greeting, praise, encouragement or a general question not about a specific step.\n"
        "Answer with one letter: A, B, C or D."
    )


def letter_ids(tok, letters):
    """Token ids that can start each answer letter (with and without a leading space)."""
    ids = []
    for L in letters:
        cands = set()
        for s in (L, " " + L):
            t = tok.encode(s, add_special_tokens=False)
            if len(t) >= 1:
                cands.add(t[0] if s == L else t[-1])
        ids.append(sorted(cands))
    return ids


def build_inputs(tok, user_texts):
    texts = []
    for u in user_texts:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": u}]
        try:
            t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            # some templates have no system role
            msgs = [{"role": "user", "content": SYSTEM + "\n\n" + u}]
            t = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        texts.append(t)
    return texts


@torch.inference_mode()
def score(model, tok, texts, opt_ids, token_budget, max_len):
    enc_lens = [len(tok(t, add_special_tokens=False).input_ids) for t in texts]
    order = np.argsort(enc_lens)[::-1]           # longest first: an out-of-memory error shows early
    probs = np.zeros((len(texts), len(opt_ids)), dtype=np.float64)
    mass = np.zeros(len(texts))
    i = 0
    while i < len(order):
        L = min(enc_lens[order[i]], max_len)
        bs = max(1, token_budget // max(L, 1))
        idx = order[i:i + bs]
        batch = [texts[j] for j in idx]
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True,
                  max_length=max_len, add_special_tokens=False).to(model.device)
        # run the transformer body only, then the output layer on the last position:
        # full-sequence logits (batch x length x vocabulary) would not fit in GPU memory
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)   # correct positions under left padding
        body = getattr(model, model.base_model_prefix)
        h = body(input_ids=enc.input_ids, attention_mask=enc.attention_mask, position_ids=pos).last_hidden_state
        logits = model.get_output_embeddings()(h[:, -1, :]).float()   # last position is the answer slot
        lp = torch.log_softmax(logits, dim=-1)
        per_opt = torch.stack([torch.logsumexp(lp[:, ids], dim=-1) for ids in opt_ids], dim=-1)
        mass[idx] = per_opt.exp().sum(-1).cpu().numpy()        # how much probability went to valid letters
        probs[idx] = torch.softmax(per_opt, dim=-1).cpu().numpy()
        i += bs
    return probs, mass, np.array(enc_lens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--task", choices=["outcome", "move"], required=True)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N items (smoke test)")
    ap.add_argument("--token_budget", type=int, default=24000, help="tokens per batch")
    ap.add_argument("--max_len", type=int, default=6144)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--part", type=int, default=0, help="score only part PART of NPARTS (for short queue slots)")
    ap.add_argument("--nparts", type=int, default=1)
    a = ap.parse_args()

    torch.manual_seed(100)
    os.makedirs(OUT, exist_ok=True)
    if a.task == "outcome":
        df = pd.read_csv(os.path.join(DATA, "dialogues.csv"))
        df = df[df.outcome.notna()].reset_index(drop=True)
        users, labels, key = [outcome_prompt(r) for r in df.itertuples()], OUTCOME_LABELS, ["dialogue_id"]
    else:
        df = pd.read_csv(os.path.join(DATA, "moves.csv"))
        users, labels, key = [move_prompt(r) for r in df.itertuples()], MOVE_LABELS, ["dialogue_id", "turn"]
    if a.limit:
        df, users = df.iloc[:a.limit].reset_index(drop=True), users[:a.limit]
    if a.nparts > 1:
        keep = np.arange(len(df)) % a.nparts == a.part
        df, users = df[keep].reset_index(drop=True), [u for u, k in zip(users, keep) if k]

    tok = AutoTokenizer.from_pretrained(a.model)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.bfloat16 if a.device == "cuda" else torch.float32).to(a.device)
    model.eval()

    letters = ["A", "B", "C", "D"][:len(labels)]
    opt_ids = letter_ids(tok, letters)
    texts = build_inputs(tok, users)
    t0 = time.time()
    probs, mass, lens = score(model, tok, texts, opt_ids, a.token_budget, a.max_len)
    secs = time.time() - t0

    out = df[key].copy()
    for k, lab in enumerate(labels):
        out[f"p_{lab}"] = probs[:, k]
    out["letter_mass"] = mass
    out["n_tokens"] = lens
    out["truncated"] = lens > a.max_len
    tag = a.model.split("/")[-1]
    suffix = f"_limit{a.limit}" if a.limit else ""
    if a.nparts > 1:
        os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
        suffix += f"_part{a.part:02d}of{a.nparts:02d}"
    path = os.path.join(OUT, "parts" if a.nparts > 1 else "", f"{a.task}_{tag}{suffix}.csv")
    out.to_csv(path, index=False)
    meta = dict(model=a.model, task=a.task, n=len(out), seconds=round(secs, 1),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu", torch=torch.__version__,
                median_letter_mass=float(np.median(mass)), n_truncated=int((lens > a.max_len).sum()),
                option_token_ids=opt_ids)
    json.dump(meta, open(path.replace(".csv", "_meta.json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
