"""Build the analysis tables from MathDial (Macina et al., 2023; CC BY 4.0).

Outputs
  data/dialogues.csv  one row per dialogue: problem, solution, conversation with the
                      teacher's dialogue-act tags removed, the teacher's own outcome label
  data/moves.csv      one row per teacher turn: context so far, the turn text (tag removed),
                      and the teacher's own move label (focus, probing, telling, generic)

The tags are removed so the language model never sees the human labels it is judged against.
"""
import json, re, os
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
TAG = re.compile(r"^\s*\((focus|probing|telling|generic)\)\s*", re.I)
OUTCOME = {"Yes": "solved", "Yes, but I had to reveal the answer": "revealed", "No": "not_solved"}


def split_turns(conv):
    out = []
    for raw in conv.split("|EOM|"):
        raw = raw.strip()
        if not raw or ":" not in raw:
            continue
        speaker, text = raw.split(":", 1)
        speaker = speaker.strip()
        text = text.strip()
        act = None
        if speaker == "Teacher":
            m = TAG.match(text)
            if m:
                act = m.group(1).lower()
                text = text[m.end():].strip()
        if text:
            out.append((speaker, act, text))
    return out


def render(turns):
    return "\n".join(f"{s}: {t}" for s, _, t in turns)


def main():
    rows = []
    for split in ("train", "test"):
        for line in open(os.path.join(DATA, f"{split}.jsonl")):
            r = json.loads(line)
            r["split"] = split
            rows.append(r)

    dlg, mv = [], []
    for i, r in enumerate(rows):
        turns = split_turns(r["conversation"])
        did = f"d{i:05d}"
        acts = [a for s, a, _ in turns if s == "Teacher"]
        n_teacher = sum(1 for s, _, _ in turns if s == "Teacher")
        dlg.append(dict(
            dialogue_id=did, split=r["split"], qid=r["qid"], scenario=r["scenario"],
            question=r["question"], solution=r["ground_truth"],
            conversation=render(turns),
            outcome=OUTCOME.get(r["self-correctness"]),
            n_teacher_turns=n_teacher,
            share_telling=(sum(a == "telling" for a in acts) / n_teacher) if n_teacher else float("nan"),
            n_chars=len(render(turns)),
        ))
        for k, (s, a, t) in enumerate(turns):
            if s != "Teacher":
                continue
            mv.append(dict(
                dialogue_id=did, turn=k, question=r["question"],
                context=render(turns[:k]), utterance=t, move=a,
            ))

    d = pd.DataFrame(dlg)
    m = pd.DataFrame(mv)
    d.to_csv(os.path.join(DATA, "dialogues.csv"), index=False)
    m.to_csv(os.path.join(DATA, "moves.csv"), index=False)
    print(f"dialogues: {len(d)}  with outcome label: {d.outcome.notna().sum()}")
    print(d.outcome.value_counts(dropna=False).to_string())
    print(f"teacher turns: {len(m)}  with move label: {m.move.notna().sum()}")
    print(m.move.value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
