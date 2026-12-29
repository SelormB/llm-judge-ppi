"""Fake judge outputs (noisy, biased copies of the human labels) to test the pipeline
without a GPU. Never used for results. Writes results/judge/*_MOCK.csv."""
import os, numpy as np, pandas as pd
H = os.path.join(os.path.dirname(__file__), "..")
rng = np.random.default_rng(100)
d = pd.read_csv(f"{H}/data/dialogues.csv"); d = d[d.outcome.notna()]
labs = ["solved", "revealed", "not_solved"]
Y = np.eye(3)[d.outcome.map({l: i for i, l in enumerate(labs)}).values]
logit = 2.0 * Y + rng.normal(0, 1.2, Y.shape) + np.array([0.6, 0, 0])   # judge leans toward "solved"
P = np.exp(logit); P /= P.sum(1, keepdims=True)
o = pd.DataFrame({"dialogue_id": d.dialogue_id.values})
for i, l in enumerate(labs): o[f"p_{l}"] = P[:, i]
o["letter_mass"] = 0.97; o["n_tokens"] = 900; o["truncated"] = False
os.makedirs(f"{H}/results/judge", exist_ok=True); o.to_csv(f"{H}/results/judge/outcome_MOCK.csv", index=False)
m = pd.read_csv(f"{H}/data/moves.csv")
labs = ["focus", "probing", "telling", "generic"]
Y = np.eye(4)[m.move.map({l: i for i, l in enumerate(labs)}).values]
logit = 2.2 * Y + rng.normal(0, 1.3, Y.shape) + np.array([0, 0, -0.4, 0])
P = np.exp(logit); P /= P.sum(1, keepdims=True)
o = m[["dialogue_id", "turn"]].copy()
for i, l in enumerate(labs): o[f"p_{l}"] = P[:, i]
o["letter_mass"] = 0.97; o["n_tokens"] = 700; o["truncated"] = False
o.to_csv(f"{H}/results/judge/move_MOCK.csv", index=False)
print("mock judge written")
