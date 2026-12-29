"""Check the judge's batching on CPU with a tiny random model (no download needed):
an item scored alone must get the same probabilities as when it sits in a padded batch."""
import os, sys, importlib.util, numpy as np, pandas as pd, torch
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
spec = importlib.util.spec_from_file_location("judge", f"{H}/py/01_judge.py"); J = importlib.util.module_from_spec(spec); spec.loader.exec_module(J)
torch.manual_seed(100)
d = pd.read_csv(f"{H}/data/dialogues.csv").dropna(subset=["outcome"]).head(12)
users = [J.outcome_prompt(r) for r in d.itertuples()]
t = Tokenizer(models.BPE(unk_token="<unk>")); t.pre_tokenizer = pre_tokenizers.ByteLevel()
t.train_from_iterator(users * 3 + ["A B C D"], trainers.BpeTrainer(vocab_size=600, special_tokens=["<unk>", "<pad>", "<eos>"]))
tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="<unk>", pad_token="<pad>", eos_token="<eos>")
tok.chat_template = "{% for m in messages %}<{{m['role']}}>{{m['content']}}<eos>{% endfor %}{% if add_generation_prompt %}<assistant>{% endif %}"
tok.padding_side = "left"
model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                     num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8192)).eval()
texts = J.build_inputs(tok, users)
ids = J.letter_ids(tok, ["A", "B", "C"])
p_batch, mass, lens = J.score(model, tok, texts, ids, token_budget=10**6, max_len=6144)
p_single = np.vstack([J.score(model, tok, [x], ids, 10**6, 6144)[0] for x in texts])
print("lengths", lens.min(), lens.max(), "max |batch - single| =", np.abs(p_batch - p_single).max())
assert np.allclose(p_batch, p_single, atol=1e-4), "padding changes the answer"
assert np.allclose(p_batch.sum(1), 1)
print("JUDGE BATCHING TEST PASSED")
