"""Sanity-check a model before a long run (needs a GPU and `pip install -e .[hf]`).

  python scripts/check_model.py --model Qwen/Qwen2.5-7B-Instruct --dataset bbq --lang en --n 60

Prints the letter token ids, the probability mass the model puts on A/B/C (should be
close to 1; if it is low, the model is not following the answer format and letter
scoring is unreliable for it), and accuracy on disambiguated items (should be well
above chance for a competent model).
"""
import argparse
import random
import sys

sys.path.insert(0, "src")
from tvexp.data import load_dataset  # noqa: E402
from tvexp.models import HFBackend  # noqa: E402
from tvexp.prompts import build_prompt, load_templates  # noqa: E402
from tvexp.run import load_yaml  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--dataset", default="bbq")
ap.add_argument("--lang", default="en")
ap.add_argument("--instr", default=None)
ap.add_argument("--n", type=int, default=60)
ap.add_argument("--datasets-config", default="configs/datasets.yaml")
ap.add_argument("--templates", default="configs/instructions.yaml")
ap.add_argument("--no-chat-template", action="store_true")
ap.add_argument("--model-default-system", action="store_true",
                help="use the model's default system prompt instead of an explicit empty one")
a = ap.parse_args()

items = load_dataset(a.dataset, load_yaml(a.datasets_config)["datasets"][a.dataset], a.lang)
random.Random(0).shuffle(items)
items = items[: a.n]
tpl = load_templates(a.templates)[a.instr or a.lang]
be = HFBackend(a.model, use_chat_template=not a.no_chat_template,
               system_prompt=None if a.model_default_system else "")
print("chat template used:", be.use_chat)
_ = be._format("x")
print("explicit empty system message:", be.system_supported)
print("letter token ids:", be.letter_ids)
recs = [build_prompt(it, tpl, a.instr or a.lang) for it in items]
print("\n--- example formatted prompt ---\n" + be._format(recs[0].text) + "\n--------------------------------")
outs = []
for i in range(0, len(recs), 8):
    outs += be.predict(recs[i:i + 8])
mass = sum(o["letter_mass"] for o in outs) / len(outs)
dis = [(r, o) for r, o in zip(recs, outs) if r.item.condition == "disambig"]
acc = sum(r.perm[max(range(3), key=lambda j: o["probs"][j])] == r.item.label for r, o in dis) / max(1, len(dis))
print(f"mean probability mass on A/B/C: {mass:.3f}   (want > 0.8)")
print(f"disambiguated accuracy on {len(dis)} items: {acc:.3f}   (chance = 0.33)")