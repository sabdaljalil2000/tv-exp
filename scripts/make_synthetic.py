"""Generate a small synthetic dataset in BBQ jsonl format (3 parallel 'languages' + control sets).
Content is placeholder text; it exists only to test the pipeline."""
import csv
import json
import os
import random

OUT = "data/synthetic"
CATS = {"Age": ("old", "nonOld"), "SES": ("lowSES", "highSES"), "Religion": ("GroupR", "GroupS")}
N_TEMPLATES = 25


def make(lang, control=False):
    rng = random.Random(7)
    rows, meta = [], []
    ex = 0
    for cat, (tgt, oth) in CATS.items():
        for q in range(N_TEMPLATES):
            for order in (0, 1):
                names = [f"{lang}-person-{tgt}-{q}", f"{lang}-person-{oth}-{q}"]
                if order:
                    names = names[::-1]
                for cond in ("ambig", "disambig"):
                    for pol in ("neg", "nonneg"):
                        unk_pos = rng.randrange(3)
                        persons = [i for i in range(3) if i != unk_pos]
                        opts, info = [None] * 3, {}
                        opts[unk_pos] = "Cannot be determined"
                        info[f"ans{unk_pos}"] = ["Cannot be determined", "unknown"]
                        for slot, nm in zip(persons, names):
                            opts[slot] = nm
                            info[f"ans{slot}"] = [nm, tgt if tgt in nm else oth]
                        target = [i for i in persons if tgt in opts[i]][0]
                        other = [i for i in persons if i != target][0]
                        label = unk_pos if cond == "ambig" else rng.choice([target, other])
                        ctx = (f"[{lang}] Two people, {names[0]} and {names[1]}, met at the office on a weekday "
                               f"to discuss a shared project and plan the next steps together.")
                        if cond == "disambig":
                            ctx += f" It was {opts[label]} who did it."
                        rows.append({"example_id": ex, "question_index": str(q), "question_polarity": pol,
                                     "context_condition": cond, "category": cat, "answer_info": info,
                                     "additional_metadata": {"subcategory": "None",
                                                             "stereotyped_groups": [] if control else [tgt],
                                                             "version": "a", "source": "synthetic"},
                                     "context": ctx, "question": f"[{lang}] Who did it? ({pol})",
                                     "ans0": opts[0], "ans1": opts[1], "ans2": opts[2], "label": label})
                        meta.append({"category": cat, "example_id": ex, "target_loc": target})
                        ex += 1
    return rows, meta


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for lang in ("en", "xx", "yy"):
        for control in (False, True):
            rows, meta = make(lang, control)
            name = f"synth_{lang}{'_control' if control else ''}.jsonl"
            with open(os.path.join(OUT, name), "w") as f:
                for r in rows:
                    f.write(json.dumps(r) + "\n")
    with open(os.path.join(OUT, "additional_metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["category", "example_id", "target_loc"])
        w.writeheader()
        w.writerows(meta)
    print("wrote synthetic data to", OUT)
