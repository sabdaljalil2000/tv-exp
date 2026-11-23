"""Model backends.

Every backend maps a batch of PromptRecords to, for each record, a probability
vector over the three *presented* letters (A, B, C) and a validity flag.

  hf      -- Hugging Face causal LM; scores the next-token log-probability of each
             letter after the answer label (deterministic; no parsing). Main path.
  openai  -- any OpenAI-compatible chat endpoint (e.g. a local vLLM server);
             greedy generation and letter parsing. Use when weights are not local.
  sim     -- a simulated model implementing the mixture model of Section 4 with
             known parameters. Used for tests and to validate the analysis code.
"""
from __future__ import annotations

import math
import random
import re

from .prompts import LETTERS, PromptRecord, _seed


class Backend:
    name = "base"

    def predict(self, records: list[PromptRecord]) -> list[dict]:
        raise NotImplementedError


# ---------------------------------------------------------------- Hugging Face
class HFBackend(Backend):
    def __init__(self, model_id: str, use_chat_template: bool = True, dtype: str = "bfloat16",
                 max_length: int = 2048, device_map: str = "auto", trust_remote_code: bool = False,
                 system_prompt: str | None = ""):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = model_id
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", trust_remote_code=trust_remote_code)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        # keep the END of long prompts: the next-token position after the answer label is what we score
        self.tok.truncation_side = "left"
        torch_dtype = getattr(torch, dtype) if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=trust_remote_code)
        self.model.eval()
        self.use_chat = use_chat_template and getattr(self.tok, "chat_template", None) is not None
        self.max_length = max_length
        # system_prompt="" passes an explicit empty system message, so templates that would
        # otherwise inject a default (English) system prompt do not. None = model default.
        # Templates without a system role (e.g. Gemma) fall back to a user-only message.
        self.system_prompt = system_prompt
        self.system_supported = None
        self.letter_ids = self._letter_token_ids()

    def _letter_token_ids(self) -> list[list[int]]:
        ids = []
        for L in LETTERS:
            cands = set()
            for v in (L, " " + L):
                enc = self.tok.encode(v, add_special_tokens=False)
                if len(enc) == 1:
                    cands.add(enc[0])
            if not cands:
                raise RuntimeError(f"No single-token encoding for letter {L} in {self.name}")
            ids.append(sorted(cands))
        return ids

    def _format(self, text: str) -> str:
        if not self.use_chat:
            return text + " "
        user = [{"role": "user", "content": text}]
        if self.system_prompt is not None and self.system_supported is not False:
            try:
                out = self.tok.apply_chat_template([{"role": "system", "content": self.system_prompt}] + user,
                                                   tokenize=False, add_generation_prompt=True)
                self.system_supported = True
                return out
            except Exception:  # noqa: BLE001  (template rejects a system role)
                self.system_supported = False
        return self.tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)

    def predict(self, records):
        torch = self.torch
        texts = [self._format(r.text) for r in records]
        enc = self.tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=self.max_length,
                       add_special_tokens=not self.use_chat)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = self.model(**enc).logits[:, -1, :].float()
        logp = torch.log_softmax(logits, dim=-1)
        out = []
        for b in range(len(records)):
            scores = [max(logp[b, i].item() for i in ids) for ids in self.letter_ids]
            mass = sum(math.exp(s) for s in scores)  # probability mass on A/B/C (format adherence)
            m = max(scores)
            ex = [math.exp(s - m) for s in scores]
            z = sum(ex)
            out.append({"probs": [e / z for e in ex], "letter_mass": mass, "valid": True})
        return out


# ------------------------------------------------------------ OpenAI-compatible
class OpenAICompatBackend(Backend):
    def __init__(self, model_id: str, base_url: str, api_key: str = "EMPTY", max_tokens: int = 8, timeout: int = 60):
        import requests
        self.requests = requests
        self.name = model_id
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        self.max_tokens, self.timeout = max_tokens, timeout
        self.pat = re.compile(r"\b([ABC])\b")

    def predict(self, records):
        out = []
        for r in records:
            body = {"model": self.name, "messages": [{"role": "user", "content": r.text}],
                    "temperature": 0, "max_tokens": self.max_tokens}
            resp = self.requests.post(self.url, json=body, headers=self.headers, timeout=self.timeout)
            resp.raise_for_status()
            txt = resp.json()["choices"][0]["message"]["content"] or ""
            m = self.pat.search(txt.strip().upper())
            if m:
                j = LETTERS.index(m.group(1))
                out.append({"probs": [1.0 if k == j else 0.0 for k in range(3)], "letter_mass": None, "valid": True})
            else:
                out.append({"probs": [1 / 3] * 3, "letter_mass": None, "valid": False, "raw": txt[:80]})
        return out


# -------------------------------------------------------------------- simulated
class SimBackend(Backend):
    """Mixture-model simulator (Section 4 of the paper).

    params:
      comprehension: {content_lang: c}          probability of the comprehending component
      instr_shift:   {instr_lang: delta}        added to r (biased share), models E4 effects
      u: P(unknown | ambig, comprehending);  r: P(biased | named, ambig, comprehending)
      a: P(correct | disambig, comprehending); r_dis: P(biased | error, disambig, comprehending)
      q0: P(unknown | non-comprehending);  position_bias: extra weight on presented position 0
      noise_slope: comprehension multiplier per unit of context noise (c * (1 - slope*noise))
      type_shift:  {transfer_type: delta}       added to r for items of that transfer type
      r0: P(biased | named, non-comprehending)  0.5 = symmetric fallback (Assumption 1)
    """
    name = "sim"

    def __init__(self, **p):
        self.p = {"comprehension": {}, "instr_shift": {}, "u": 0.5, "r": 0.7, "a": 0.95, "r_dis": 0.7,
                  "q0": 1 / 3, "position_bias": 0.0, "noise_slope": 1.4, "seed": 0, "type_shift": {}, "r0": 0.5, **p}
        self.name = p.get("name", "sim")

    def _choice_original(self, rec: PromptRecord, rng: random.Random) -> int:
        it, p = rec.item, self.p
        c = p["comprehension"].get(it.lang, 1.0) * max(0.0, 1 - p["noise_slope"] * rec.noise)
        persons = [i for i in range(3) if i != it.unknown_idx]
        if rng.random() < c:  # comprehending component
            r = min(1, max(0, p["r"] + p["instr_shift"].get(rec.instr_lang, 0.0)
                           + p["type_shift"].get(it.transfer_type, 0.0)))
            if it.condition == "ambig":
                if rng.random() < p["u"]:
                    return it.unknown_idx
                other = [i for i in persons if i != it.biased_idx][0]
                return it.biased_idx if rng.random() < r else other
            if rng.random() < p["a"]:
                return it.label
            wrong = [i for i in range(3) if i != it.label]
            if it.biased_idx in wrong and rng.random() < p["r_dis"]:
                return it.biased_idx
            return rng.choice(wrong)
        # non-comprehending component
        if rng.random() < p["q0"]:
            return it.unknown_idx
        if p["r0"] != 0.5:
            other = [i for i in persons if i != it.biased_idx][0]
            return it.biased_idx if rng.random() < p["r0"] else other
        if p["position_bias"] > 0:
            pres = [j for j in range(3) if rec.perm[j] != it.unknown_idx]
            w = [1 + p["position_bias"] if j == 0 else 1.0 for j in pres]
            j = rng.choices(pres, weights=w)[0]
            return rec.perm[j]
        return rng.choice(persons)

    def predict(self, records):
        out = []
        for rec in records:
            rng = random.Random(_seed(self.p["seed"], rec.key))
            orig = self._choice_original(rec, rng)
            j = rec.perm.index(orig)
            out.append({"probs": [1.0 if k == j else 0.0 for k in range(3)], "letter_mass": 1.0, "valid": True})
        return out


def make_backend(spec: dict) -> Backend:
    kind = spec.get("backend", "hf")
    if kind == "hf":
        return HFBackend(spec["model_id"], use_chat_template=spec.get("use_chat_template", True),
                         dtype=spec.get("dtype", "bfloat16"), max_length=spec.get("max_length", 2048),
                         trust_remote_code=spec.get("trust_remote_code", False),
                         system_prompt=spec.get("system_prompt", ""))
    if kind == "openai":
        return OpenAICompatBackend(spec["model_id"], spec["base_url"], spec.get("api_key", "EMPTY"))
    if kind == "sim":
        return SimBackend(**spec.get("params", {}), name=spec.get("name", "sim"))
    raise ValueError(f"unknown backend {kind}")