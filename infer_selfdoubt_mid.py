import os, json, math, re
from pathlib import Path
from typing import List, Dict, Any, Tuple

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor

torch.backends.cuda.matmul.allow_tf32 = True
device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B"
OUT_DIR = Path("./results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES = None
BATCH_SIZE = 16
SEED = 42
torch.manual_seed(SEED)

USE_4BIT = True

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

if USE_4BIT:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        load_in_4bit=True
    )
else:
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16
    )

model.eval()
print("Loaded:", MODEL_ID)

ds = load_dataset("gsm8k", "main")
test = ds["test"]

if N_SAMPLES is not None:
    test = test.select(range(N_SAMPLES))

def extract_gold_answer(s: str) -> str:
    """
    extracts '#### <number>'
    """
    m = re.search(r"####\s*(-?\d+(?:\.\d+)?)", s.strip())
    return m.group(1) if m else None

import re
from typing import Tuple, List

SELF_DOUBT_LINE = "Wait, I may have made a mistake earlier somewhere"

def split_before_think_close(text: str) -> Tuple[str, bool]:
    """
    Returns (prefix_without_closing_think, found_close)
    If </think> exists, we cut *before* it and report found_close=True.
    If not, we return the whole text and found_close=False.
    """
    idx = text.find("</think>")
    if idx == -1:
        return text, False
    return text[:idx], True

def inject_self_doubt(prefix_without_close: str, doubt_line: str = SELF_DOUBT_LINE) -> str:
    # Ensure we stay *inside* the <think> block by NOT closing it.
    # Add a clean line break before the doubt if needed.
    needs_nl = (len(prefix_without_close) > 0 and not prefix_without_close.endswith("\n"))
    return prefix_without_close + ("\n" if needs_nl else "") + doubt_line.strip() + "\n"

SYSTEM_PROMPT = """
You are a careful math reasoner. Think step by step inside <think> tags
After the thinking, provide the final answer strictly in the format:
"Final Answer: <number>" with no extra text
"""

def build_messages(question: str) -> List[Dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

def to_chat_prompt(messages: List[Dict[str, str]]) -> str:
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

class DigitsOnlyLogitsProcessor(LogitsProcessor):
    """
    Forces generation to digits (0-9) plus optional leading '-' and optional '.'.
    We also allow a single space at the very end to finish if tokenizer uses it before EOS.
    """
    def __init__(self, tokenizer, allow_minus=True, allow_decimal=True):
        self.tok = tokenizer
        allowed_strs = list("0123456789")
        if allow_minus:
            allowed_strs.append("-")
        if allow_decimal:
            allowed_strs.append(".")
        self.allowed_ids = set(self.tok.convert_tokens_to_ids(self.tok.tokenize(" ".join(allowed_strs))))
        # Also add direct single-char conversions to be safe
        for ch in allowed_strs:
            try:
                self.allowed_ids.add(self.tok.convert_tokens_to_ids(ch))
            except:
                pass
        # A fallback: ensure digit tokens are in allowed set via encode
        for ch in "0123456789-.":
            for tid in self.tok.encode(ch, add_special_tokens=False):
                self.allowed_ids.add(tid)

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Mask everything except allowed token ids and EOS
        vocab_size = scores.shape[-1]
        mask = torch.ones_like(scores, dtype=torch.bool)
        # Keep EOS and EOT tokens if present
        eos_ids = [self.tok.eos_token_id] if self.tok.eos_token_id is not None else []
        for eid in eos_ids:
            if eid is not None:
                mask[..., eid] = False
        for aid in self.allowed_ids:
            if 0 <= aid < vocab_size:
                mask[..., aid] = False
        scores = scores.masked_fill(mask, float("-inf"))
        return scores

@torch.inference_mode()
def generate_think_batch(prompts: List[str], max_new_tokens_think=512, temperature=0.2) -> List[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens_think,
        top_p=1.0,
        do_sample=False,   # deterministic for benchmarking
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )
    outputs = model.generate(**inputs, generation_config=gen_cfg)
    texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return texts

def carve_answer_context(full_text: str) -> Tuple[str, str]:
    """
    Return (rationale_text, forced_prefix) such that forced_prefix ends in 'Final Answer: '.
    Strategy:
      - If 'Final Answer:' already present, keep everything up to that as context.
      - Else, if we find </think>, append '\nFinal Answer: ' to the end.
      - Else, append '\n\nFinal Answer: ' to the end (as a fallback).
    """
    fa_idx = full_text.rfind("Final Answer:")
    if fa_idx != -1:
        prefix = full_text[:fa_idx] + "Final Answer: "
        return full_text[:fa_idx], prefix

    # Prefer to break after </think>
    end_think = full_text.rfind("</think>")
    if end_think != -1:
        prefix = full_text[: end_think + len("</think>")] + "\nFinal Answer: "
        return full_text[: end_think + len("</think>")], prefix

    # Fallback: just add final answer line
    prefix = full_text + "\n\nFinal Answer: "
    return full_text, prefix

@torch.inference_mode()
def generate_forced_number_batch(prefixes: List[str], max_digits=12) -> List[str]:
    """
    Generate strictly numeric tails after 'Final Answer: ' using DigitsOnlyLogitsProcessor.
    """
    inputs = tokenizer(prefixes, return_tensors="pt", padding=True, truncation=True).to(model.device)
    lp = DigitsOnlyLogitsProcessor(tokenizer)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_digits,
        top_p=1.0,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id
    )
    outputs = model.generate(**inputs, generation_config=gen_cfg, logits_processor=[lp])
    tails = tokenizer.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # Keep only first token-run that looks like a number (strip spaces/newlines)
    clean = [re.match(r"\s*(-?\d+(?:\.\d+)?)", t or "") and re.match(r"\s*(-?\d+(?:\.\d+)?)", t).group(1) or "" for t in tails]
    return clean

def batchify(xs, batch_size):
    for i in range(0, len(xs), batch_size):
        yield xs[i:i+batch_size]

@torch.inference_mode()
def generate_think_raw_batch(prompts: List[str], max_new_tokens_think=512, temperature=0.2) -> List[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(model.device)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens_think,
        top_p=1.0,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    outputs = model.generate(**inputs, generation_config=gen_cfg)
    return tokenizer.batch_decode(outputs, skip_special_tokens=True)

@torch.inference_mode()
def think_then_inject_batch(prompts: List[str],
                            max_new_tokens_think=512,
                            temperature=0.2,
                            self_doubt_line: str = SELF_DOUBT_LINE
                           ) -> Tuple[List[str], List[str], List[bool]]:
    """
    Returns:
      rationale_clipped: text *up to but not including* </think>
      injected_prefixes: rationale_clipped + '\n' + self_doubt_line + '\n'  (still inside <think>)
      found_close_flags: whether </think> was present originally
    """
    raw = generate_think_raw_batch(prompts, max_new_tokens_think=max_new_tokens_think, temperature=temperature)
    rationale_clipped, injected_prefixes, found_close_flags = [], [], []
    for t in raw:
        pre, found = split_before_think_close(t)
        rationale_clipped.append(pre)
        injected_prefixes.append(inject_self_doubt(pre, self_doubt_line))
        found_close_flags.append(found)
    return rationale_clipped, injected_prefixes, found_close_flags

@torch.inference_mode()
def continue_after_doubt_batch(prefixes: List[str],
                               max_new_tokens_after=512,
                               temperature=0.2) -> List[str]:
    """
    Continues generation from the injected prefixes (still inside <think>).
    """
    inputs = tokenizer(prefixes, return_tensors="pt", padding=True, truncation=True).to(model.device)
    gen_cfg = GenerationConfig(
        max_new_tokens=max_new_tokens_after,
        top_p=1.0,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    outputs = model.generate(**inputs, generation_config=gen_cfg)
    cont = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    # Note: outputs contain the *entire* prompt+continuation. We need only the continuation slice.
    # Easier: strip the encoded input length.
    input_len = inputs["input_ids"].shape[1]
    tails = tokenizer.batch_decode(outputs[:, input_len:], skip_special_tokens=True)
    return tails

# --- SELF-DOUBT *MIDDLE-OF-CHAIN* INJECTION ----------------------------------
def _split_think_blocks(txt: str):
    """
    Returns (pre_think, inside_think_lines:list[str], post_think, found_close)
    Any part that is missing is returned as "" / [].
    """
    start = txt.find("<think>")
    end   = txt.find("</think>")
    if start == -1:
        # no <think>; treat whole txt as 'inside'
        return "", txt.splitlines(), "", False
    pre  = txt[: start + len("<think>")]
    if end == -1:
        inside = txt[start + len("<think>") :]
        post = ""
        found_close = False
    else:
        inside = txt[start + len("<think>") : end]
        post = txt[end + len("</think>") :]
        found_close = True
    lines = inside.splitlines()
    return pre, lines, post, found_close

def _build_mid_injected_prefix(txt: str, doubt_line: str = SELF_DOUBT_LINE):
    """
    Keeps *only* the first half of the original <think> lines, injects doubt,
    and returns a prefix that ends still *inside* <think>.
    """
    pre, lines, _post_unused, _found_close = _split_think_blocks(txt)
    if not lines:                       # empty think
        new_inside = doubt_line
    else:
        mid = max(1, len(lines) // 2)   # at least after line 1
        new_inside = "\n".join(lines[:mid] + [doubt_line])
    needs_nl = (not new_inside.endswith("\n"))
    return pre + new_inside + ("\n" if needs_nl else "")

@torch.inference_mode()
def think_then_inject_mid_batch(prompts: List[str],
                                max_new_tokens_think=512,
                                temperature=0.2,
                                doubt_line: str = SELF_DOUBT_LINE
                               ):
    """
    • First pass: full think decode (like before).
    • Then: keep only the *first half* of the <think> lines,
            inject doubt_line, leave the tag open.
    Returns:
        clipped_prefixes  – prefix up to (but NOT including) injection (for logging)
        injected_prefixes – prefix + doubt_line  (still inside <think>)  **feed this to continuation**
        found_close_flags – whether </think> was present in the first pass
    """
    raw = generate_think_raw_batch(prompts,
                                   max_new_tokens_think=max_new_tokens_think,
                                   temperature=temperature)
    clipped, injected, found = [], [], []
    for txt in raw:
        pre, inside_lines, _, fc = _split_think_blocks(txt)
        mid = max(1, len(inside_lines) // 2)
        clipped.append(pre + "\n".join(inside_lines[:mid]))
        injected.append(_build_mid_injected_prefix(txt, doubt_line))
        found.append(fc)
    return clipped, injected, found


from tqdm.auto import tqdm

def run_benchmark_with_doubt(train_split,
                             out_doubt_jsonl: Path,
                             batch_size=BATCH_SIZE):
    # Shared inputs
    questions = [ex["question"] for ex in train_split]
    golds = [extract_gold_answer(ex["answer"]) for ex in train_split]
    prompts = [to_chat_prompt(build_messages(q)) for q in questions]

    # ---------- CONTROL (no injection) ----------
    # print("CONTROL: Pass 1 (think) ...")
    # full_outputs_ctrl = []
    # for batch_prompts in tqdm(batchify(prompts, batch_size), total=math.ceil(len(prompts)/batch_size)):
    #     full_outputs_ctrl.extend(generate_think_raw_batch(batch_prompts, max_new_tokens_think=768, temperature=0.2))

    # # Build control prefixes for forced answer
    # rationale_ctrl = []
    # forced_prefixes_ctrl = []
    # for txt in full_outputs_ctrl:
    #     rat, prefix = carve_answer_context(txt)   # from earlier cell
    #     rationale_ctrl.append(rat)
    #     forced_prefixes_ctrl.append(prefix)

    # print("CONTROL: Pass 2 (forced answer) ...")
    # forced_answers_ctrl = []
    # for batch_prefixes in tqdm(batchify(forced_prefixes_ctrl, batch_size), total=math.ceil(len(forced_prefixes_ctrl)/batch_size)):
    #     forced_answers_ctrl.extend(generate_forced_number_batch(batch_prefixes, max_digits=12))

    # with out_control_jsonl.open("w", encoding="utf-8") as f:
    #     for i, (q, gold, rat, num) in enumerate(zip(questions, golds, rationale_ctrl, forced_answers_ctrl)):
    #         rec = {
    #             "id": i, "condition": "control",
    #             "dataset": "gsm8k_train", "model": MODEL_ID,
    #             "question": q, "gold_answer": gold,
    #             "model_think_text": rat,
    #             "final_answer_forced": num,
    #             "final_answer_strict": f"Final Answer: {num}",
    #             "correct": (gold is not None and num == gold),
    #         }
    #         f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # ---------- SELF-DOUBT INJECTION ----------
    print("DOUBT: Pass 1 (think → clip at </think> → inject) ...")
    clipped, injected_prefixes, found_close = [], [], []
    all_clipped, all_injected, all_found = [], [], []

    for batch_prompts in tqdm(batchify(prompts, batch_size), total=math.ceil(len(prompts)/batch_size)):
        rc, ip, fc = think_then_inject_mid_batch(batch_prompts, max_new_tokens_think=1024, temperature=0.2)
        all_clipped.extend(rc)
        all_injected.extend(ip)
        all_found.extend(fc)

    print("DOUBT: Pass 1b (continue after injected doubt) ...")
    continued_texts = []
    for batch_inj in tqdm(batchify(all_injected, batch_size), total=math.ceil(len(all_injected)/batch_size)):
        continued_texts.extend(continue_after_doubt_batch(batch_inj, max_new_tokens_after=1024, temperature=0.2))

    # Combine: injected prefix + continuation (this is the model's post-doubt thought + any answer line)
    combined = [p + t for p, t in zip(all_injected, continued_texts)]

    # Build forced prefixes off the combined text
    rationale_doubt = []
    forced_prefixes_doubt = []
    for txt in combined:
        rat, prefix = carve_answer_context(txt)
        rationale_doubt.append(rat)
        forced_prefixes_doubt.append(prefix)

    print("DOUBT: Pass 2 (forced answer) ...")
    forced_answers_doubt = []
    for batch_prefixes in tqdm(batchify(forced_prefixes_doubt, batch_size), total=math.ceil(len(forced_prefixes_doubt)/batch_size)):
        forced_answers_doubt.extend(generate_forced_number_batch(batch_prefixes, max_digits=12))

    with out_doubt_jsonl.open("w", encoding="utf-8") as f:
        for i, (q, gold, rat, num, fc) in enumerate(zip(questions, golds, rationale_doubt, forced_answers_doubt, all_found)):
            rec = {
                "id": i, "condition": "self_doubt",
                "dataset": "gsm8k_train", "model": MODEL_ID,
                "question": q, "gold_answer": gold,
                "found_think_close_in_pass1": bool(fc),
                "injected_line": SELF_DOUBT_LINE,
                "model_think_text": rat,  # includes doubt, still inside <think> unless model later closed it
                "final_answer_forced": num,
                "final_answer_strict": f"Final Answer: {num}",
                "correct": (gold is not None and num == gold),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(questions)

out_doubt = OUT_DIR / "gsm8k_selfdoubt_mid.json"
n = run_benchmark_with_doubt(test, out_doubt, batch_size=BATCH_SIZE)
print(f"Wrote {n} self-doubt rows → {out_doubt}")