"""
Generate expert model trajectories with top-k logprobs for proxy metric evaluation.

For each problem in a benchmark dataset, this script:
1. Generates a full reasoning trajectory using an expert model
2. Captures the top-k (default 20) logprobs at each generated token
3. Saves trajectories as Parquet (with msgpack-encoded logprobs)
4. Also emits backward-compatible JSONL for score_proxy_metric.py

Example usage (vLLM):
    python scripts/get_expert_trajectories.py \
        --model Qwen/Qwen3-Next-80B-A3B-Instruct \
        --model-short-name qwen3next \
        --backend vllm \
        --task aime
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
import random
import re
import time
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import msgpack
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from prompts import get_prompt
from grader import grade_answer


OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
EXCLUDED_DISCIPLINES = {"Science", "Engineering"}
MMLUPRO_CATEGORIES = {"computer science", "engineering"}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate expert trajectories with top-k logprobs.")
    p.add_argument("--model", required=True, help="HF model ID / path (vLLM) or Together model name.")
    p.add_argument("--model-short-name", required=True, help="Short name for output naming (e.g. 'glm-4.7').")
    p.add_argument("--backend", choices=("vllm", "together"), required=True)
    p.add_argument("--task", nargs="+", choices=("aime", "gpqa", "hmmt", "supergpqa", "mmlupro", "all"), required=True)
    p.add_argument("--top-k", type=int, default=20, help="Number of logprobs per token.")
    p.add_argument("--max-new-tokens", type=int, default=16384)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--sampling-top-k", type=int, default=20, help="Top-k sampling (vocab filter). -1 to disable.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch-size", type=int, default=64, help="Batch size for vLLM.")
    p.add_argument("--concurrency", type=int, default=64, dest="concurrency",
                   help="Max concurrent requests for Together API (default: 64).")
    p.add_argument("--out-dir", default="expert_outputs", help="Parent output directory.")
    p.add_argument("--prompt-type", default=None, help="Override prompt template.")
    p.add_argument("--grade", action="store_true", help="Also grade answers and store correctness.")
    p.add_argument("--force-finish", action="store_true",
                   help="Skip generation; finalize from existing progress.jsonl (grade + save parquet/jsonl/summary).")
    p.add_argument("--debug", type=int, default=None, metavar="N", help="Only run first N problems (for quick testing).")
    p.add_argument("--timeout", type=int, default=8000, help="HTTP timeout in seconds for API requests (default: 8000 ~ 2h13m).")
    p.add_argument("--together-api-key", default=None, help="Together API key (or set TOGETHER_API_KEY env).")
    args = p.parse_args(argv)
    if args.backend == "together" and not args.together_api_key:
        args.together_api_key = os.environ.get("TOGETHER_API_KEY")
        if not args.together_api_key:
            p.error("Together backend requires --together-api-key or TOGETHER_API_KEY env var.")
    return args


def build_messages(system_prompt: str, user_prompt: str) -> List[Dict[str, str]]:
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": user_prompt})
    return messages


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        # NOTE: do NOT call torch.cuda.manual_seed_all here — doing so before
        # vLLM forks its worker processes initialises CUDA in the parent
        # process, which causes "Cannot re-initialize CUDA in forked
        # subprocess". vLLM manages GPU seeding itself via SamplingParams.seed.
    except ImportError:
        pass


def extract_boxed_contents(text: str) -> List[str]:
    contents = []
    i = 0
    marker = r"\boxed{"
    mlen = len(marker)
    while True:
        start = text.find(marker, i)
        if start == -1:
            break
        j = start + mlen
        depth = 1
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            contents.append(text[start + mlen : j - 1])
            i = j
        else:
            break
    return contents


def extract_answer_from_response(response: str) -> Tuple[str, bool]:
    try:
        seg = response.strip()
        if "</think>" in seg:
            seg = seg.split("</think>")[1].strip()
        elif "[/THINK]" in seg:
            seg = seg.split("[/THINK]")[1].strip()
        if "</solution>" in seg:
            seg = seg.split("</solution>")[0].strip()
        seg = extract_boxed_contents(seg)[0]
        if seg.endswith("."):
            seg = seg[:-1]
        return seg, False
    except Exception:
        return "", True


def extract_gpqa_answer_from_response(response: str) -> Tuple[str, str, bool]:
    try:
        seg = response.strip()
        if "</think>" in seg:
            seg = seg.split("</think>")[1].strip()
        elif "[/THINK]" in seg:
            seg = seg.split("[/THINK]")[1].strip()
        for tag in ("</answer>", "</solution>"):
            if tag in seg:
                seg = seg.split(tag)[0].strip()
        if "\\boxed{" in seg:
            seg = seg.split("\\boxed{")[1].strip()
        if "boxed{" in seg:
            seg = seg.split("boxed{")[1].strip()
        if "\\text{" in seg:
            seg = seg.strip().split("\\text{")[1].strip()
        seg = re.sub(r"}(?!.*})", "", seg)
        if seg[0].lower() not in ["a", "b", "c", "d"]:
            seg = seg.split("\n")[-1].strip()
            found_option = False
            for w in seg.split(" "):
                if w in ["A.", "B.", "C.", "D.", "A", "B", "C", "D",
                         "a.", "b.", "c.", "d.", "a", "b", "c", "d"]:
                    seg = w if len(w) > 1 else w + " "
                    found_option = True
                    break
            if not found_option:
                if "option is " in seg.lower():
                    seg = seg.lower().split("option is ")[1].strip()[0] + " "
                elif "option " in seg.lower():
                    seg = seg.lower().split("option ")[1].strip()[0] + " "
                elif "answer is" in seg.lower():
                    seg = seg.lower().split("answer is")[1].strip()[0] + " "
                else:
                    seg = seg.replace(".", "").strip()[-1] + " "
        return seg[0], seg, False
    except Exception:
        return "", "", True


def extract_supergpqa_answer_from_response(response: str, valid_letters: List[str]) -> Tuple[str, str, bool]:
    try:
        seg = response.strip()
        if "</think>" in seg:
            seg = seg.split("</think>")[1].strip()
        elif "[/THINK]" in seg:
            seg = seg.split("[/THINK]")[1].strip()
        for tag in ("</answer>", "</solution>"):
            if tag in seg:
                seg = seg.split(tag)[0].strip()
        if "\\boxed{" in seg:
            seg = seg.split("\\boxed{")[1].strip()
        if "boxed{" in seg:
            seg = seg.split("boxed{")[1].strip()
        if "\\text{" in seg:
            seg = seg.strip().split("\\text{")[1].strip()
        seg = re.sub(r"}(?!.*})", "", seg)
        valid_lower = [l.lower() for l in valid_letters]
        if seg[0].lower() not in valid_lower:
            seg = seg.split("\n")[-1].strip()
            match_set = set()
            for l in valid_letters:
                match_set.update([l, l + ".", l.lower(), l.lower() + "."])
            found_option = False
            for w in seg.split(" "):
                if w in match_set:
                    seg = w if len(w) > 1 else w + " "
                    found_option = True
                    break
            if not found_option:
                if "option is " in seg.lower():
                    seg = seg.lower().split("option is ")[1].strip()[0] + " "
                elif "option " in seg.lower():
                    seg = seg.lower().split("option ")[1].strip()[0] + " "
                elif "answer is" in seg.lower():
                    seg = seg.lower().split("answer is")[1].strip()[0] + " "
                else:
                    seg = seg.replace(".", "").strip()[-1] + " "
        return seg[0].upper(), seg, False
    except Exception:
        return "", "", True


def load_task_data(task: str, prompt_type_override: Optional[str] = None, model_name: str = "") -> List[Dict[str, Any]]:
    from datasets import load_dataset, concatenate_datasets

    model_lower = model_name.lower()
    items: List[Dict[str, Any]] = []

    if task == "aime":
        ds = load_dataset("math-ai/aime25", split="test")
        pt = prompt_type_override or "aime"
        if "ministral" in model_lower:
            pt += "_mistral"
        for i, ex in enumerate(ds):
            problem = ex["problem"]
            answer = str(ex["answer"])
            sys_p, user_p = get_prompt(pt, problem)
            items.append({
                "problem_id": i,
                "problem_text": problem,
                "answer": answer,
                "domain": "aime",
                "messages": build_messages(sys_p, user_p),
                "prompt_type": pt,
                "task": "aime",
                "extra": {},
            })

    elif task == "gpqa":
        ds = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
        pt = prompt_type_override or "gpqa"
        if "ministral" in model_lower:
            pt += "_mistral"
        for i, ex in enumerate(ds):
            domain = ex["High-level domain"]
            question = ex["Question"]
            correct_answer = ex["Correct Answer"]
            incorrect = [ex["Incorrect Answer 1"], ex["Incorrect Answer 2"], ex["Incorrect Answer 3"]]
            incorrect = random.sample(incorrect, len(incorrect))
            correct_option = random.choice([0, 1, 2, 3])
            gold_letter = OPTION_LETTERS[correct_option]
            options = []
            for j in range(4):
                if j == correct_option:
                    options.append(correct_answer)
                else:
                    options.append(incorrect.pop())
            question_full = (
                f"Question: {question}\nOptions:\n"
                f"A. {options[0]}\nB. {options[1]}\nC. {options[2]}\nD. {options[3]}\n"
                "Provide your reasoning and then select the correct option (A, B, C, or D). "
                "Return the final answer option letter in the latex boxed format"
            )
            sys_p, user_p = get_prompt(pt, question_full)
            items.append({
                "problem_id": i,
                "problem_text": question_full,
                "answer": gold_letter,
                "domain": domain,
                "messages": build_messages(sys_p, user_p),
                "prompt_type": pt,
                "task": "gpqa",
                "extra": {"correct_answer_text": correct_answer, "gold_letter": gold_letter},
            })

    elif task == "hmmt":
        ds_feb25 = load_dataset("MathArena/hmmt_feb_2025", split="train")
        ds_nov25 = load_dataset("MathArena/hmmt_nov_2025", split="train")
        ds_feb26 = load_dataset("MathArena/hmmt_feb_2026", split="train")
        ds = concatenate_datasets([ds_feb25, ds_nov25, ds_feb26])
        pt = prompt_type_override or "aime"
        if "ministral" in model_lower:
            pt += "_mistral"
        for i, ex in enumerate(ds):
            problem = ex["problem"]
            answer = str(ex["answer"])
            sys_p, user_p = get_prompt(pt, problem)
            items.append({
                "problem_id": i,
                "problem_text": problem,
                "answer": answer,
                "domain": "hmmt",
                "messages": build_messages(sys_p, user_p),
                "prompt_type": pt,
                "task": "hmmt",
                "extra": {},
            })

    elif task == "supergpqa":
        raw = load_dataset("m-a-p/SuperGPQA", split="train")
        ds = raw.filter(lambda x: x["difficulty"] == "hard" and x["discipline"] not in EXCLUDED_DISCIPLINES)
        pt = prompt_type_override or "gpqa"
        if "ministral" in model_lower:
            pt += "_mistral"
        for i, ex in enumerate(ds):
            discipline = ex["discipline"]
            question = ex["question"]
            gold_letter = ex["answer_letter"]
            options = ex["options"]
            num_opts = len(options)
            valid_letters = OPTION_LETTERS[:num_opts]
            options_str = "\n".join(f"{OPTION_LETTERS[j]}. {options[j]}" for j in range(num_opts))
            letters_str = ", ".join(valid_letters)
            question_full = (
                f"Question: {question}\nOptions:\n{options_str}\n"
                f"Provide your reasoning and then select the correct option ({letters_str}). "
                "Return the final answer option letter in the latex boxed format"
            )
            sys_p, user_p = get_prompt(pt, question_full)
            items.append({
                "problem_id": i,
                "problem_text": question_full,
                "answer": gold_letter,
                "domain": discipline,
                "messages": build_messages(sys_p, user_p),
                "prompt_type": pt,
                "task": "supergpqa",
                "extra": {"correct_answer_text": ex["answer"], "valid_letters": valid_letters},
            })

    elif task == "mmlupro":
        raw = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
        ds = raw.filter(lambda x: x["category"] in MMLUPRO_CATEGORIES)
        pt = prompt_type_override or "gpqa"
        if "ministral" in model_lower:
            pt += "_mistral"
        for i, ex in enumerate(ds):
            category = ex["category"]
            question = ex["question"]
            gold_letter = ex["answer"]
            options = ex["options"]
            num_opts = len(options)
            valid_letters = OPTION_LETTERS[:num_opts]
            options_str = "\n".join(f"{OPTION_LETTERS[j]}. {options[j]}" for j in range(num_opts))
            letters_str = ", ".join(valid_letters)
            question_full = (
                f"Question: {question}\nOptions:\n{options_str}\n"
                f"Provide your reasoning and then select the correct option ({letters_str}). "
                "Return the final answer option letter in the latex boxed format"
            )
            sys_p, user_p = get_prompt(pt, question_full)
            items.append({
                "problem_id": i,
                "problem_text": question_full,
                "answer": gold_letter,
                "domain": category,
                "messages": build_messages(sys_p, user_p),
                "prompt_type": pt,
                "task": "mmlupro",
                "extra": {"valid_letters": valid_letters},
            })

    else:
        raise ValueError(f"Unknown task: {task}")

    print(f"Loaded {len(items)} problems for task '{task}'")
    return items


def init_vllm(args: argparse.Namespace):
    import torch
    from vllm import LLM

    gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    model_lower = args.model.lower()

    llm_kwargs = {
        "model": args.model,
        "tokenizer": args.model,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "tensor_parallel_size": max(gpu_count, 1),
        "max_model_len": args.max_new_tokens + 2048,
    }
    if "nvidia" in model_lower:
        llm_kwargs["mamba_ssm_cache_dtype"] = "float32"
    if "minimax" in model_lower:
        llm_kwargs["enable_expert_parallel"] = True
    if "ministral" in model_lower:
        llm_kwargs["tokenizer_mode"] = "mistral"
        llm_kwargs["config_format"] = "mistral"
        llm_kwargs["load_format"] = "mistral"

    print(f"Initializing vLLM with {gpu_count} GPU(s)...")
    llm = LLM(**llm_kwargs)
    return llm


def generate_with_vllm(problems: List[Dict], args: argparse.Namespace, out_dir: Path, llm=None) -> List[Dict]:
    import torch
    from vllm import SamplingParams

    model_lower = args.model.lower()
    enable_thinking = "nemotron" in model_lower or "qwen3" in model_lower

    results: List[Dict] = []
    total = len(problems)
    batch_size = args.batch_size

    for batch_start in tqdm(range(0, total, batch_size), desc="vLLM batches"):
        batch = problems[batch_start : batch_start + batch_size]
        batch_messages = [p["messages"] for p in batch]
        sampling_params = [
            SamplingParams(
                max_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.sampling_top_k,
                seed=args.seed + p["problem_id"],
                logprobs=args.top_k,
            )
            for p in batch
        ]

        chat_kwargs = {}
        if enable_thinking:
            chat_kwargs["chat_template_kwargs"] = {"enable_thinking": True}

        outputs = llm.chat(batch_messages, sampling_params=sampling_params, **chat_kwargs)

        for p, request_output in zip(batch, outputs):
            completion = request_output.outputs[0]
            text = completion.text.strip()
            token_ids = list(completion.token_ids)
            finish_reason = completion.finish_reason or ""

            sampled_tokens: List[Tuple[int, str, float]] = []
            per_position_logprobs: List[List[Tuple[int, str, float]]] = []
            if completion.logprobs:
                for pos_idx, position_lps in enumerate(completion.logprobs):
                    top_k_entries = sorted(
                        [
                            (tid, lp.decoded_token, lp.logprob)
                            for tid, lp in position_lps.items()
                        ],
                        key=lambda x: x[2],
                        reverse=True,
                    )
                    per_position_logprobs.append(top_k_entries)
                    sampled_tid = token_ids[pos_idx] if pos_idx < len(token_ids) else None
                    if sampled_tid is not None and sampled_tid in position_lps:
                        lp = position_lps[sampled_tid]
                        sampled_tokens.append((sampled_tid, lp.decoded_token, lp.logprob))
                    else:
                        sampled_tokens.append(tuple(top_k_entries[0]))

            result = {
                **p,
                "solution": text,
                "num_tokens": len(token_ids),
                "finish_reason": finish_reason,
                "token_ids": token_ids,
                "sampled_tokens": sampled_tokens,
                "logprobs": per_position_logprobs,
                "model": args.model,
            }
            save_result_incremental(result, out_dir)
            results.append(result)

    return results


async def _together_generate_one(
    client,
    problem: Dict,
    args: argparse.Namespace,
    semaphore: asyncio.Semaphore,
    max_retries: int = 5,
) -> Dict:
    async with semaphore:
        last_exc = None
        for attempt in range(max_retries):
            try:
                create_kwargs = {
                    "model": args.model,
                    "messages": problem["messages"],
                    "max_tokens": args.max_new_tokens,
                    "temperature": args.temperature,
                    "top_p": args.top_p,
                    "seed": args.seed + problem["problem_id"],
                    "logprobs": True,
                    "top_logprobs": args.top_k,
                }
                if args.sampling_top_k > 0:
                    create_kwargs["extra_body"] = {"top_k": args.sampling_top_k}
                response = await client.chat.completions.create(**create_kwargs)
                choice = response.choices[0]
                msg = choice.message
                content = msg.content or ""
                finish_reason = choice.finish_reason or ""

                reasoning = getattr(msg, "reasoning", None) or getattr(msg, "reasoning_content", None) or ""

                if reasoning:
                    text = f"<think>\n{reasoning}\n</think>\n{content}"
                else:
                    text = content

                sampled_tokens: List[Tuple[str, float]] = []
                per_position_logprobs: List[List[Tuple[str, float]]] = []

                if choice.logprobs and choice.logprobs.content:
                    for token_info in choice.logprobs.content:
                        sampled_tokens.append((token_info.token, token_info.logprob))
                        top_k_entries: List[Tuple[str, float]] = []
                        if token_info.top_logprobs:
                            for tlp in token_info.top_logprobs:
                                top_k_entries.append((tlp.token, tlp.logprob))
                        per_position_logprobs.append(top_k_entries)

                if not text.strip() and sampled_tokens:
                    text = "".join(tok for tok, _ in sampled_tokens)

                return {
                    **problem,
                    "solution": text.strip(),
                    "num_tokens": len(per_position_logprobs),
                    "finish_reason": finish_reason,
                    "sampled_tokens": sampled_tokens,
                    "logprobs": per_position_logprobs,
                    "model": args.model,
                }

            except Exception as e:
                last_exc = e
                err_str = str(e).lower()
                retryable = any(k in err_str for k in ("rate", "429", "500", "502", "503", "timeout", "timed out"))
                if retryable and attempt < max_retries - 1:
                    wait = min(2 ** attempt * 1.0, 60.0) + random.random()
                    tqdm.write(f"  [RETRY] problem {problem['problem_id']} in {wait:.1f}s (attempt {attempt+1}/{max_retries}): {e}")
                    await asyncio.sleep(wait)
                elif not retryable:
                    tqdm.write(f"  [ERROR] problem {problem['problem_id']}: {e}")
                    raise

        tqdm.write(f"  [FAILED] problem {problem['problem_id']} after {max_retries} retries: {last_exc}")
        raise RuntimeError(f"Failed after {max_retries} retries for problem {problem['problem_id']}: {last_exc}")


async def _together_generate_all(problems: List[Dict], args: argparse.Namespace, out_dir: Path) -> List[Dict]:
    import httpx
    from openai import AsyncOpenAI

    client = AsyncOpenAI(
        api_key=args.together_api_key,
        base_url="https://api.together.xyz/v1",
        timeout=httpx.Timeout(args.timeout, connect=30.0),
    )

    semaphore = asyncio.Semaphore(args.concurrency)

    tasks = [
        _together_generate_one(client, p, args, semaphore)
        for p in problems
    ]

    results = []
    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc="Together API"):
        result = await coro
        save_result_incremental(result, out_dir)
        results.append(result)

    results.sort(key=lambda r: r["problem_id"])
    return results


def generate_with_together(problems: List[Dict], args: argparse.Namespace, out_dir: Path) -> List[Dict]:
    return asyncio.run(_together_generate_all(problems, args, out_dir))


def grade_results(results: List[Dict]) -> List[Dict]:
    correct = 0
    total = 0
    for r in results:
        task = r["task"]
        response = r["solution"]
        answer = r["answer"]
        total += 1

        if task == "gpqa":
            pred_letter, _, parse_error = extract_gpqa_answer_from_response(response)
            if not parse_error and pred_letter == answer:
                r["predicted_answer"] = pred_letter
                r["correct"] = True
                correct += 1
            else:
                r["predicted_answer"] = pred_letter
                r["correct"] = False

        elif task in ("supergpqa", "mmlupro"):
            valid_letters = r["extra"].get("valid_letters", OPTION_LETTERS[:4])
            pred_letter, _, parse_error = extract_supergpqa_answer_from_response(response, valid_letters)
            if not parse_error and pred_letter == answer:
                r["predicted_answer"] = pred_letter
                r["correct"] = True
                correct += 1
            else:
                r["predicted_answer"] = pred_letter
                r["correct"] = False

        else:
            predicted, parse_error = extract_answer_from_response(response)
            if predicted.endswith("."):
                predicted = predicted[:-1]
            if not parse_error and predicted and grade_answer(predicted, answer):
                r["predicted_answer"] = predicted
                r["correct"] = True
                correct += 1
            else:
                r["predicted_answer"] = predicted
                r["correct"] = False

    print(f"Grading: {correct}/{total} = {correct/total:.4f}" if total > 0 else "No results to grade.")
    return results


def _progress_path(out_dir: Path) -> Path:
    return out_dir / "progress.jsonl"


def _serialize_result(r: Dict) -> str:
    row = {
        "problem_id": r["problem_id"],
        "problem_text": r["problem_text"],
        "solution": r["solution"],
        "answer": r["answer"],
        "predicted_answer": r.get("predicted_answer", ""),
        "correct": r.get("correct"),
        "domain": r.get("domain", ""),
        "num_tokens": r["num_tokens"],
        "finish_reason": r["finish_reason"],
        "token_ids": base64.b64encode(msgpack.packb(r.get("token_ids", []))).decode(),
        "sampled_tokens": base64.b64encode(msgpack.packb(r.get("sampled_tokens", []))).decode(),
        "logprobs": base64.b64encode(msgpack.packb(r["logprobs"])).decode(),
        "model": r["model"],
        "messages": r["messages"],
        "task": r["task"],
        "prompt_type": r.get("prompt_type", ""),
        "extra": r.get("extra", {}),
    }
    return json.dumps(row)


def _deserialize_result(line: str) -> Dict:
    row = json.loads(line)
    row["token_ids"] = msgpack.unpackb(base64.b64decode(row["token_ids"]))
    row["sampled_tokens"] = msgpack.unpackb(base64.b64decode(row["sampled_tokens"]))
    row["logprobs"] = msgpack.unpackb(base64.b64decode(row["logprobs"]))
    return row


def load_completed_ids(out_dir: Path) -> Tuple[Set[int], List[Dict]]:
    ppath = _progress_path(out_dir)
    if not ppath.exists():
        return set(), []
    completed_ids: Set[int] = set()
    results: List[Dict] = []
    with ppath.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = _deserialize_result(line)
                completed_ids.add(r["problem_id"])
                results.append(r)
            except Exception as e:
                tqdm.write(f"  [WARN] Skipping corrupt progress line {line_no}: {e}")
    return completed_ids, results


def save_result_incremental(result: Dict, out_dir: Path) -> None:
    ppath = _progress_path(out_dir)
    line = _serialize_result(result) + "\n"
    with _progress_lock:
        with ppath.open("a", encoding="utf-8") as f:
            f.write(line)


_progress_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------
def save_trajectories_parquet(results: List[Dict], output_path: Path) -> None:
    rows = []
    for r in results:
        rows.append({
            "problem_id": r["problem_id"],
            "problem": r["problem_text"],
            "solution": r["solution"],
            "answer": r["answer"],
            "predicted_answer": r.get("predicted_answer", ""),
            "correct": r.get("correct"),
            "domain": r.get("domain", ""),
            "num_tokens": r["num_tokens"],
            "finish_reason": r["finish_reason"],
            "token_ids": msgpack.packb(r.get("token_ids", [])),
            "sampled_tokens": msgpack.packb(r.get("sampled_tokens", [])),
            "logprobs": msgpack.packb(r["logprobs"]),
            "model": r["model"],
            "prompt_messages": json.dumps(r["messages"]),
        })

    table = pa.Table.from_pylist(rows)
    pq.write_table(table, str(output_path), compression="snappy")
    print(f"Saved Parquet: {output_path} ({len(rows)} rows, {output_path.stat().st_size / 1024 / 1024:.1f} MB)")


def save_compat_jsonl(results: List[Dict], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8") as f:
        for r in results:
            row = {"Problem": r["problem_text"], "Solution": r["solution"]}
            if r.get("correct") is not None:
                row["Result"] = 1 if r["correct"] else 0
            line = json.dumps(row)
            f.write(line + "\n")
    print(f"Saved JSONL:   {output_path} ({len(results)} problems)")


TASKS = ["aime", "gpqa", "hmmt", "supergpqa", "mmlupro"]


def main(argv=None) -> None:
    args = parse_args(argv)
    seed_everything(args.seed)

    if "all" in args.task:
        tasks = TASKS
    else:
        tasks = args.task

    vllm_engine = None
    if args.backend == "vllm":
        vllm_engine = init_vllm(args)

    for task in tasks:
        print(f"\n{'=' * 60}")
        print(f"Task: {task}  |  Model: {args.model}  |  Backend: {args.backend}")
        print(f"{'=' * 60}\n")

        out_dir = Path(args.out_dir) / f"{task}_{args.model_short_name}"
        out_dir.mkdir(parents=True, exist_ok=True)

        problems = load_task_data(task, args.prompt_type, args.model)
        if args.debug:
            problems = problems[:args.debug]
            print(f"[DEBUG] Truncated to {len(problems)} problems")

        completed_ids, prev_results = load_completed_ids(out_dir)
        if args.force_finish:
            if not prev_results:
                print(f"[FORCE-FINISH] No progress.jsonl found in {out_dir}, skipping task.")
                continue
            print(f"[FORCE-FINISH] Using {len(prev_results)} completed results (skipping generation).")
            all_results = prev_results
        elif completed_ids:
            remaining = [p for p in problems if p["problem_id"] not in completed_ids]
            print(f"[RESUME] Found {len(completed_ids)} completed, {len(remaining)} remaining")
            if not remaining:
                print("[RESUME] All problems already completed, skipping generation.")
                all_results = prev_results
            else:
                problems = remaining
                all_results = prev_results
        else:
            all_results = []

        if not args.force_finish and problems:
            t0 = time.time()
            if args.backend == "vllm":
                new_results = generate_with_vllm(problems, args, out_dir, llm=vllm_engine)
            else:
                new_results = generate_with_together(problems, args, out_dir)
            elapsed = time.time() - t0
            print(f"Generation complete: {len(new_results)} new problems in {elapsed:.1f}s")
            all_results.extend(new_results)

        all_results.sort(key=lambda r: r["problem_id"])

        if args.grade:
            all_results = grade_results(all_results)

        save_trajectories_parquet(all_results, out_dir / "trajectories.parquet")
        save_compat_jsonl(all_results, out_dir / f"{task}_{args.model_short_name}.jsonl")

        summary = {
            "model": args.model,
            "model_short_name": args.model_short_name,
            "task": task,
            "backend": args.backend,
            "total": len(all_results),
            "max_new_tokens": args.max_new_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "seed": args.seed,
            "top_k_logprobs": args.top_k,
            "sampling_top_k": args.sampling_top_k,
        }
        if args.grade:
            correct = sum(1 for r in all_results if r.get("correct"))
            total = len(all_results)
            summary["correct"] = correct
            summary["accuracy"] = correct / total if total > 0 else 0.0
        with (out_dir / "results_summary.json").open("w") as f:
            json.dump(summary, f, indent=2)
        print(f"Total: {len(all_results)} problems saved.")
        if args.grade:
            print(f"Accuracy: {summary['correct']}/{summary['total']} = {summary['accuracy']:.4f}")

    if vllm_engine is not None:
        import torch
        del vllm_engine
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print("\nDone.")


if __name__ == "__main__":
    main()
