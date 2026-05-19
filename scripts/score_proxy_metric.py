"""
Compute next-token prediction (NTP) proxy metrics over reasoning trajectories.

For each problem in a proxy JSONL file, this script runs the evaluated model's
forward pass over (prompt + expert solution), then computes per-token metrics
(cross-entropy, top-k accuracy, entropy, rank, margin, etc.) restricted to the
solution portion. Aggregates per-problem and global summaries to
`<results-dir>/ntp_results/<run>/...` (or `<results-dir>/ntp_base_results/...`
when --revision is given), and writes `<data>_summary.json` and
`<data>_F_features.json` per run.

Example usage:
    python scripts/score_proxy_metric.py \\
        --expert-dir ./expert_outputs \\
        --base-model Qwen/Qwen3-1.7B \\
        --data aime \\
        --mode suffix
"""
from __future__ import annotations

import argparse
import datetime
import json
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    import msgpack
    import pyarrow.parquet as pq
    _HAS_PARQUET = True
except ImportError:
    _HAS_PARQUET = False

from prompts import get_prompt


THINK_TAG_PATTERN = re.compile(r"</?\s*think\s*>", flags=re.IGNORECASE)


DEFAULT_PREFIX_LENGTHS = [250, 500, 1000, 2000, 3000, 5000]
DEFAULT_SUFFIX_LENGTHS = [500, 1000, 3000]

BASE_WEIGHT_SCHEMES = ["prob", "surprise", "freq", "inv_freq",
                       "entropy", "inv_entropy", "gauss_nll", "uniform"]
EXPERT_WEIGHT_SCHEMES = ["expert_prob", "expert_surprise",
                         "expert_entropy", "expert_inv_entropy"]


def build_weight_schemes(has_expert: bool) -> List[str]:
    """Return the ordered weight-scheme names for this run."""
    schemes = list(BASE_WEIGHT_SCHEMES)
    if has_expert:
        schemes += EXPERT_WEIGHT_SCHEMES
    return schemes


def make_weighted_accum(top_k_values: List[int]) -> Dict[str, Any]:
    return {
        "sum_w_ce": 0.0,
        "sum_w": 0.0,
        "sum_w_correct": {k: 0.0 for k in top_k_values},
        "sum_w_entropy": 0.0,
        "sum_w_rank": 0.0,
        "sum_w_reciprocal_rank": 0.0,
        "sum_w_margin": 0.0,
        "sum_w_wrong_confidence": 0.0,
    }


# =============================================================================
# Argument Parsing
# =============================================================================

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute next-token prediction accuracy over reasoning trajectories."
    )
    parser.add_argument("--base-model", required=True, help="Hugging Face model ID or local path for the base model.")
    parser.add_argument("--data", default="lcbpro", help="Dataset name (used to select proxy JSONL and prompt type).")
    parser.add_argument(
        "--proxy-file",
        default=None,
        help="Optional explicit path to the proxy JSONL (overrides --proxy-dir/--data).",
    )
    parser.add_argument(
        "--proxy-dir",
        default=None,
        help="Subdirectory name inside --proxy-root containing proxy JSONL "
             "files (e.g., 'proxy_sets_gpqa'). Full path is constructed as "
             "<proxy-root>/<proxy-dir>/. Processes all files matching "
             "'<data>_<suffix>.jsonl' pattern.",
    )
    parser.add_argument(
        "--proxy-root",
        type=Path,
        default=Path("proxy_sets"),
        help="Parent directory containing proxy-set subdirectories "
             "(default: ./proxy_sets).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("proxy_results"),
        help="Directory to write per-run results into. Outputs go to "
             "<results-dir>/ntp_results/<run>/ (or "
             "<results-dir>/ntp_base_results/<base-model>/<revision>/<data>/ "
             "when --revision is set). Default: ./proxy_results.",
    )
    parser.add_argument(
        "--expert-dir",
        default=None,
        help="Path to expert_outputs/ directory. When provided, discovers "
             "{data}_{expert}/ subdirs containing trajectories.parquet with "
             "expert logprobs. Enables expert-derived weighting schemes. "
             "Overrides --proxy-dir/--proxy-file for solution text.",
    )
    parser.add_argument("--run-name", default="default", help="Name for this evaluation run (used in output folder naming).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument("--device", default=None, help="Torch device string (default: cuda if available).")
    parser.add_argument(
        "--precision",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Torch dtype to use when loading the model.",
    )
    parser.add_argument(
        "--prompt-type",
        choices=("lcbpro", "usaco", "aime", "gpqa"),
        default=None,
        help="Override prompt template (otherwise inferred from dataset name).",
    )
    parser.add_argument(
        "--revision",
        default=None,
        help="Git revision/branch for the base model (e.g., 'step_1000' for OLMo checkpoints). "
             "When specified, results are stored in ntp_base_results/<base-model>/<revision>/.",
    )
    parser.add_argument(
        "--max-problems",
        type=int,
        default=None,
        help="Maximum number of problems to evaluate (for testing). If None, evaluate all.",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=None,
        help="Maximum sequence length to process. Longer sequences will be truncated.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=8096,
        help="Token chunk size for per-position metric computation. "
             "Lower values use less GPU memory. (default: 8096)",
    )
    parser.add_argument(
        "--top-k-accuracy",
        type=int,
        nargs="+",
        default=[1, 2, 3, 5],
        help="Compute top-k accuracy for these k values (default: 1 2 3 5).",
    )
    parser.add_argument(
        "--mode",
        nargs="+",
        choices=("full", "prefix", "suffix", "answer"),
        default=["full"],
        help="Evaluation modes to run (default: full). "
             "full: entire reasoning+answer. "
             "prefix: first M tokens for each M in --truncation-lengths. "
             "suffix: last M tokens (with think-start re-prepended). "
             "answer: answer portion only (skip problems with <10 answer tokens).",
    )
    parser.add_argument(
        "--prefix-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Token lengths for prefix mode "
             f"(default: {' '.join(str(x) for x in DEFAULT_PREFIX_LENGTHS)}).",
    )
    parser.add_argument(
        "--suffix-lengths",
        type=int,
        nargs="+",
        default=None,
        help="Token lengths for suffix mode "
             f"(default: {' '.join(str(x) for x in DEFAULT_SUFFIX_LENGTHS)}).",
    )
    return parser.parse_args(argv)


# =============================================================================
# Utility Functions
# =============================================================================

def resolve_device(device_arg: Optional[str]) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def select_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "float32":
        return torch.float32
    if precision == "float16":
        return torch.float16
    if precision == "bfloat16":
        return torch.bfloat16
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.float32


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _is_ministral3_model(base_model: str) -> bool:
    base_lower = base_model.lower()
    return "ministral-3" in base_lower or "ministral3" in base_lower



def tokenize_messages_ministral3(
    tokenizer,
    messages: List[Dict[str, str]],
    continue_final_message: bool = False,
) -> torch.Tensor:
    tokenized = tokenizer.apply_chat_template(
        messages,
        return_tensors="pt",
        return_dict=True,
        continue_final_message=continue_final_message,
    )
    return tokenized["input_ids"]


def get_model_device(model, base_model: str) -> torch.device:
    if _is_ministral3_model(base_model):
        if hasattr(model, "language_model") and hasattr(model.language_model, "device"):
            return model.language_model.device
    if hasattr(model, "device"):
        return model.device
    return next(model.parameters()).device


def model_forward(model, input_ids: torch.Tensor, base_model: str):
    if _is_ministral3_model(base_model):
        outputs = model(input_ids=input_ids)
    else:
        outputs = model(input_ids)
    return outputs


def load_tokenizer(base_model: str, revision: Optional[str] = None):
    if _is_ministral3_model(base_model):
        from transformers import MistralCommonBackend
        tokenizer = MistralCommonBackend.from_pretrained(base_model)
        return tokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        base_model,
        trust_remote_code=True,
        revision=revision,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"
    return tokenizer


def load_model(
    base_model: str,
    dtype: torch.dtype,
    device: torch.device,
    revision: Optional[str] = None,
):
    if _is_ministral3_model(base_model):
        from transformers import Mistral3ForConditionalGeneration
        model_class = Mistral3ForConditionalGeneration
    else:
        model_class = AutoModelForCausalLM

    model = model_class.from_pretrained(
        base_model,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else {"": "cpu"},
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        revision=revision,
    )

    model.eval()
    return model


def get_model_max_seq_length(base_model: str, user_max_seq_length: Optional[int] = None) -> int:
    config_limit = None

    if _is_ministral3_model(base_model):
        try:
            from huggingface_hub import hf_hub_download
            params_path = hf_hub_download(base_model, "params.json")
            with open(params_path) as f:
                params = json.load(f)
            config_limit = params.get("max_position_embeddings")
        except Exception:
            pass
    else:
        try:
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained(base_model, trust_remote_code=True)
            config_limit = getattr(config, "max_position_embeddings", None)
        except Exception:
            pass

    if config_limit is not None and user_max_seq_length is not None:
        result = min(config_limit, user_max_seq_length)
    elif config_limit is not None:
        result = config_limit
    elif user_max_seq_length is not None:
        result = user_max_seq_length
    else:
        result = None

    if result is not None:
        print(f"Max sequence length: {result} tokens"
              + (f" (config: {config_limit}, user: {user_max_seq_length})"
                 if config_limit and user_max_seq_length else ""))
    return result


def determine_model_family(base_model: str) -> str:
    base_lower = base_model.lower()

    if "r1-distill" in base_lower:
        return "r1_distill"
    if "ministral" in base_lower:
        return "ministral"
    if "nemotron-cascade" in base_lower:
        return "nemotron"
    if "qwen3" in base_lower:
        return "qwen3"
    if "olmo" in base_lower:
        return "olmo"
    if "smollm" in base_lower:
        return "smollm"
    return "default"


def split_expert_solution(solution: str) -> Tuple[str, Optional[str]]:
    text = solution
    stripped = text.lstrip()
    if stripped.lower().startswith("<think>"):
        text = stripped[len("<think>"):]
        if text.startswith("\n"):
            text = text[1:]

    think_end = text.find("</think>")
    if think_end < 0:
        cleaned = THINK_TAG_PATTERN.sub("", text).strip()
        return cleaned, None

    thinking = text[:think_end].rstrip()
    answer = text[think_end + len("</think>"):].lstrip("\n")
    return thinking, answer


def build_solution_tokens(
    thinking: str,
    answer: Optional[str],
    model_family: str,
    tokenizer,
) -> List[int]:
    if model_family == "r1_distill":
        if answer is not None:
            full_text = thinking + "\n</think>\n\n" + answer
        else:
            full_text = thinking
        return tokenizer.encode(full_text, add_special_tokens=False)

    elif model_family == "ministral":
        THINK_TOKEN_ID = 34
        THINK_CLOSE_TOKEN_ID = 35
        thinking_ids = tokenizer.encode(thinking, add_special_tokens=False)
        if answer is not None:
            answer_ids = tokenizer.encode(answer, add_special_tokens=False)
            return [THINK_TOKEN_ID] + thinking_ids + [THINK_CLOSE_TOKEN_ID] + answer_ids
        else:
            return [THINK_TOKEN_ID] + thinking_ids

    elif model_family == "qwen3":
        if answer is not None:
            full_text = "<think>\n" + thinking + "\n</think>\n\n" + answer
        else:
            full_text = "<think>\n" + thinking
        return tokenizer.encode(full_text, add_special_tokens=False)

    elif model_family == "nemotron":
        if answer is not None:
            full_text = "<think>\n" + thinking + "\n</think>\n" + answer
        else:
            full_text = "<think>\n" + thinking
        return tokenizer.encode(full_text, add_special_tokens=False)

    elif model_family == "olmo":
        if answer is not None:
            full_text = thinking + "\n</think>\n\n" + answer
        else:
            full_text = thinking
        return tokenizer.encode(full_text, add_special_tokens=False)

    elif model_family == "smollm":
        THINK_TOKEN_ID = 128002
        THINK_CLOSE_TOKEN_ID = 128003
        thinking_ids = tokenizer.encode("\n" + thinking + "\n", add_special_tokens=False)
        if answer is not None:
            answer_ids = tokenizer.encode("\n\n" + answer, add_special_tokens=False)
            return [THINK_TOKEN_ID] + thinking_ids + [THINK_CLOSE_TOKEN_ID] + answer_ids
        else:
            return [THINK_TOKEN_ID] + thinking_ids

    else:
        if answer is not None:
            full_text = "<think>\n" + thinking + "\n</think>\n\n" + answer
        else:
            full_text = "<think>\n" + thinking
        return tokenizer.encode(full_text, add_special_tokens=False)


def get_think_prefix_tokens(model_family: str, tokenizer) -> List[int]:
    if model_family == "r1_distill":
        return []
    elif model_family == "ministral":
        return [34]  # [THINK] special token
    elif model_family == "qwen3":
        return tokenizer.encode("<think>\n", add_special_tokens=False)
    elif model_family == "nemotron":
        return tokenizer.encode("<think>\n", add_special_tokens=False)
    elif model_family == "olmo":
        return []
    elif model_family == "smollm":
        return [128002] + tokenizer.encode("\n", add_special_tokens=False)
    else:
        return tokenizer.encode("<think>\n", add_special_tokens=False)


def build_answer_only_tokens(
    answer: str,
    model_family: str,
    tokenizer,
) -> Optional[List[int]]:
    if answer is None:
        return None

    if model_family == "r1_distill":
        return tokenizer.encode(answer, add_special_tokens=False)
    elif model_family == "ministral":
        return [34] + tokenizer.encode(answer, add_special_tokens=False)
    elif model_family == "qwen3":
        return tokenizer.encode("<think>\n" + answer, add_special_tokens=False)
    elif model_family == "nemotron":
        return tokenizer.encode("<think>\n" + answer, add_special_tokens=False)
    elif model_family == "olmo":
        return tokenizer.encode(answer, add_special_tokens=False)
    elif model_family == "smollm":
        return [128002] + tokenizer.encode("\n" + answer, add_special_tokens=False)
    else:
        return tokenizer.encode("<think>\n" + answer, add_special_tokens=False)


def make_prefix_tokens(full_sol_ids: List[int], M: int) -> List[int]:
    if len(full_sol_ids) <= M:
        return full_sol_ids
    return full_sol_ids[:M]


def make_suffix_tokens(
    full_sol_ids: List[int],
    M: int,
    think_prefix_ids: List[int],
) -> List[int]:
    if len(full_sol_ids) <= M:
        return full_sol_ids
    return think_prefix_ids + full_sol_ids[-M:]


# =============================================================================
# Expert logprob loading and character-bridge weighting
# =============================================================================

def resolve_expert_paths(
    expert_dir: str, data: str,
) -> List[Tuple[Path, Path, str]]:
    base = Path(expert_dir)
    if not base.exists():
        raise FileNotFoundError(f"Expert directory not found: {base}")

    results = []
    prefix = f"{data}_"
    for subdir in sorted(base.iterdir()):
        if not subdir.is_dir() or not subdir.name.startswith(prefix):
            continue
        expert_name = subdir.name[len(prefix):]
        jsonl_files = [f for f in subdir.glob("*.jsonl") if f.name != "progress.jsonl"]
        parquet_file = subdir / "trajectories.parquet"
        if jsonl_files and parquet_file.exists():
            results.append((jsonl_files[0], parquet_file, expert_name))

    if not results:
        raise FileNotFoundError(
            f"No expert outputs found for dataset '{data}' in {base}"
        )
    return results


def load_expert_logprobs(parquet_path: Path) -> List[Dict[str, Any]]:
    if not _HAS_PARQUET:
        raise ImportError("pyarrow and msgpack required for --expert-dir. "
                          "Install with: pip install pyarrow msgpack")

    table = pq.read_table(parquet_path)
    rows = []
    for i in range(table.num_rows):
        row = {}
        raw_sampled = table.column("sampled_tokens")[i].as_py()
        raw_logprobs = table.column("logprobs")[i].as_py()
        row["sampled_tokens"] = msgpack.unpackb(raw_sampled) if isinstance(raw_sampled, bytes) else raw_sampled
        row["logprobs"] = msgpack.unpackb(raw_logprobs) if isinstance(raw_logprobs, bytes) else raw_logprobs
        row["solution"] = table.column("solution")[i].as_py()
        rows.append(row)
    return rows


def compute_expert_char_weights(
    sampled_tokens: List,
    logprobs: List,
) -> Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_tokens = len(sampled_tokens)

    token_strs = []
    token_probs = []
    for entry in sampled_tokens:
        if len(entry) == 3:
            token_strs.append(entry[1])
            token_probs.append(np.exp(entry[2]))
        else:
            token_strs.append(entry[0])
            token_probs.append(np.exp(entry[1]))

    token_entropies = []
    for pos_top_k in logprobs:
        if not pos_top_k:
            token_entropies.append(0.0)
            continue
        if len(pos_top_k[0]) == 3:
            lps = np.array([e[2] for e in pos_top_k])
        else:
            lps = np.array([e[1] for e in pos_top_k])
        probs = np.exp(lps)
        total = probs.sum()
        if total > 0:
            probs_norm = probs / total
            entropy = -np.sum(probs_norm * np.log(probs_norm + 1e-10))
            max_entropy = np.log(len(pos_top_k)) if len(pos_top_k) > 1 else 1.0
            token_entropies.append(entropy / max_entropy)
        else:
            token_entropies.append(0.0)

    expert_text = "".join(token_strs)
    n_chars = len(expert_text)
    char_prob = np.zeros(n_chars, dtype=np.float64)
    char_entropy = np.zeros(n_chars, dtype=np.float64)

    char_pos = 0
    for i in range(n_tokens):
        tok_len = len(token_strs[i])
        if tok_len > 0:
            char_prob[char_pos:char_pos + tok_len] = token_probs[i]
            char_entropy[char_pos:char_pos + tok_len] = token_entropies[i]
        char_pos += tok_len

    char_surprise = 1.0 - char_prob
    char_inv_entropy = 1.0 - char_entropy

    return expert_text, char_prob, char_surprise, char_entropy, char_inv_entropy


def map_expert_weights_to_model_tokens(
    expert_text: str,
    char_prob: np.ndarray,
    char_surprise: np.ndarray,
    char_entropy: np.ndarray,
    char_inv_entropy: np.ndarray,
    solution_text: str,
    model_token_ids: List[int],
    tokenizer,
) -> Optional[Dict[str, torch.Tensor]]:

    num_model_tokens = len(model_token_ids)

    expert_stripped = expert_text.lstrip()
    lstrip_removed = len(expert_text) - len(expert_stripped)
    if expert_stripped.lower().startswith("<think>"):
        tag_len = len("<think>")
        skip = lstrip_removed + tag_len
        if skip < len(expert_text) and expert_text[skip] == "\n":
            skip += 1
        expert_text = expert_text[skip:]
        char_prob = char_prob[skip:]
        char_surprise = char_surprise[skip:]
        char_entropy = char_entropy[skip:]
        char_inv_entropy = char_inv_entropy[skip:]

    model_token_strs = []
    for tid in model_token_ids:
        model_token_strs.append(tokenizer.decode([tid], skip_special_tokens=False))

    model_text = "".join(model_token_strs)

    search_str = expert_text[:min(50, len(expert_text))]
    model_offset = model_text.find(search_str)
    if model_offset < 0:
        # Try shorter match
        search_str = expert_text[:min(20, len(expert_text))]
        model_offset = model_text.find(search_str)

    if model_offset < 0:
        return None  # alignment failed

    expert_offset = 0  # expert text starts at the thinking body

    weight_names = ["expert_prob", "expert_surprise", "expert_entropy", "expert_inv_entropy"]
    char_arrays = [char_prob, char_surprise, char_entropy, char_inv_entropy]
    result_weights = {name: np.ones(num_model_tokens, dtype=np.float64) for name in weight_names}

    model_char_pos = 0
    for tok_idx in range(num_model_tokens):
        tok_str = model_token_strs[tok_idx]
        tok_len = len(tok_str)
        if tok_len == 0:
            model_char_pos += tok_len
            continue

        expert_start = model_char_pos - model_offset + expert_offset
        expert_end = expert_start + tok_len

        if expert_start >= 0 and expert_end <= len(expert_text):
            for w_idx, name in enumerate(weight_names):
                arr = char_arrays[w_idx]
                result_weights[name][tok_idx] = arr[expert_start:expert_end].mean()

        model_char_pos += tok_len

    device = torch.device("cpu")
    return {
        name: torch.tensor(result_weights[name], dtype=torch.float32, device=device)
        for name in weight_names
    }


def resolve_proxy_paths(args: argparse.Namespace) -> List[Tuple[Path, Optional[str]]]:

    if args.proxy_file:
        path = Path(args.proxy_file)
        if not path.exists():
            raise FileNotFoundError(f"Proxy file not found: {path}")
        prefix = f"{args.data}_"
        stem = path.stem
        suffix = stem[len(prefix):] if stem.startswith(prefix) else stem
        return [(path, suffix)]

    if args.proxy_dir is None:
        raise ValueError("Must specify either --proxy-file or --proxy-dir")

    proxy_dir = args.proxy_root / args.proxy_dir
    if not proxy_dir.exists():
        raise FileNotFoundError(f"Proxy directory not found: {proxy_dir}")

    pattern = f"{args.data}_*.jsonl"
    matching_files = sorted(proxy_dir.glob(pattern))

    if not matching_files:
        raise FileNotFoundError(
            f"No proxy files found matching '{pattern}' in {proxy_dir}"
        )

    results = []
    prefix = f"{args.data}_"
    for path in matching_files:
        stem = path.stem
        if stem.startswith(prefix):
            suffix = stem[len(prefix):]
            results.append((path, suffix))

    if not results:
        raise FileNotFoundError(
            f"No proxy files found matching '{pattern}' in {proxy_dir}"
        )

    return results


def infer_prompt_type(dataset_name: str) -> Optional[str]:
    lower_name = dataset_name.lower()
    for prefix in ("math500", "lcbpro", "usaco", "aime", "gpqa", "gsm", "multi_digit"):
        if lower_name.startswith(prefix):
            return prefix
    if lower_name.startswith("multi"):
        return "multi_digit"
    PROMPT_ALIASES = {
        "hmmt": "aime",
        "imo": "aime",
        "supergpqa": "gpqa",
        "mmlupro": "gpqa",
    }
    for alias, prompt in PROMPT_ALIASES.items():
        if lower_name.startswith(alias):
            return prompt
    return None


def ensure_output_directory(args: argparse.Namespace, suffix: Optional[str] = None) -> Path:

    if args.revision is not None:
        base_model_dir_name = args.base_model.replace("/", "_").replace("-", "_")
        base_dir = args.results_dir / "ntp_base_results"
        out_dir = base_dir / base_model_dir_name / args.revision / args.data

        if suffix is not None:
            out_dir = out_dir / suffix

        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir

    model_short_name = args.base_model.replace("/", "_").replace("-", "_")

    if args.run_name != "default":
        run_dir_name = args.run_name
    else:
        run_dir_name = f"{model_short_name}_{args.data}"

    base_dir = args.results_dir / "ntp_results"
    out_dir = base_dir / run_dir_name

    if suffix is not None:
        out_dir = out_dir / suffix

    out_dir.mkdir(parents=True, exist_ok=True)

    return out_dir


def save_json(data: Any, path: Path) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def compute_token_frequencies(
    tokenizer,
    proxy_path: Path,
    model_family: str,
    max_problems: Optional[int] = None,
) -> Dict[int, float]:
    
    from collections import Counter

    token_counter: Counter = Counter()

    with proxy_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if max_problems is not None and idx >= max_problems:
                break
            if not line.strip():
                continue

            example = json.loads(line)
            solution = example.get("Solution", "")
            thinking, answer = split_expert_solution(solution)
            sol_ids = build_solution_tokens(thinking, answer, model_family, tokenizer)

            if isinstance(sol_ids, torch.Tensor):
                sol_ids = sol_ids.squeeze().tolist()
            if isinstance(sol_ids, int):
                sol_ids = [sol_ids]

            token_counter.update(sol_ids)

    if not token_counter:
        return {}

    max_count = max(token_counter.values())
    return {tok_id: count / max_count for tok_id, count in token_counter.items()}


# =============================================================================
# Core NTP Accuracy Computation
# =============================================================================

CORE_METRIC_SIGNS = {
    "ce_loss": -1,
    "top_1_correct": +1,
    "top_2_correct": +1,
    "top_3_correct": +1,
    "top_5_correct": +1,
    "entropy": -1,
    "rank": -1,
    "reciprocal_rank": +1,
    "margin": -1,
    "wrong_confidence": -1,
}

def _compute_metrics_from_slices(
    ce_loss_slice: torch.Tensor,
    per_position_correct: Dict[int, List[bool]],
    weight_schemes: Dict[str, torch.Tensor],
    entropy_slice: torch.Tensor,
    rank_slice: torch.Tensor,
    reciprocal_rank_slice: torch.Tensor,
    margin_slice: torch.Tensor,
    wrong_confidence_slice: torch.Tensor,
    num_characters: int,
    top_k_values: List[int],
) -> Dict[str, Any]:

    n = ce_loss_slice.shape[0]
    total_ce = ce_loss_slice.sum().item()
    avg_ce = total_ce / n if n > 0 else 0.0
    bpc = total_ce / (num_characters * np.log(2)) if num_characters > 0 else 0.0

    top_k_accuracy: Dict[int, float] = {}
    for k in top_k_values:
        correct_list = per_position_correct[k]
        top_k_accuracy[k] = float(np.mean(correct_list)) if n > 0 else 0.0

    avg_entropy = entropy_slice.mean().item() if n > 0 else 0.0
    avg_rank = rank_slice.float().mean().item() if n > 0 else 0.0
    avg_reciprocal_rank = reciprocal_rank_slice.mean().item() if n > 0 else 0.0
    avg_margin = margin_slice.mean().item() if n > 0 else 0.0
    avg_wrong_confidence = wrong_confidence_slice.mean().item() if n > 0 else 0.0

    weighted: Dict[str, Dict[str, Any]] = {}
    for scheme_name, weights_tensor in weight_schemes.items():
        w = weights_tensor.detach()
        w_sum = w.sum().item()

        scheme_results: Dict[str, Any] = {}

        if w_sum > 0:
            scheme_results["avg_ce_loss_nats"] = (w * ce_loss_slice).sum().item() / w_sum
        else:
            scheme_results["avg_ce_loss_nats"] = 0.0

        if num_characters > 0 and w_sum > 0:
            scheme_results["bpc"] = (w * ce_loss_slice).sum().item() / (num_characters * np.log(2))
        else:
            scheme_results["bpc"] = 0.0

        scheme_results["top_k_accuracy"] = {}
        for k in top_k_values:
            correct_tensor = torch.tensor(
                per_position_correct[k],
                dtype=weights_tensor.dtype,
                device=weights_tensor.device,
            )
            if w_sum > 0:
                scheme_results["top_k_accuracy"][k] = (w * correct_tensor).sum().item() / w_sum
            else:
                scheme_results["top_k_accuracy"][k] = 0.0

        if w_sum > 0:
            scheme_results["avg_entropy"] = (w * entropy_slice).sum().item() / w_sum
            scheme_results["avg_rank"] = (w * rank_slice.float()).sum().item() / w_sum
            scheme_results["avg_reciprocal_rank"] = (w * reciprocal_rank_slice).sum().item() / w_sum
            scheme_results["avg_margin"] = (w * margin_slice).sum().item() / w_sum
            scheme_results["avg_wrong_confidence"] = (w * wrong_confidence_slice).sum().item() / w_sum
        else:
            scheme_results["avg_entropy"] = 0.0
            scheme_results["avg_rank"] = 0.0
            scheme_results["avg_reciprocal_rank"] = 0.0
            scheme_results["avg_margin"] = 0.0
            scheme_results["avg_wrong_confidence"] = 0.0

        scheme_results["total_weight"] = w_sum
        weighted[scheme_name] = scheme_results

    return {
        "num_predictions": n,
        "total_ce_loss_nats": total_ce,
        "num_characters": num_characters,
        "bpc": bpc,
        "avg_ce_loss_nats": avg_ce,
        "top_k_accuracy": top_k_accuracy,
        "avg_entropy": avg_entropy,
        "avg_rank": avg_rank,
        "avg_reciprocal_rank": avg_reciprocal_rank,
        "avg_margin": avg_margin,
        "avg_wrong_confidence": avg_wrong_confidence,
        "weighted": weighted,
    }


def compute_ntp_accuracy_for_sequence(
    model,
    tokenizer,
    input_ids: torch.Tensor,
    top_k_values: List[int],
    prompt_len: int,
    base_model: str,
    token_freq_table: Optional[Dict[int, float]] = None,
    expert_weights: Optional[Dict[str, torch.Tensor]] = None,
    chunk_size: int = 8096,
    return_raw_arrays: bool = False,
) -> Dict[str, Any]:
    
    seq_len = input_ids.shape[1]
    solution_len = seq_len - prompt_len

    if solution_len < 1:
        empty_weighted = {}
        for scheme_name in ("prob", "surprise", "freq", "inv_freq",
                            "entropy", "inv_entropy", "gauss_nll"):
            empty_weighted[scheme_name] = {
                "avg_ce_loss_nats": 0.0,
                "bpc": 0.0,
                "top_k_accuracy": {k: 0.0 for k in top_k_values},
                "avg_entropy": 0.0,
                "avg_rank": 0.0,
                "avg_reciprocal_rank": 0.0,
                "avg_margin": 0.0,
                "avg_wrong_confidence": 0.0,
                "total_weight": 0.0,
            }
        return {
            "seq_len": seq_len,
            "prompt_len": prompt_len,
            "solution_len": solution_len,
            "num_predictions": 0,
            "top_k_accuracy": {k: 0.0 for k in top_k_values},
            "per_position_correct": {},
            "total_ce_loss_nats": 0.0,
            "num_characters": 0,
            "bpc": 0.0,
            "avg_entropy": 0.0,
            "avg_rank": 0.0,
            "avg_reciprocal_rank": 0.0,
            "avg_margin": 0.0,
            "avg_wrong_confidence": 0.0,
            "per_position_entropy": [],
            "per_position_rank": [],
            "per_position_reciprocal_rank": [],
            "per_position_margin": [],
            "per_position_wrong_confidence": [],
            "weighted": empty_weighted,
        }

    # Run forward pass on GPU, then immediately offload logits to CPU to free GPU memory
    with torch.no_grad():
        outputs = model_forward(model, input_ids, base_model)
        logits = outputs.logits.cpu()  # (1, seq_len, vocab_size) → CPU
        del outputs
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Edge case: if prompt_len is 0, we predict all tokens from position 1
    start_logit_idx = max(0, prompt_len - 1)

    prediction_logits = logits[0, start_logit_idx:-1, :]
    del logits
    target_tokens = input_ids[0, start_logit_idx + 1:].cpu()

    num_predictions = prediction_logits.shape[0]

    target_text = tokenizer.decode(target_tokens.tolist(), skip_special_tokens=False)
    num_characters = len(target_text)

    CHUNK_SIZE = chunk_size
    gpu_device = get_model_device(model, base_model)

    per_position_correct_full: Dict[int, List[bool]] = {k: [] for k in top_k_values}
    max_k = max(top_k_values)

    ce_loss_list = []
    target_probs_list = []
    entropy_norm_list = []
    rank_list = []
    top1_probs_list = []

    for chunk_start in range(0, num_predictions, CHUNK_SIZE):
        chunk_end = min(chunk_start + CHUNK_SIZE, num_predictions)
        logits_chunk = prediction_logits[chunk_start:chunk_end].to(gpu_device)
        targets_chunk = target_tokens[chunk_start:chunk_end].to(gpu_device)

        ce_chunk = torch.nn.functional.cross_entropy(
            logits_chunk, targets_chunk, reduction='none'
        )
        ce_loss_list.append(ce_chunk.cpu())

        top_k_preds = torch.topk(logits_chunk, k=max_k, dim=-1).indices
        for k in top_k_values:
            correct = (top_k_preds[:, :k] == targets_chunk.unsqueeze(1)).any(dim=1)
            per_position_correct_full[k].extend(correct.cpu().tolist())

        log_probs_chunk = torch.nn.functional.log_softmax(logits_chunk, dim=-1)
        tgt_log_probs = log_probs_chunk.gather(1, targets_chunk.unsqueeze(1)).squeeze(1)
        target_probs_list.append(tgt_log_probs.exp().cpu())

        probs_chunk = log_probs_chunk.exp()
        ent = -(probs_chunk * log_probs_chunk).sum(dim=-1)
        ent = torch.nan_to_num(ent, nan=0.0)
        vocab_size = logits_chunk.shape[-1]
        log_vocab_size = np.log(vocab_size) if vocab_size > 1 else 1.0
        entropy_norm_list.append((ent / log_vocab_size).cpu())

        top1_probs_list.append(probs_chunk.max(dim=-1).values.cpu())

        del log_probs_chunk, probs_chunk

        gt_logits = logits_chunk.gather(1, targets_chunk.unsqueeze(1))
        rank_chunk = (logits_chunk > gt_logits).sum(dim=-1) + 1
        rank_list.append(rank_chunk.cpu())

        del logits_chunk, gt_logits, targets_chunk
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    ce_loss_per_token = torch.cat(ce_loss_list)
    target_probs = torch.cat(target_probs_list)
    entropy_norm = torch.cat(entropy_norm_list)
    rank_per_token = torch.cat(rank_list)
    top1_probs = torch.cat(top1_probs_list)

    del prediction_logits

    prob_weights = target_probs
    surprise_weights = 1.0 - target_probs

    entropy_weights = entropy_norm
    inv_entropy_weights = 1.0 - entropy_norm

    if token_freq_table:
        target_ids_list = target_tokens.tolist()
        freq_values = torch.tensor(
            [token_freq_table.get(tid, 0.0) for tid in target_ids_list],
            dtype=ce_loss_per_token.dtype,
        )
    else:
        freq_values = torch.zeros(num_predictions, dtype=ce_loss_per_token.dtype)

    freq_weights = freq_values
    inv_freq_weights = 1.0 - freq_values

    margin_per_token = top1_probs - target_probs
    reciprocal_rank_per_token = 1.0 / rank_per_token.float()

    is_wrong = (rank_per_token > 1)
    wrong_confidence_per_token = torch.where(is_wrong, top1_probs, torch.zeros_like(top1_probs))

    nll_mean = ce_loss_per_token.mean()
    nll_std = ce_loss_per_token.std()
    if nll_std > 0:
        gauss_nll_weights = torch.exp(
            -((ce_loss_per_token - nll_mean) ** 2) / (2 * nll_std ** 2)
        )
    else:
        gauss_nll_weights = torch.ones_like(ce_loss_per_token)

    weight_schemes = {
        "prob": prob_weights,
        "surprise": surprise_weights,
        "freq": freq_weights,
        "inv_freq": inv_freq_weights,
        "entropy": entropy_weights,
        "inv_entropy": inv_entropy_weights,
        "gauss_nll": gauss_nll_weights,
        "uniform": torch.ones_like(ce_loss_per_token),
    }

    if expert_weights is not None:
        for ew_name, ew_tensor in expert_weights.items():
            ew = ew_tensor.to(dtype=ce_loss_per_token.dtype,
                              device=ce_loss_per_token.device)
            if ew.shape[0] >= num_predictions:
                weight_schemes[ew_name] = ew[:num_predictions]
            else:
                padded = torch.ones(num_predictions, dtype=ew.dtype, device=ew.device)
                padded[:ew.shape[0]] = ew
                weight_schemes[ew_name] = padded

    full_metrics = _compute_metrics_from_slices(
        ce_loss_slice=ce_loss_per_token,
        per_position_correct=per_position_correct_full,
        weight_schemes=weight_schemes,
        entropy_slice=entropy_norm,
        rank_slice=rank_per_token,
        reciprocal_rank_slice=reciprocal_rank_per_token,
        margin_slice=margin_per_token,
        wrong_confidence_slice=wrong_confidence_per_token,
        num_characters=num_characters,
        top_k_values=top_k_values,
    )

    results = {
        "seq_len": seq_len,
        "prompt_len": prompt_len,
        "solution_len": solution_len,
        "num_predictions": full_metrics["num_predictions"],
        "top_k_accuracy": full_metrics["top_k_accuracy"],
        "per_position_correct": per_position_correct_full,
        "per_position_ce_loss": ce_loss_per_token.cpu().tolist(),
        "total_ce_loss_nats": full_metrics["total_ce_loss_nats"],
        "num_characters": full_metrics["num_characters"],
        "bpc": full_metrics["bpc"],
        "avg_entropy": full_metrics["avg_entropy"],
        "avg_rank": full_metrics["avg_rank"],
        "avg_reciprocal_rank": full_metrics["avg_reciprocal_rank"],
        "avg_margin": full_metrics["avg_margin"],
        "avg_wrong_confidence": full_metrics["avg_wrong_confidence"],
        "per_position_entropy": entropy_norm.cpu().tolist(),
        "per_position_rank": rank_per_token.cpu().tolist(),
        "per_position_reciprocal_rank": reciprocal_rank_per_token.cpu().tolist(),
        "per_position_margin": margin_per_token.cpu().tolist(),
        "per_position_wrong_confidence": wrong_confidence_per_token.cpu().tolist(),
        "weighted": full_metrics["weighted"],
        "per_position_weights": {
            name: tensor.cpu().tolist() for name, tensor in weight_schemes.items()
        },
    }

    core_metric_tensors = {
        "ce_loss": ce_loss_per_token,
        "entropy": entropy_norm,
        "rank": rank_per_token.float(),
        "reciprocal_rank": reciprocal_rank_per_token,
        "margin": margin_per_token,
        "wrong_confidence": wrong_confidence_per_token,
    }
    for k in top_k_values:
        core_metric_tensors[f"top_{k}_correct"] = torch.tensor(
            per_position_correct_full[k],
            dtype=ce_loss_per_token.dtype,
            device=ce_loss_per_token.device,
        )

    F_features: Dict[str, Dict[str, float]] = {}
    for metric_name, metric_tensor in core_metric_tensors.items():
        sign = CORE_METRIC_SIGNS[metric_name]
        signed_metric = sign * metric_tensor
        F_features[metric_name] = {}
        for weight_name, weight_tensor in weight_schemes.items():
            w = weight_tensor.detach()
            w_sum = w.sum().item()
            if w_sum > 0:
                F_features[metric_name][weight_name] = (w * signed_metric).sum().item() / w_sum
            else:
                F_features[metric_name][weight_name] = 0.0

    results["F_features"] = F_features

    if return_raw_arrays:
        results["_raw_arrays"] = {
            "ce_loss_per_token": ce_loss_per_token,
            "entropy_norm": entropy_norm,
            "rank_per_token": rank_per_token,
            "reciprocal_rank_per_token": reciprocal_rank_per_token,
            "margin_per_token": margin_per_token,
            "wrong_confidence_per_token": wrong_confidence_per_token,
            "target_probs": target_probs,
            "top1_probs": top1_probs,
            "per_position_correct_full": per_position_correct_full,
            "target_tokens": target_tokens,
        }

    return results


def _compute_prefix_results_from_arrays(
    raw_arrays: Dict[str, Any],
    tokenizer,
    token_freq_table: Optional[Dict[int, float]],
    expert_weights: Optional[Dict[str, torch.Tensor]],
    top_k_values: List[int],
    prefix_len: int,
    prompt_len: int,
) -> Dict[str, Any]:
    
    ce_loss_full = raw_arrays["ce_loss_per_token"]
    entropy_norm_full = raw_arrays["entropy_norm"]
    rank_full = raw_arrays["rank_per_token"]
    rr_full = raw_arrays["reciprocal_rank_per_token"]
    margin_full = raw_arrays["margin_per_token"]
    wc_full = raw_arrays["wrong_confidence_per_token"]
    target_probs_full = raw_arrays["target_probs"]
    top1_probs_full = raw_arrays["top1_probs"]
    ppc_full = raw_arrays["per_position_correct_full"]
    target_tokens_full = raw_arrays["target_tokens"]

    num_full = ce_loss_full.shape[0]
    n = min(prefix_len, num_full)

    if n < 1:
        empty_weighted = {}
        for scheme_name in ("prob", "surprise", "freq", "inv_freq",
                            "entropy", "inv_entropy", "gauss_nll", "uniform"):
            empty_weighted[scheme_name] = {
                "avg_ce_loss_nats": 0.0, "bpc": 0.0,
                "top_k_accuracy": {k: 0.0 for k in top_k_values},
                "avg_entropy": 0.0, "avg_rank": 0.0,
                "avg_reciprocal_rank": 0.0, "avg_margin": 0.0,
                "avg_wrong_confidence": 0.0, "total_weight": 0.0,
            }
        return {
            "seq_len": prompt_len + n, "prompt_len": prompt_len,
            "solution_len": n, "num_predictions": 0,
            "top_k_accuracy": {k: 0.0 for k in top_k_values},
            "per_position_correct": {k: [] for k in top_k_values},
            "per_position_ce_loss": [],
            "total_ce_loss_nats": 0.0, "num_characters": 0,
            "bpc": 0.0, "avg_entropy": 0.0, "avg_rank": 0.0,
            "avg_reciprocal_rank": 0.0, "avg_margin": 0.0,
            "avg_wrong_confidence": 0.0,
            "per_position_entropy": [], "per_position_rank": [],
            "per_position_reciprocal_rank": [],
            "per_position_margin": [], "per_position_wrong_confidence": [],
            "weighted": empty_weighted, "F_features": {},
        }

    ce_loss = ce_loss_full[:n]
    entropy_norm_s = entropy_norm_full[:n]
    rank_s = rank_full[:n]
    rr_s = rr_full[:n]
    margin_s = margin_full[:n]
    wc_s = wc_full[:n]
    target_probs_s = target_probs_full[:n]
    top1_probs_s = top1_probs_full[:n]
    target_tokens_s = target_tokens_full[:n]
    ppc_s: Dict[int, List[bool]] = {k: ppc_full[k][:n] for k in top_k_values}

    target_text = tokenizer.decode(target_tokens_s.tolist(), skip_special_tokens=False)
    num_characters = len(target_text)

    prob_weights = target_probs_s
    surprise_weights = 1.0 - target_probs_s
    entropy_weights = entropy_norm_s
    inv_entropy_weights = 1.0 - entropy_norm_s

    if token_freq_table:
        freq_values = torch.tensor(
            [token_freq_table.get(tid, 0.0) for tid in target_tokens_s.tolist()],
            dtype=ce_loss.dtype,
        )
    else:
        freq_values = torch.zeros(n, dtype=ce_loss.dtype)
    freq_weights = freq_values
    inv_freq_weights = 1.0 - freq_values

    nll_mean = ce_loss.mean()
    nll_std = ce_loss.std()
    if nll_std > 0:
        gauss_nll_weights = torch.exp(
            -((ce_loss - nll_mean) ** 2) / (2 * nll_std ** 2)
        )
    else:
        gauss_nll_weights = torch.ones_like(ce_loss)

    weight_schemes: Dict[str, torch.Tensor] = {
        "prob": prob_weights,
        "surprise": surprise_weights,
        "freq": freq_weights,
        "inv_freq": inv_freq_weights,
        "entropy": entropy_weights,
        "inv_entropy": inv_entropy_weights,
        "gauss_nll": gauss_nll_weights,
        "uniform": torch.ones_like(ce_loss),
    }

    if expert_weights is not None:
        for ew_name, ew_tensor in expert_weights.items():
            ew = ew_tensor.to(dtype=ce_loss.dtype, device=ce_loss.device)
            if ew.shape[0] >= n:
                weight_schemes[ew_name] = ew[:n]
            else:
                padded = torch.ones(n, dtype=ew.dtype, device=ew.device)
                padded[:ew.shape[0]] = ew
                weight_schemes[ew_name] = padded

    prefix_metrics = _compute_metrics_from_slices(
        ce_loss_slice=ce_loss,
        per_position_correct=ppc_s,
        weight_schemes=weight_schemes,
        entropy_slice=entropy_norm_s,
        rank_slice=rank_s,
        reciprocal_rank_slice=rr_s,
        margin_slice=margin_s,
        wrong_confidence_slice=wc_s,
        num_characters=num_characters,
        top_k_values=top_k_values,
    )

    results: Dict[str, Any] = {
        "seq_len": prompt_len + n,
        "prompt_len": prompt_len,
        "solution_len": n,
        "num_predictions": prefix_metrics["num_predictions"],
        "top_k_accuracy": prefix_metrics["top_k_accuracy"],
        "per_position_correct": ppc_s,
        "per_position_ce_loss": ce_loss.cpu().tolist(),
        "total_ce_loss_nats": prefix_metrics["total_ce_loss_nats"],
        "num_characters": prefix_metrics["num_characters"],
        "bpc": prefix_metrics["bpc"],
        "avg_entropy": prefix_metrics["avg_entropy"],
        "avg_rank": prefix_metrics["avg_rank"],
        "avg_reciprocal_rank": prefix_metrics["avg_reciprocal_rank"],
        "avg_margin": prefix_metrics["avg_margin"],
        "avg_wrong_confidence": prefix_metrics["avg_wrong_confidence"],
        "per_position_entropy": entropy_norm_s.cpu().tolist(),
        "per_position_rank": rank_s.cpu().tolist(),
        "per_position_reciprocal_rank": rr_s.cpu().tolist(),
        "per_position_margin": margin_s.cpu().tolist(),
        "per_position_wrong_confidence": wc_s.cpu().tolist(),
        "weighted": prefix_metrics["weighted"],
        "per_position_weights": {
            name: tensor.cpu().tolist() for name, tensor in weight_schemes.items()
        },
    }

    core_metric_tensors = {
        "ce_loss": ce_loss,
        "entropy": entropy_norm_s,
        "rank": rank_s.float(),
        "reciprocal_rank": rr_s,
        "margin": margin_s,
        "wrong_confidence": wc_s,
    }
    for k in top_k_values:
        core_metric_tensors[f"top_{k}_correct"] = torch.tensor(
            ppc_s[k], dtype=ce_loss.dtype, device=ce_loss.device,
        )

    F_features: Dict[str, Dict[str, float]] = {}
    for metric_name, metric_tensor in core_metric_tensors.items():
        sign = CORE_METRIC_SIGNS[metric_name]
        signed_metric = sign * metric_tensor
        F_features[metric_name] = {}
        for weight_name, weight_tensor in weight_schemes.items():
            w = weight_tensor.detach()
            w_sum = w.sum().item()
            if w_sum > 0:
                F_features[metric_name][weight_name] = (w * signed_metric).sum().item() / w_sum
            else:
                F_features[metric_name][weight_name] = 0.0

    results["F_features"] = F_features
    return results


def evaluate_ntp_accuracy(
    model: AutoModelForCausalLM,
    tokenizer: AutoTokenizer,
    args: argparse.Namespace,
    out_dir: Path,
    proxy_path: Path,
    expert_logprob_data: Optional[List[Dict[str, Any]]] = None,
    token_transform=None,
    correct_only: bool = False,
) -> None:
    
    prompt_type = args.prompt_type or infer_prompt_type(args.data) or args.data
    model_family = determine_model_family(args.base_model)

    if model_family == "ministral":
        mistral_type = prompt_type + "_mistral"
        test_sys, _ = get_prompt(mistral_type, "test")
        if test_sys:
            prompt_type = mistral_type
        else:
            print(f"Warning: no '{mistral_type}' prompt variant, using '{prompt_type}'")

    top_k_values = args.top_k_accuracy

    print("Pre-computing token frequencies across all solutions...")
    token_freq_table = compute_token_frequencies(
        tokenizer, proxy_path, model_family,
        max_problems=args.max_problems,
    )
    print(f"Token frequency table: {len(token_freq_table)} unique tokens")

    log_data: Dict[str, Any] = {
        "metadata": {
            "proxy_file": str(proxy_path),
            "base_model": args.base_model,
            "revision": args.revision,
            "model_family": model_family,
            "top_k_values": top_k_values,
            "max_seq_length": args.max_seq_length,
            "seed": args.seed,
            "timestamp": datetime.datetime.now().isoformat(),
        },
        "problems": [],
    }

    global_top_k_correct: Dict[int, List[bool]] = {k: [] for k in top_k_values}
    total_processing_time = 0.0
    total_ce_loss_nats = 0.0
    total_characters = 0
    total_predictions = 0
    f_features_list: List[Dict[str, Any]] = []

    weight_schemes = build_weight_schemes(expert_logprob_data is not None)
    weighted_global: Dict[str, Dict[str, Any]] = {
        scheme: make_weighted_accum(top_k_values) for scheme in weight_schemes
    }

    total_entropy_sum = 0.0
    total_rank_sum = 0.0
    total_reciprocal_rank_sum = 0.0
    total_margin_sum = 0.0
    total_wrong_confidence_sum = 0.0

    progress_path = out_dir / f"{args.data}_progress.jsonl"
    completed_idxs: set = set()

    if progress_path.exists():
        print(f"Found progress file: {progress_path}")
        with progress_path.open("r", encoding="utf-8") as pf:
            for pline in pf:
                pline = pline.strip()
                if not pline:
                    continue
                try:
                    entry = json.loads(pline)
                except json.JSONDecodeError:
                    break

                pe = entry["problem_entry"]
                completed_idxs.add(pe["problem_idx"])
                log_data["problems"].append(pe)
                if "f_features" in entry and entry["f_features"] is not None:
                    f_features_list.append(entry["f_features"])

                n = pe["num_predictions"]
                total_predictions += n
                total_characters += pe["num_characters"]
                total_ce_loss_nats += pe["total_ce_loss_nats"]
                total_processing_time += pe.get("processing_time_sec", 0.0)
                total_entropy_sum += pe["avg_entropy"] * n if n > 0 else 0.0
                total_rank_sum += pe["avg_rank"] * n if n > 0 else 0.0
                total_reciprocal_rank_sum += pe["avg_reciprocal_rank"] * n if n > 0 else 0.0
                total_margin_sum += pe["avg_margin"] * n if n > 0 else 0.0
                total_wrong_confidence_sum += pe["avg_wrong_confidence"] * n if n > 0 else 0.0

                for k in top_k_values:
                    count = pe["top_k_accuracy"].get(str(k), pe["top_k_accuracy"].get(k, 0.0))
                    correct_count = int(round(count * n))
                    global_top_k_correct[k].extend([True] * correct_count + [False] * (n - correct_count))

                for scheme in weight_schemes:
                    key_tw = f"weighted_{scheme}_total_weight"
                    key_ce = f"weighted_{scheme}_avg_ce_loss_nats"
                    if key_ce not in pe:
                        continue
                    w_sum = pe.get(key_tw, float(n))
                    wg = weighted_global[scheme]
                    wg["sum_w_ce"] += pe[key_ce] * w_sum
                    wg["sum_w"] += w_sum
                    wg["sum_w_entropy"] += pe.get(f"weighted_{scheme}_avg_entropy", 0.0) * w_sum
                    wg["sum_w_rank"] += pe.get(f"weighted_{scheme}_avg_rank", 0.0) * w_sum
                    wg["sum_w_reciprocal_rank"] += pe.get(f"weighted_{scheme}_avg_reciprocal_rank", 0.0) * w_sum
                    wg["sum_w_margin"] += pe.get(f"weighted_{scheme}_avg_margin", 0.0) * w_sum
                    wg["sum_w_wrong_confidence"] += pe.get(f"weighted_{scheme}_avg_wrong_confidence", 0.0) * w_sum
                    tk = pe.get(f"weighted_{scheme}_top_k_accuracy", {})
                    for k in top_k_values:
                        wg["sum_w_correct"][k] += tk.get(str(k), tk.get(k, 0.0)) * w_sum

        print(f"  Resumed {len(completed_idxs)} completed problems from progress file")

    progress_fh = progress_path.open("a", encoding="utf-8")

    with proxy_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if args.max_problems is not None and idx >= args.max_problems:
                break

            if idx in completed_idxs:
                continue

            if not line.strip():
                continue

            example = json.loads(line)

            if correct_only and example.get("Result") != 1:
                continue

            problem = example.get("Problem", "")
            solution = example.get("Solution", "")

            system_prompt, prompt = get_prompt(prompt_type, problem)
            thinking, answer = split_expert_solution(solution)

            prompt_messages: List[Dict[str, Any]] = []
            if system_prompt:
                prompt_messages.append({"role": "system", "content": system_prompt})
            prompt_messages.append({"role": "user", "content": prompt})

            if _is_ministral3_model(args.base_model):
                prompt_ids = tokenize_messages_ministral3(
                    tokenizer, prompt_messages, continue_final_message=False,
                )
            else:
                prompt_ids = tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                )
            prompt_len = prompt_ids.shape[1]

            sol_token_ids = build_solution_tokens(
                thinking, answer, model_family, tokenizer,
            )

            if token_transform is not None:
                transformed = token_transform(sol_token_ids, thinking, answer)
                if transformed is None:
                    continue
                sol_token_ids = transformed

            sol_tensor = torch.tensor([sol_token_ids], dtype=prompt_ids.dtype)
            input_ids = torch.cat([prompt_ids, sol_tensor], dim=1)
            total_len = input_ids.shape[1]

            if args.max_seq_length is not None and total_len > args.max_seq_length:
                truncated = total_len - args.max_seq_length
                if args.max_seq_length <= prompt_len:
                    print(f"  Skipping problem {idx}: prompt ({prompt_len}) >= max_seq_length ({args.max_seq_length})")
                    continue
                input_ids = input_ids[:, :args.max_seq_length]

                sol_token_ids = sol_token_ids[:args.max_seq_length - prompt_len]
                print(f"  Truncated problem {idx}: {total_len} -> {args.max_seq_length} tokens ({truncated} dropped)")

            input_ids = input_ids.to(get_model_device(model, args.base_model))

            expert_wt = None
            if expert_logprob_data is not None and idx < len(expert_logprob_data):
                expert_row = expert_logprob_data[idx]
                try:
                    expert_text, cp, cs, ce, cie = compute_expert_char_weights(
                        expert_row["sampled_tokens"], expert_row["logprobs"],
                    )
                    
                    sol_text = tokenizer.decode(sol_token_ids, skip_special_tokens=False)
                    expert_wt = map_expert_weights_to_model_tokens(
                        expert_text, cp, cs, ce, cie,
                        sol_text, sol_token_ids, tokenizer,
                    )
                    if expert_wt is None:
                        print(f"  Warning: expert weight alignment failed for problem {idx}")
                except Exception as e:
                    print(f"  Warning: expert weight computation failed for problem {idx}: {e}")

            start_time = time.perf_counter()
            results = compute_ntp_accuracy_for_sequence(model, tokenizer, input_ids, top_k_values, prompt_len, args.base_model, token_freq_table=token_freq_table, expert_weights=expert_wt, chunk_size=args.chunk_size)
            end_time = time.perf_counter()
            processing_time = end_time - start_time
            total_processing_time += processing_time

            if results["num_predictions"] > 0:
                avg_ce_loss = results["total_ce_loss_nats"] / results["num_predictions"]
            else:
                avg_ce_loss = 0.0

            problem_entry = {
                "problem_idx": idx,
                "problem_text": problem[:200] + "..." if len(problem) > 200 else problem,
                "seq_len": results["seq_len"],
                "prompt_len": results["prompt_len"],
                "solution_len": results["solution_len"],
                "num_predictions": results["num_predictions"],
                "top_k_accuracy": results["top_k_accuracy"],
                "num_characters": results["num_characters"],
                "total_ce_loss_nats": results["total_ce_loss_nats"],
                "avg_ce_loss_nats": avg_ce_loss,
                "bpc": results["bpc"],
                "avg_entropy": results["avg_entropy"],
                "avg_rank": results["avg_rank"],
                "avg_reciprocal_rank": results["avg_reciprocal_rank"],
                "avg_margin": results["avg_margin"],
                "avg_wrong_confidence": results["avg_wrong_confidence"],
                "processing_time_sec": processing_time,
            }

            for scheme_name in weight_schemes:
                if scheme_name not in results["weighted"]:
                    continue
                scheme_data = results["weighted"][scheme_name]
                problem_entry[f"weighted_{scheme_name}_avg_ce_loss_nats"] = scheme_data["avg_ce_loss_nats"]
                problem_entry[f"weighted_{scheme_name}_bpc"] = scheme_data["bpc"]
                problem_entry[f"weighted_{scheme_name}_top_k_accuracy"] = scheme_data["top_k_accuracy"]
                problem_entry[f"weighted_{scheme_name}_avg_entropy"] = scheme_data["avg_entropy"]
                problem_entry[f"weighted_{scheme_name}_avg_rank"] = scheme_data["avg_rank"]
                problem_entry[f"weighted_{scheme_name}_avg_reciprocal_rank"] = scheme_data["avg_reciprocal_rank"]
                problem_entry[f"weighted_{scheme_name}_avg_margin"] = scheme_data["avg_margin"]
                problem_entry[f"weighted_{scheme_name}_avg_wrong_confidence"] = scheme_data["avg_wrong_confidence"]
                problem_entry[f"weighted_{scheme_name}_total_weight"] = scheme_data["total_weight"]

            log_data["problems"].append(problem_entry)

            if "F_features" in results:
                f_features_list.append({
                    "problem_idx": idx,
                    "F_features": results["F_features"],
                })

            for k in top_k_values:
                global_top_k_correct[k].extend(results["per_position_correct"][k])
            total_ce_loss_nats += results["total_ce_loss_nats"]
            total_characters += results["num_characters"]
            total_predictions += results["num_predictions"]
            total_entropy_sum += sum(results["per_position_entropy"])
            total_rank_sum += sum(results["per_position_rank"])
            total_reciprocal_rank_sum += sum(results["per_position_reciprocal_rank"])
            total_margin_sum += sum(results["per_position_margin"])
            total_wrong_confidence_sum += sum(results["per_position_wrong_confidence"])

            for scheme in weight_schemes:
                if scheme not in results["weighted"]:
                    continue
                scheme_data = results["weighted"][scheme]
                w_sum = scheme_data["total_weight"]
                wg = weighted_global[scheme]
                wg["sum_w_ce"] += scheme_data["avg_ce_loss_nats"] * w_sum
                wg["sum_w"] += w_sum
                wg["sum_w_entropy"] += scheme_data["avg_entropy"] * w_sum
                wg["sum_w_rank"] += scheme_data["avg_rank"] * w_sum
                wg["sum_w_reciprocal_rank"] += scheme_data["avg_reciprocal_rank"] * w_sum
                wg["sum_w_margin"] += scheme_data["avg_margin"] * w_sum
                wg["sum_w_wrong_confidence"] += scheme_data["avg_wrong_confidence"] * w_sum
                for k in top_k_values:
                    wg["sum_w_correct"][k] += scheme_data["top_k_accuracy"][k] * w_sum

            progress_entry = {
                "problem_entry": problem_entry,
                "f_features": f_features_list[-1] if ("F_features" in results and f_features_list) else None,
            }
            progress_fh.write(json.dumps(progress_entry) + "\n")
            progress_fh.flush()

            acc_str = ", ".join(f"top{k}={results['top_k_accuracy'][k]:.4f}" for k in top_k_values)
            print(f"Problem {idx}: prompt={results['prompt_len']}, solution={results['solution_len']}, {acc_str}, time={processing_time:.2f}s")

    progress_fh.close()

    _finalize_and_save(
        log_data=log_data,
        f_features_list=f_features_list,
        total_ce_loss_nats=total_ce_loss_nats,
        total_characters=total_characters,
        total_predictions=total_predictions,
        total_processing_time=total_processing_time,
        total_entropy_sum=total_entropy_sum,
        total_rank_sum=total_rank_sum,
        total_reciprocal_rank_sum=total_reciprocal_rank_sum,
        total_margin_sum=total_margin_sum,
        total_wrong_confidence_sum=total_wrong_confidence_sum,
        global_top_k_correct=global_top_k_correct,
        weighted_global=weighted_global,
        weight_schemes=weight_schemes,
        top_k_values=top_k_values,
        out_dir=out_dir,
        data_name=args.data,
        progress_path=progress_path,
    )


def _finalize_and_save(
    *,
    log_data: Dict[str, Any],
    f_features_list: List[Dict[str, Any]],
    total_ce_loss_nats: float,
    total_characters: int,
    total_predictions: int,
    total_processing_time: float,
    total_entropy_sum: float,
    total_rank_sum: float,
    total_reciprocal_rank_sum: float,
    total_margin_sum: float,
    total_wrong_confidence_sum: float,
    global_top_k_correct: Dict[int, List[bool]],
    weighted_global: Dict[str, Dict[str, Any]],
    weight_schemes: List[str],
    top_k_values: List[int],
    out_dir: Path,
    data_name: str,
    progress_path: Path,
) -> None:

    summary_json_path = out_dir / f"{data_name}_summary.json"
    f_features_json_path = out_dir / f"{data_name}_F_features.json"

    if total_characters > 0:
        global_bpc_micro = total_ce_loss_nats / (total_characters * np.log(2))
    else:
        global_bpc_micro = 0.0

    problem_bpcs = [p["bpc"] for p in log_data["problems"] if p["num_characters"] > 0]
    global_bpc_macro = float(np.mean(problem_bpcs)) if problem_bpcs else 0.0

    if total_predictions > 0:
        global_ce_loss_micro = total_ce_loss_nats / total_predictions
    else:
        global_ce_loss_micro = 0.0

    problem_ce_losses = [p["avg_ce_loss_nats"] for p in log_data["problems"] if p["num_predictions"] > 0]
    global_ce_loss_macro = float(np.mean(problem_ce_losses)) if problem_ce_losses else 0.0

    micro_avg_entropy = total_entropy_sum / total_predictions if total_predictions > 0 else 0.0
    problem_avg_entropies = [p["avg_entropy"] for p in log_data["problems"] if p["num_predictions"] > 0]
    macro_avg_entropy = float(np.mean(problem_avg_entropies)) if problem_avg_entropies else 0.0

    micro_avg_rank = total_rank_sum / total_predictions if total_predictions > 0 else 0.0
    problem_avg_ranks = [p["avg_rank"] for p in log_data["problems"] if p["num_predictions"] > 0]
    macro_avg_rank = float(np.mean(problem_avg_ranks)) if problem_avg_ranks else 0.0

    micro_avg_reciprocal_rank = total_reciprocal_rank_sum / total_predictions if total_predictions > 0 else 0.0
    problem_avg_reciprocal_ranks = [p["avg_reciprocal_rank"] for p in log_data["problems"] if p["num_predictions"] > 0]
    macro_avg_reciprocal_rank = float(np.mean(problem_avg_reciprocal_ranks)) if problem_avg_reciprocal_ranks else 0.0

    micro_avg_margin = total_margin_sum / total_predictions if total_predictions > 0 else 0.0
    problem_avg_margins = [p["avg_margin"] for p in log_data["problems"] if p["num_predictions"] > 0]
    macro_avg_margin = float(np.mean(problem_avg_margins)) if problem_avg_margins else 0.0

    micro_avg_wrong_confidence = total_wrong_confidence_sum / total_predictions if total_predictions > 0 else 0.0
    problem_avg_wrong_confidences = [p["avg_wrong_confidence"] for p in log_data["problems"] if p["num_predictions"] > 0]
    macro_avg_wrong_confidence = float(np.mean(problem_avg_wrong_confidences)) if problem_avg_wrong_confidences else 0.0

    def _aggregate_weighted_scheme(gs: Dict[str, Any], t_chars: int, t_preds: int, scheme: str, problems: List[Dict]) -> Dict[str, Any]:
        w_total = gs["sum_w"]
        micro_m: Dict[str, Any] = {}
        if w_total > 0:
            micro_m["ce_loss_nats"] = gs["sum_w_ce"] / w_total
            micro_m["avg_entropy"] = gs["sum_w_entropy"] / w_total
            micro_m["avg_rank"] = gs["sum_w_rank"] / w_total
            micro_m["avg_reciprocal_rank"] = gs["sum_w_reciprocal_rank"] / w_total
            micro_m["avg_margin"] = gs["sum_w_margin"] / w_total
            micro_m["avg_wrong_confidence"] = gs["sum_w_wrong_confidence"] / w_total
        else:
            micro_m["ce_loss_nats"] = 0.0
            micro_m["avg_entropy"] = 0.0
            micro_m["avg_rank"] = 0.0
            micro_m["avg_reciprocal_rank"] = 0.0
            micro_m["avg_margin"] = 0.0
            micro_m["avg_wrong_confidence"] = 0.0

        if t_chars > 0 and w_total > 0:
            micro_m["bpc"] = micro_m["ce_loss_nats"] * t_preds / (t_chars * np.log(2))
        else:
            micro_m["bpc"] = 0.0

        micro_m["top_k_accuracy"] = {}
        for k in top_k_values:
            micro_m["top_k_accuracy"][k] = gs["sum_w_correct"][k] / w_total if w_total > 0 else 0.0

        macro_m: Dict[str, Any] = {}

        _pn = [p for p in problems if p["num_predictions"] > 0]
        _pc = [p for p in problems if p["num_characters"] > 0]
        def _get(p: Dict, key: str, default: Any = 0.0) -> Any:
            return p.get(key, default)

        vals = [_get(p, f"weighted_{scheme}_avg_ce_loss_nats") for p in _pn]
        macro_m["ce_loss_nats"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_bpc") for p in _pc]
        macro_m["bpc"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_avg_entropy") for p in _pn]
        macro_m["avg_entropy"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_avg_rank") for p in _pn]
        macro_m["avg_rank"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_avg_reciprocal_rank") for p in _pn]
        macro_m["avg_reciprocal_rank"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_avg_margin") for p in _pn]
        macro_m["avg_margin"] = float(np.mean(vals)) if vals else 0.0
        vals = [_get(p, f"weighted_{scheme}_avg_wrong_confidence") for p in _pn]
        macro_m["avg_wrong_confidence"] = float(np.mean(vals)) if vals else 0.0

        macro_m["top_k_accuracy"] = {}
        for k in top_k_values:
            vals = [_get(p, f"weighted_{scheme}_top_k_accuracy", {}).get(k, _get(p, f"weighted_{scheme}_top_k_accuracy", {}).get(str(k), 0.0)) for p in _pn]
            macro_m["top_k_accuracy"][k] = float(np.mean(vals)) if vals else 0.0

        return {"micro": micro_m, "macro": macro_m}

    weighted_summary: Dict[str, Dict[str, Any]] = {}
    for scheme in weight_schemes:
        if scheme not in weighted_global:
            continue
        weighted_summary[scheme] = _aggregate_weighted_scheme(
            weighted_global[scheme], total_characters, total_predictions,
            scheme, log_data["problems"],
        )

    summary_data: Dict[str, Any] = {
        "metadata": log_data["metadata"],
        "total_problems_evaluated": len(log_data["problems"]),
        "total_processing_time_sec": total_processing_time,
        "total_predictions": total_predictions,
        "total_characters": total_characters,
        "micro_top_k_accuracy": {},
        "macro_top_k_accuracy": {},
        "micro_bpc": global_bpc_micro,
        "macro_bpc": global_bpc_macro,
        "micro_ce_loss_nats": global_ce_loss_micro,
        "macro_ce_loss_nats": global_ce_loss_macro,
        "micro_avg_entropy": micro_avg_entropy,
        "macro_avg_entropy": macro_avg_entropy,
        "micro_avg_rank": micro_avg_rank,
        "macro_avg_rank": macro_avg_rank,
        "micro_avg_reciprocal_rank": micro_avg_reciprocal_rank,
        "macro_avg_reciprocal_rank": macro_avg_reciprocal_rank,
        "micro_avg_margin": micro_avg_margin,
        "macro_avg_margin": macro_avg_margin,
        "micro_avg_wrong_confidence": micro_avg_wrong_confidence,
        "macro_avg_wrong_confidence": macro_avg_wrong_confidence,
    }

    for k in top_k_values:
        if global_top_k_correct[k]:
            summary_data["micro_top_k_accuracy"][k] = float(np.mean(global_top_k_correct[k]))
        problem_accuracies = [p["top_k_accuracy"].get(k, p["top_k_accuracy"].get(str(k), 0.0)) for p in log_data["problems"] if p["num_predictions"] > 0]
        if problem_accuracies:
            summary_data["macro_top_k_accuracy"][k] = float(np.mean(problem_accuracies))

    for scheme in weight_schemes:
        if scheme not in weighted_summary:
            continue
        ws = weighted_summary[scheme]
        summary_data[f"weighted_{scheme}_micro_ce_loss_nats"] = ws["micro"]["ce_loss_nats"]
        summary_data[f"weighted_{scheme}_micro_bpc"] = ws["micro"]["bpc"]
        summary_data[f"weighted_{scheme}_micro_top_k_accuracy"] = ws["micro"]["top_k_accuracy"]
        summary_data[f"weighted_{scheme}_micro_avg_entropy"] = ws["micro"]["avg_entropy"]
        summary_data[f"weighted_{scheme}_micro_avg_rank"] = ws["micro"]["avg_rank"]
        summary_data[f"weighted_{scheme}_micro_avg_reciprocal_rank"] = ws["micro"]["avg_reciprocal_rank"]
        summary_data[f"weighted_{scheme}_micro_avg_margin"] = ws["micro"]["avg_margin"]
        summary_data[f"weighted_{scheme}_micro_avg_wrong_confidence"] = ws["micro"]["avg_wrong_confidence"]
        summary_data[f"weighted_{scheme}_macro_ce_loss_nats"] = ws["macro"]["ce_loss_nats"]
        summary_data[f"weighted_{scheme}_macro_bpc"] = ws["macro"]["bpc"]
        summary_data[f"weighted_{scheme}_macro_top_k_accuracy"] = ws["macro"]["top_k_accuracy"]
        summary_data[f"weighted_{scheme}_macro_avg_entropy"] = ws["macro"]["avg_entropy"]
        summary_data[f"weighted_{scheme}_macro_avg_rank"] = ws["macro"]["avg_rank"]
        summary_data[f"weighted_{scheme}_macro_avg_reciprocal_rank"] = ws["macro"]["avg_reciprocal_rank"]
        summary_data[f"weighted_{scheme}_macro_avg_margin"] = ws["macro"]["avg_margin"]
        summary_data[f"weighted_{scheme}_macro_avg_wrong_confidence"] = ws["macro"]["avg_wrong_confidence"]

    if f_features_list:
        all_metric_names: set = set()
        all_weight_names: Dict[str, set] = {}
        for entry in f_features_list:
            for mn, wdict in entry["F_features"].items():
                all_metric_names.add(mn)
                if mn not in all_weight_names:
                    all_weight_names[mn] = set()
                all_weight_names[mn].update(wdict.keys())

        macro_F: Dict[str, Dict[str, float]] = {}
        for metric_name in sorted(all_metric_names):
            macro_F[metric_name] = {}
            for weight_name in sorted(all_weight_names.get(metric_name, set())):
                vals = [
                    entry["F_features"][metric_name][weight_name]
                    for entry in f_features_list
                    if metric_name in entry["F_features"]
                    and weight_name in entry["F_features"][metric_name]
                ]
                macro_F[metric_name][weight_name] = float(np.mean(vals)) if vals else 0.0
        summary_data["F_features"] = macro_F

    save_json(summary_data, summary_json_path)

    f_features_data = {
        "metadata": log_data["metadata"],
        "problems": f_features_list,
    }
    if f_features_list:
        f_features_data["macro_averaged"] = macro_F
    save_json(f_features_data, f_features_json_path)

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE")
    print("=" * 80)
    print(f"Total problems: {len(log_data['problems'])}")
    print(f"Total predictions: {summary_data['total_predictions']}")
    print(f"Total processing time: {total_processing_time:.2f}s")
    print("\nNTP Accuracy (micro = token-weighted, macro = problem-weighted):")
    for k in top_k_values:
        micro = summary_data["micro_top_k_accuracy"].get(k, 0.0)
        macro = summary_data["macro_top_k_accuracy"].get(k, 0.0)
        print(f"  Top-{k}: micro={micro:.4f}, macro={macro:.4f}")
    print(f"\nBits Per Character (BPC):")
    print(f"  micro={summary_data['micro_bpc']:.4f}, macro={summary_data['macro_bpc']:.4f}")
    print(f"\nCross-Entropy Loss (nats/token):")
    print(f"  micro={summary_data['micro_ce_loss_nats']:.4f}, macro={summary_data['macro_ce_loss_nats']:.4f}")
    print(f"\nAverage Normalized Entropy:")
    print(f"  micro={summary_data['micro_avg_entropy']:.4f}, macro={summary_data['macro_avg_entropy']:.4f}")
    print(f"\nAverage Rank:")
    print(f"  micro={summary_data['micro_avg_rank']:.4f}, macro={summary_data['macro_avg_rank']:.4f}")
    print(f"\nAverage Reciprocal Rank:")
    print(f"  micro={summary_data['micro_avg_reciprocal_rank']:.4f}, macro={summary_data['macro_avg_reciprocal_rank']:.4f}")
    print(f"\nAverage Margin:")
    print(f"  micro={summary_data['micro_avg_margin']:.4f}, macro={summary_data['macro_avg_margin']:.4f}")
    print(f"\nAverage Wrong Confidence:")
    print(f"  micro={summary_data['micro_avg_wrong_confidence']:.4f}, macro={summary_data['macro_avg_wrong_confidence']:.4f}")
    print(f"\nWeighted Metrics:")
    for scheme in weight_schemes:
        if scheme not in weighted_summary:
            continue
        ws = weighted_summary[scheme]
        print(f"\n  [{scheme}] weighting:")
        for k in top_k_values:
            micro_a = ws["micro"]["top_k_accuracy"].get(k, 0.0)
            macro_a = ws["macro"]["top_k_accuracy"].get(k, 0.0)
            print(f"    Top-{k}: micro={micro_a:.4f}, macro={macro_a:.4f}")
        print(f"    BPC: micro={ws['micro']['bpc']:.4f}, macro={ws['macro']['bpc']:.4f}")
        print(f"    CE Loss: micro={ws['micro']['ce_loss_nats']:.4f}, macro={ws['macro']['ce_loss_nats']:.4f}")
        print(f"    Entropy: micro={ws['micro']['avg_entropy']:.4f}, macro={ws['macro']['avg_entropy']:.4f}")
        print(f"    Rank: micro={ws['micro']['avg_rank']:.4f}, macro={ws['macro']['avg_rank']:.4f}")
        print(f"    Recip. Rank: micro={ws['micro']['avg_reciprocal_rank']:.4f}, macro={ws['macro']['avg_reciprocal_rank']:.4f}")
        print(f"    Margin: micro={ws['micro']['avg_margin']:.4f}, macro={ws['macro']['avg_margin']:.4f}")
        print(f"    Wrong Conf.: micro={ws['micro']['avg_wrong_confidence']:.4f}, macro={ws['macro']['avg_wrong_confidence']:.4f}")
    print(f"\nOutputs saved to: {out_dir}")

    if progress_path.exists():
        progress_path.unlink()
        print(f"Removed progress file: {progress_path}")


def evaluate_ntp_accuracy_prefix_batch(
    model,
    tokenizer,
    args: argparse.Namespace,
    prefix_lengths: List[int],
    out_dirs: Dict[int, Path],
    proxy_path: Path,
    expert_logprob_data: Optional[List[Dict[str, Any]]] = None,
    correct_only: bool = False,
) -> None:

    prompt_type = args.prompt_type or infer_prompt_type(args.data) or args.data
    model_family = determine_model_family(args.base_model)

    if model_family == "ministral":
        mistral_type = prompt_type + "_mistral"
        test_sys, _ = get_prompt(mistral_type, "test")
        if test_sys:
            prompt_type = mistral_type
        else:
            print(f"Warning: no '{mistral_type}' prompt variant, using '{prompt_type}'")

    top_k_values = args.top_k_accuracy

    print("Pre-computing token frequencies across all solutions...")
    token_freq_table = compute_token_frequencies(
        tokenizer, proxy_path, model_family,
        max_problems=args.max_problems,
    )
    print(f"Token frequency table: {len(token_freq_table)} unique tokens")

    weight_schemes = build_weight_schemes(expert_logprob_data is not None)

    class _PrefixState:
        def __init__(self, M: int, od: Path):
            self.M = M
            self.out_dir = od
            self.log_data: Dict[str, Any] = {
                "metadata": {
                    "proxy_file": str(proxy_path),
                    "base_model": args.base_model,
                    "revision": args.revision,
                    "model_family": model_family,
                    "top_k_values": top_k_values,
                    "max_seq_length": args.max_seq_length,
                    "seed": args.seed,
                    "timestamp": datetime.datetime.now().isoformat(),
                },
                "problems": [],
            }
            self.global_top_k_correct: Dict[int, List[bool]] = {k: [] for k in top_k_values}
            self.total_processing_time = 0.0
            self.total_ce_loss_nats = 0.0
            self.total_characters = 0
            self.total_predictions = 0
            self.f_features_list: List[Dict[str, Any]] = []
            self.total_entropy_sum = 0.0
            self.total_rank_sum = 0.0
            self.total_reciprocal_rank_sum = 0.0
            self.total_margin_sum = 0.0
            self.total_wrong_confidence_sum = 0.0
            self.weighted_global: Dict[str, Dict[str, Any]] = {
                s: make_weighted_accum(top_k_values) for s in weight_schemes
            }
            self.progress_path = od / f"{args.data}_progress.jsonl"
            self.completed_idxs: set = set()

    states: Dict[int, _PrefixState] = {}
    for M in prefix_lengths:
        states[M] = _PrefixState(M, out_dirs[M])

    for M, st in states.items():
        if st.progress_path.exists():
            print(f"Found progress file for prefix-{M}: {st.progress_path}")
            with st.progress_path.open("r", encoding="utf-8") as pf:
                for pline in pf:
                    pline = pline.strip()
                    if not pline:
                        continue
                    try:
                        entry = json.loads(pline)
                    except json.JSONDecodeError:
                        break
                    pe = entry["problem_entry"]
                    st.completed_idxs.add(pe["problem_idx"])
                    st.log_data["problems"].append(pe)
                    if "f_features" in entry and entry["f_features"] is not None:
                        st.f_features_list.append(entry["f_features"])
                    n = pe["num_predictions"]
                    st.total_predictions += n
                    st.total_characters += pe["num_characters"]
                    st.total_ce_loss_nats += pe["total_ce_loss_nats"]
                    st.total_processing_time += pe.get("processing_time_sec", 0.0)
                    st.total_entropy_sum += pe["avg_entropy"] * n if n > 0 else 0.0
                    st.total_rank_sum += pe["avg_rank"] * n if n > 0 else 0.0
                    st.total_reciprocal_rank_sum += pe["avg_reciprocal_rank"] * n if n > 0 else 0.0
                    st.total_margin_sum += pe["avg_margin"] * n if n > 0 else 0.0
                    st.total_wrong_confidence_sum += pe["avg_wrong_confidence"] * n if n > 0 else 0.0
                    for k in top_k_values:
                        count = pe["top_k_accuracy"].get(str(k), pe["top_k_accuracy"].get(k, 0.0))
                        correct_count = int(round(count * n))
                        st.global_top_k_correct[k].extend([True] * correct_count + [False] * (n - correct_count))
                    for scheme in weight_schemes:
                        key_ce = f"weighted_{scheme}_avg_ce_loss_nats"
                        if key_ce not in pe:
                            continue
                        w_sum = pe.get(f"weighted_{scheme}_total_weight", float(n))
                        wg = st.weighted_global[scheme]
                        wg["sum_w_ce"] += pe[key_ce] * w_sum
                        wg["sum_w"] += w_sum
                        wg["sum_w_entropy"] += pe.get(f"weighted_{scheme}_avg_entropy", 0.0) * w_sum
                        wg["sum_w_rank"] += pe.get(f"weighted_{scheme}_avg_rank", 0.0) * w_sum
                        wg["sum_w_reciprocal_rank"] += pe.get(f"weighted_{scheme}_avg_reciprocal_rank", 0.0) * w_sum
                        wg["sum_w_margin"] += pe.get(f"weighted_{scheme}_avg_margin", 0.0) * w_sum
                        wg["sum_w_wrong_confidence"] += pe.get(f"weighted_{scheme}_avg_wrong_confidence", 0.0) * w_sum
                        tk = pe.get(f"weighted_{scheme}_top_k_accuracy", {})
                        for k in top_k_values:
                            wg["sum_w_correct"][k] += tk.get(str(k), tk.get(k, 0.0)) * w_sum
            print(f"  Resumed {len(st.completed_idxs)} completed problems for prefix-{M}")

    progress_fhs: Dict[int, Any] = {}
    for M, st in states.items():
        progress_fhs[M] = st.progress_path.open("a", encoding="utf-8")

    with proxy_path.open("r", encoding="utf-8") as handle:
        for idx, line in enumerate(handle):
            if args.max_problems is not None and idx >= args.max_problems:
                break
            if not line.strip():
                continue

            needed = [M for M in prefix_lengths if idx not in states[M].completed_idxs]
            if not needed:
                continue

            example = json.loads(line)
            if correct_only and example.get("Result") != 1:
                continue

            problem = example.get("Problem", "")
            solution = example.get("Solution", "")

            system_prompt, prompt = get_prompt(prompt_type, problem)
            thinking, answer = split_expert_solution(solution)

            prompt_messages: List[Dict[str, Any]] = []
            if system_prompt:
                prompt_messages.append({"role": "system", "content": system_prompt})
            prompt_messages.append({"role": "user", "content": prompt})

            if _is_ministral3_model(args.base_model):
                prompt_ids = tokenize_messages_ministral3(
                    tokenizer, prompt_messages, continue_final_message=False,
                )
            else:
                prompt_ids = tokenizer.apply_chat_template(
                    prompt_messages,
                    tokenize=True,
                    return_tensors="pt",
                    add_generation_prompt=True,
                )
            prompt_len = prompt_ids.shape[1]

            sol_token_ids = build_solution_tokens(
                thinking, answer, model_family, tokenizer,
            )

            max_needed = max(needed)
            sol_token_ids_truncated = make_prefix_tokens(sol_token_ids, max_needed)

            sol_tensor = torch.tensor([sol_token_ids_truncated], dtype=prompt_ids.dtype)
            input_ids = torch.cat([prompt_ids, sol_tensor], dim=1)
            total_len = input_ids.shape[1]

            if args.max_seq_length is not None and total_len > args.max_seq_length:
                if args.max_seq_length <= prompt_len:
                    print(f"  Skipping problem {idx}: prompt ({prompt_len}) >= max_seq_length ({args.max_seq_length})")
                    continue
                truncated = total_len - args.max_seq_length
                input_ids = input_ids[:, :args.max_seq_length]
                sol_token_ids_truncated = sol_token_ids_truncated[:args.max_seq_length - prompt_len]
                print(f"  Truncated problem {idx}: {total_len} -> {args.max_seq_length} tokens ({truncated} dropped)")

            input_ids = input_ids.to(get_model_device(model, args.base_model))

            expert_wt = None
            if expert_logprob_data is not None and idx < len(expert_logprob_data):
                expert_row = expert_logprob_data[idx]
                try:
                    expert_text, cp, cs, ce, cie = compute_expert_char_weights(
                        expert_row["sampled_tokens"], expert_row["logprobs"],
                    )
                    sol_text = tokenizer.decode(sol_token_ids_truncated, skip_special_tokens=False)
                    expert_wt = map_expert_weights_to_model_tokens(
                        expert_text, cp, cs, ce, cie,
                        sol_text, sol_token_ids_truncated, tokenizer,
                    )
                    if expert_wt is None:
                        print(f"  Warning: expert weight alignment failed for problem {idx}")
                except Exception as e:
                    print(f"  Warning: expert weight computation failed for problem {idx}: {e}")

            start_time = time.perf_counter()
            max_results = compute_ntp_accuracy_for_sequence(
                model, tokenizer, input_ids, top_k_values, prompt_len,
                args.base_model, token_freq_table=token_freq_table,
                expert_weights=expert_wt, chunk_size=args.chunk_size,
                return_raw_arrays=True,
            )
            end_time = time.perf_counter()
            processing_time = end_time - start_time

            raw_arrays = max_results.get("_raw_arrays")

            for M in needed:
                if M == max_needed and max_results["num_predictions"] > 0:
                    actual_predictions = max_results["num_predictions"]
                    if M >= actual_predictions:
                        results = max_results
                    elif raw_arrays is not None:
                        results = _compute_prefix_results_from_arrays(
                            raw_arrays, tokenizer, token_freq_table, expert_wt,
                            top_k_values, M, prompt_len,
                        )
                    else:
                        results = max_results
                elif raw_arrays is not None:
                    results = _compute_prefix_results_from_arrays(
                        raw_arrays, tokenizer, token_freq_table, expert_wt,
                        top_k_values, M, prompt_len,
                    )
                else:
                    results = max_results

                st = states[M]
                st.total_processing_time += processing_time / len(needed)

                if results["num_predictions"] > 0:
                    avg_ce_loss = results["total_ce_loss_nats"] / results["num_predictions"]
                else:
                    avg_ce_loss = 0.0

                problem_entry = {
                    "problem_idx": idx,
                    "problem_text": problem[:200] + "..." if len(problem) > 200 else problem,
                    "seq_len": results["seq_len"],
                    "prompt_len": results["prompt_len"],
                    "solution_len": results["solution_len"],
                    "num_predictions": results["num_predictions"],
                    "top_k_accuracy": results["top_k_accuracy"],
                    "num_characters": results["num_characters"],
                    "total_ce_loss_nats": results["total_ce_loss_nats"],
                    "avg_ce_loss_nats": avg_ce_loss,
                    "bpc": results["bpc"],
                    "avg_entropy": results["avg_entropy"],
                    "avg_rank": results["avg_rank"],
                    "avg_reciprocal_rank": results["avg_reciprocal_rank"],
                    "avg_margin": results["avg_margin"],
                    "avg_wrong_confidence": results["avg_wrong_confidence"],
                    "processing_time_sec": processing_time / len(needed),
                }

                for scheme_name in weight_schemes:
                    if scheme_name not in results["weighted"]:
                        continue
                    scheme_data = results["weighted"][scheme_name]
                    problem_entry[f"weighted_{scheme_name}_avg_ce_loss_nats"] = scheme_data["avg_ce_loss_nats"]
                    problem_entry[f"weighted_{scheme_name}_bpc"] = scheme_data["bpc"]
                    problem_entry[f"weighted_{scheme_name}_top_k_accuracy"] = scheme_data["top_k_accuracy"]
                    problem_entry[f"weighted_{scheme_name}_avg_entropy"] = scheme_data["avg_entropy"]
                    problem_entry[f"weighted_{scheme_name}_avg_rank"] = scheme_data["avg_rank"]
                    problem_entry[f"weighted_{scheme_name}_avg_reciprocal_rank"] = scheme_data["avg_reciprocal_rank"]
                    problem_entry[f"weighted_{scheme_name}_avg_margin"] = scheme_data["avg_margin"]
                    problem_entry[f"weighted_{scheme_name}_avg_wrong_confidence"] = scheme_data["avg_wrong_confidence"]
                    problem_entry[f"weighted_{scheme_name}_total_weight"] = scheme_data["total_weight"]

                st.log_data["problems"].append(problem_entry)

                if "F_features" in results:
                    st.f_features_list.append({
                        "problem_idx": idx,
                        "F_features": results["F_features"],
                    })

                for k in top_k_values:
                    st.global_top_k_correct[k].extend(results["per_position_correct"][k])
                st.total_ce_loss_nats += results["total_ce_loss_nats"]
                st.total_characters += results["num_characters"]
                st.total_predictions += results["num_predictions"]
                st.total_entropy_sum += sum(results["per_position_entropy"])
                st.total_rank_sum += sum(results["per_position_rank"])
                st.total_reciprocal_rank_sum += sum(results["per_position_reciprocal_rank"])
                st.total_margin_sum += sum(results["per_position_margin"])
                st.total_wrong_confidence_sum += sum(results["per_position_wrong_confidence"])

                for scheme in weight_schemes:
                    if scheme not in results["weighted"]:
                        continue
                    scheme_data = results["weighted"][scheme]
                    w_sum = scheme_data["total_weight"]
                    wg = st.weighted_global[scheme]
                    wg["sum_w_ce"] += scheme_data["avg_ce_loss_nats"] * w_sum
                    wg["sum_w"] += w_sum
                    wg["sum_w_entropy"] += scheme_data["avg_entropy"] * w_sum
                    wg["sum_w_rank"] += scheme_data["avg_rank"] * w_sum
                    wg["sum_w_reciprocal_rank"] += scheme_data["avg_reciprocal_rank"] * w_sum
                    wg["sum_w_margin"] += scheme_data["avg_margin"] * w_sum
                    wg["sum_w_wrong_confidence"] += scheme_data["avg_wrong_confidence"] * w_sum
                    for k in top_k_values:
                        wg["sum_w_correct"][k] += scheme_data["top_k_accuracy"][k] * w_sum

                progress_entry = {
                    "problem_entry": problem_entry,
                    "f_features": st.f_features_list[-1] if ("F_features" in results and st.f_features_list) else None,
                }
                progress_fhs[M].write(json.dumps(progress_entry) + "\n")
                progress_fhs[M].flush()

            acc_str = ", ".join(
                f"top{k}={max_results['top_k_accuracy'][k]:.4f}" for k in top_k_values
            )
            print(f"Problem {idx}: prompt={max_results['prompt_len']}, "
                  f"solution={max_results['solution_len']}, {acc_str}, "
                  f"time={processing_time:.2f}s "
                  f"(prefixes: {', '.join(str(M) for M in needed)})")

    for M in prefix_lengths:
        progress_fhs[M].close()
        st = states[M]
        print(f"\nFinalizing prefix-{M} results...")
        _finalize_and_save(
            log_data=st.log_data,
            f_features_list=st.f_features_list,
            total_ce_loss_nats=st.total_ce_loss_nats,
            total_characters=st.total_characters,
            total_predictions=st.total_predictions,
            total_processing_time=st.total_processing_time,
            total_entropy_sum=st.total_entropy_sum,
            total_rank_sum=st.total_rank_sum,
            total_reciprocal_rank_sum=st.total_reciprocal_rank_sum,
            total_margin_sum=st.total_margin_sum,
            total_wrong_confidence_sum=st.total_wrong_confidence_sum,
            global_top_k_correct=st.global_top_k_correct,
            weighted_global=st.weighted_global,
            weight_schemes=weight_schemes,
            top_k_values=top_k_values,
            out_dir=st.out_dir,
            data_name=args.data,
            progress_path=st.progress_path,
        )


# =============================================================================
# Main
# =============================================================================

def main(argv: Optional[Iterable[str]] = None) -> None:
    args = parse_args(argv)
    device = resolve_device(args.device)
    dtype = select_dtype(args.precision, device)
    seed_everything(args.seed)

    if args.expert_dir:
        expert_entries = resolve_expert_paths(args.expert_dir, args.data)
        proxy_paths_with_expert: List[Tuple[Path, str, Optional[List]]] = []
        for jsonl_path, parquet_path, expert_name in expert_entries:
            print(f"Loading expert logprobs from {parquet_path}...")
            expert_data = load_expert_logprobs(parquet_path)
            print(f"  Loaded {len(expert_data)} problems with logprobs")
            proxy_paths_with_expert.append((jsonl_path, expert_name, expert_data))
    else:
        proxy_paths = resolve_proxy_paths(args)
        proxy_paths_with_expert = [(p, s, None) for p, s in proxy_paths]

    load_info = f"Loading tokenizer from {args.base_model}"
    if args.revision:
        load_info += f" (revision: {args.revision})"
    print(f"{load_info}...")
    tokenizer = load_tokenizer(args.base_model, revision=args.revision)

    model_info = f"Loading model from {args.base_model}"
    if args.revision:
        model_info += f" (revision: {args.revision})"
    print(f"{model_info}...")
    model = load_model(args.base_model, dtype, device, revision=args.revision)

    args.max_seq_length = get_model_max_seq_length(args.base_model, args.max_seq_length)

    model_family = determine_model_family(args.base_model)
    think_prefix_ids = get_think_prefix_tokens(model_family, tokenizer)
    prefix_lengths = args.prefix_lengths or DEFAULT_PREFIX_LENGTHS
    suffix_lengths = args.suffix_lengths or DEFAULT_SUFFIX_LENGTHS

    for proxy_path, suffix, expert_data in proxy_paths_with_expert:

        if "prefix" in args.mode:
            for corr_flag, sfx_extra in [(False, ""), (True, "-corr")]:
                prefix_out_dirs: Dict[int, Path] = {}
                needed_lengths: List[int] = []
                for M in prefix_lengths:
                    run_suffix = f"{suffix}-prefix-{M}" + sfx_extra
                    od = ensure_output_directory(args, run_suffix)
                    expected_files = [
                        od / f"{args.data}_summary.json",
                        od / f"{args.data}_F_features.json",
                    ]
                    if all(f.exists() for f in expected_files):
                        print(f"\nSkipping {run_suffix} — results already exist in {od}")
                        continue
                    prefix_out_dirs[M] = od
                    needed_lengths.append(M)

                if needed_lengths:
                    corr_label = " (correct-only)" if corr_flag else ""
                    print(f"\nEvaluating NTP accuracy [prefix, lengths={needed_lengths}]{corr_label} on {proxy_path}...")
                    evaluate_ntp_accuracy_prefix_batch(
                        model, tokenizer, args,
                        prefix_lengths=needed_lengths,
                        out_dirs=prefix_out_dirs,
                        proxy_path=proxy_path,
                        expert_logprob_data=expert_data,
                        correct_only=corr_flag,
                    )

        variants: List[Tuple[str, Any, Any]] = []
        for mode in args.mode:
            if mode == "full":
                variants.append((suffix, None, expert_data))

            elif mode == "prefix":
                pass

            elif mode == "suffix":
                for M in suffix_lengths:
                    transform = lambda ids, t, a, _M=M: make_suffix_tokens(ids, _M, think_prefix_ids)
                    variants.append((f"{suffix}-suffix-{M}", transform, None))

            elif mode == "answer":
                def _answer_transform(ids, thinking, answer,
                                      _mf=model_family, _tok=tokenizer):
                    ans_ids = build_answer_only_tokens(answer, _mf, _tok)
                    if ans_ids is None or len(ans_ids) < 10:
                        return None
                    return ans_ids
                variants.append((f"{suffix}-ans", _answer_transform, None))

        for variant_suffix, transform, variant_expert_data in variants:
            for corr_flag, sfx_extra in [(False, ""), (True, "-corr")]:
                run_suffix = variant_suffix + sfx_extra
                out_dir = ensure_output_directory(args, run_suffix)

                expected_files = [
                    out_dir / f"{args.data}_summary.json",
                    out_dir / f"{args.data}_F_features.json",
                ]
                if all(f.exists() for f in expected_files):
                    print(f"\nSkipping {run_suffix} — results already exist in {out_dir}")
                    continue

                print(f"\nEvaluating NTP accuracy [{run_suffix}] on {proxy_path}...")
                print(f"Results will be saved to: {out_dir}")
                evaluate_ntp_accuracy(model, tokenizer, args, out_dir, proxy_path,
                                      expert_logprob_data=variant_expert_data,
                                      token_transform=transform,
                                      correct_only=corr_flag)


if __name__ == "__main__":
    main()