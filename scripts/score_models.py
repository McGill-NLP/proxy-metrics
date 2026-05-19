"""
Evaluate LLMs on GPQA, AIME, HMMT, SuperGPQA, and MMLU-Pro using vLLM.

The script uses a vLLM engine for efficient inference,
and writes detailed logs plus TSV summaries of per-problem results.
Supports either off-the-shelf HuggingFace base models or specific HuggingFace revisions (branches/tags/commits) via --revision.

Example usage:
	python scripts/score_models.py \
		--base-model Qwen/Qwen3-1.7B \
		--data aime --run-name qwen-1.7b-aime-eval
"""
from __future__ import annotations

import argparse
import datetime
import random
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from datasets import concatenate_datasets, load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from prompts import get_prompt
from grader import grade_answer

AVERAGE_SEEDS = [42, 123, 456, 789, 1024]


def parse_args(argv: Optional[Iterable[str]] = None) -> argparse.Namespace:
	parser = argparse.ArgumentParser(
		description="Evaluate a base HuggingFace model on math/science benchmarks using vLLM."
	)
	parser.add_argument("--base-model", required=True, help="Hugging Face model ID or local path for the base model.")
	parser.add_argument(
		"--revision",
		nargs="+",
		default=None,
		help="One or more HuggingFace model revisions (branch, tag, or commit) to evaluate.",
	)
	parser.add_argument("--data", choices=("gpqa", "aime", "hmmt", "supergpqa", "mmlupro"), required=True, help="Which benchmark to run.")
	parser.add_argument("--run-name", default="default", help="Name for this evaluation run (used in output folder naming).")
	parser.add_argument("--out-dir", default="outputs", help="Parent directory for evaluation artifacts.")
	parser.add_argument("--max-new-tokens", type=int, default=8000, help="Maximum number of tokens to generate per problem.")
	parser.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature for generation.")
	parser.add_argument("--top-p", type=float, default=0.95, help="Top-p nucleus sampling parameter.")
	parser.add_argument("--top-k", type=int, default=-1, help="Top-k sampling parameter (-1 disables).")
	parser.add_argument("--do-sample", action="store_true", help="Enable stochastic sampling even when temperature is zero.")
	parser.add_argument("--repetition-penalty", type=float, default=1.0, help="Repetition penalty passed to `generate`.")
	parser.add_argument("--prompt-type", choices=("aime", "gpqa"), default=None, help="Override prompt template (otherwise inferred per dataset).")
	parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
	parser.add_argument("--device", default=None, help="Torch device string (default: cuda if available).")
	parser.add_argument(
		"--precision",
		choices=("auto", "float32", "float16", "bfloat16"),
		default="auto",
		help="Torch dtype to use when loading the model.",
	)
	parser.add_argument(
		"--batch-size",
		type=int,
		default=1,
		help="Number of examples to batch together for vLLM generation.",
	)
	parser.add_argument(
		"--average-seeds",
		action="store_true",
		default=False,
		help="Run evaluation 5 times with different seeds and report mean/median/std accuracy.",
	)
	return parser.parse_args(argv)


def resolve_device(device_arg: Optional[str]) -> torch.device:
	if device_arg:
		return torch.device(device_arg)
	if torch.cuda.is_available():
		return torch.device("cuda")
	return torch.device("cpu")


def available_gpu_count() -> int:
	if torch.cuda.is_available():
		return torch.cuda.device_count()
	return 0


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


def dtype_to_vllm_string(dtype: torch.dtype) -> str:
	if dtype == torch.float16:
		return "float16"
	if dtype == torch.bfloat16:
		return "bfloat16"
	return "float32"


def seed_everything(seed: int) -> None:
	random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)


def load_tokenizer(base_model: str, revision: Optional[str] = None) -> AutoTokenizer:
	tokenizer_kwargs = {"trust_remote_code": True}
	if revision is not None:
		tokenizer_kwargs["revision"] = revision

	tokenizer = AutoTokenizer.from_pretrained(base_model, **tokenizer_kwargs)

	if tokenizer.pad_token is None:
		tokenizer.pad_token = tokenizer.eos_token

	tokenizer.padding_side = "left"
	return tokenizer


def build_messages(
	system_prompt: str,
	user_prompt: str,
	assistant_context: Optional[str] = None,
) -> List[Dict[str, str]]:
	messages: List[Dict[str, str]] = []
	if system_prompt:
		messages.append({"role": "system", "content": system_prompt})
	messages.append({"role": "user", "content": user_prompt})
	if assistant_context is not None and assistant_context != "":
		messages.append({"role": "assistant", "content": assistant_context})
	return messages


def extract_boxed_contents(text: str):
	contents = []
	i = 0
	marker = r"\boxed{"
	mlen = len(marker)

	while True:
		start = text.find(marker, i)
		if start == -1:
			break

		# Position right after '\boxed{'
		j = start + mlen
		depth = 1
		while j < len(text) and depth > 0:
			char = text[j]
			if char == "{":
				depth += 1
			elif char == "}":
				depth -= 1
			j += 1

		if depth == 0:
			# Content is between start+mlen and j-1
			contents.append(text[start + mlen : j - 1])
			i = j  # continue searching after this box
		else:
			# Unbalanced braces; stop to avoid infinite loop
			break

	return contents



def _strip_thinking_prefix(text: str) -> str:
	if "<channel|>" in text:
		text = text.split("<channel|>", 1)[1].strip()
	if "</think>" in text:
		text = text.split("</think>", 1)[1].strip()
	elif "[/THINK]" in text:
		text = text.split("[/THINK]", 1)[1].strip()
	return text


def extract_answer_from_response(response: str) -> Tuple[str, bool]:
	try:
		answer_segment = _strip_thinking_prefix(response.strip())
		if "</solution>" in answer_segment:
			answer_segment = answer_segment.split("</solution>")[0].strip()

		answer_segment = extract_boxed_contents(answer_segment)[0]

		if answer_segment.endswith("."):
			answer_segment = answer_segment[:-1]
		return answer_segment, False
	except Exception:
		return "", True


def extract_gpqa_answer_from_response(response: str) -> Tuple[str, str, bool]:
	try:
		answer_segment = _strip_thinking_prefix(response.strip())
		if "</answer>" in answer_segment:
			answer_segment = answer_segment.split("</answer>")[0].strip()
		if "</solution>" in answer_segment:
			answer_segment = answer_segment.split("</solution>")[0].strip()
		if "\\boxed{" in answer_segment:
			answer_segment = answer_segment.split("\\boxed{")[1].strip()
		if "boxed{" in answer_segment:
			answer_segment = answer_segment.split("boxed{")[1].strip()
		if "\\text{" in answer_segment:
			answer_segment = answer_segment.strip().split("\\text{")[1].strip()
		answer_segment = re.sub(r"}(?!.*})", "", answer_segment)

		if answer_segment[0].lower() not in ["a", "b", "c", "d"]:
			answer_segment = answer_segment.split("\n")[-1].strip()
			words = answer_segment.split(" ")
			found_option = False
			for w in words:
				if w in ["A.", "B.", "C.", "D.", "A", "B", "C", "D", "a.", "b.", "c.", "d.", "a", "b", "c", "d"]:
					if len(w) == 1:
						w = w + " "
					answer_segment = w
					found_option = True
					break
			if not found_option:
				if "option is " in answer_segment.lower():
					answer_segment = answer_segment.lower().split("option is ")[1].strip()[0] + " "
				elif "option " in answer_segment.lower():
					answer_segment = answer_segment.lower().split("option ")[1].strip()[0] + " "
				elif "answer is" in answer_segment.lower():
					answer_segment = answer_segment.lower().split("answer is")[1].strip()[0] + " "
				else:
					answer_segment = answer_segment.replace(".", "").strip()[-1] + " "
		
		return answer_segment[0], answer_segment, False
	except Exception:
		return "", "", True


def extract_supergpqa_answer_from_response(response: str, valid_letters: List[str]) -> Tuple[str, str, bool]:
	try:
		answer_segment = _strip_thinking_prefix(response.strip())
		if "</answer>" in answer_segment:
			answer_segment = answer_segment.split("</answer>")[0].strip()
		if "</solution>" in answer_segment:
			answer_segment = answer_segment.split("</solution>")[0].strip()
		if "\\boxed{" in answer_segment:
			answer_segment = answer_segment.split("\\boxed{")[1].strip()
		if "boxed{" in answer_segment:
			answer_segment = answer_segment.split("boxed{")[1].strip()
		if "\\text{" in answer_segment:
			answer_segment = answer_segment.strip().split("\\text{")[1].strip()
		answer_segment = re.sub(r"}(?!.*})", "", answer_segment)

		valid_lower = [l.lower() for l in valid_letters]
		if answer_segment[0].lower() not in valid_lower:
			answer_segment = answer_segment.split("\n")[-1].strip()
			words = answer_segment.split(" ")
			# Build match set: "A", "A.", "a", "a." for each valid letter
			match_set = set()
			for l in valid_letters:
				match_set.update([l, l + ".", l.lower(), l.lower() + "."])
			found_option = False
			for w in words:
				if w in match_set:
					if len(w) == 1:
						w = w + " "
					answer_segment = w
					found_option = True
					break
			if not found_option:
				if "option is " in answer_segment.lower():
					answer_segment = answer_segment.lower().split("option is ")[1].strip()[0] + " "
				elif "option " in answer_segment.lower():
					answer_segment = answer_segment.lower().split("option ")[1].strip()[0] + " "
				elif "answer is" in answer_segment.lower():
					answer_segment = answer_segment.lower().split("answer is")[1].strip()[0] + " "
				else:
					answer_segment = answer_segment.replace(".", "").strip()[-1] + " "

		return answer_segment[0].upper(), answer_segment, False
	except Exception:
		return "", "", True


def ensure_output_directory(args: argparse.Namespace) -> Path:
	current_time = datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
	run_name = args.run_name
	if run_name == "default":
		run_name = f"{args.data}_{args.base_model}_{current_time}_{random.randint(0, 100)}"
	run_name = run_name.replace("/", "-")

	out_dir = Path(args.out_dir) / run_name
	out_dir.mkdir(parents=True, exist_ok=True)
	return out_dir


def ensure_revision_output_directory(args: argparse.Namespace) -> Path:
	model_name = args.base_model.replace("/", "-")
	run_name = f"revisions_{model_name}"
	out_dir = Path(args.out_dir) / run_name
	out_dir.mkdir(parents=True, exist_ok=True)
	return out_dir


def build_sampling_params(
	max_tokens: int,
	temperature: float,
	top_p: float,
	repetition_penalty: float,
	seed: int,
	do_sample: bool,
	top_k: int = -1,
) -> SamplingParams:
	use_sampling = do_sample or temperature > 0.0
	return SamplingParams(
		max_tokens=max_tokens,
		temperature=temperature if use_sampling else 0.0,
		top_p=top_p if use_sampling else 1.0,
		top_k=top_k if use_sampling else -1,
		repetition_penalty=repetition_penalty,
		seed=seed,
	)


def _warn_empty_response(
	text: str,
	token_count: int,
	finish_reason: str,
	messages: List[Dict[str, str]],
	log_path: Optional[Path] = None,
) -> None:
	if not text or token_count <= 1:
		prompt_summary = "\n".join(f"[{m['role']}] {m['content']}" for m in messages)
		msg = (
			f"WARNING: empty/trivial response detected "
			f"(tokens={token_count}, finish_reason={finish_reason!r}).\n"
			f"Messages:\n{prompt_summary}\n"
		)
		print(msg)
		if log_path is not None:
			with log_path.open("a", encoding="utf-8") as f:
				f.write(msg)
				f.write("------------------------------------------------------------\n\n")


def batch_chat_with_vllm(
	llm: LLM,
	batch_messages: List[List[Dict[str, str]]],
	sampling_params_list: List[SamplingParams],
	log_path: Optional[Path] = None,
	enable_thinking: bool = False,
) -> List[Tuple[str, int, str]]:
	chat_kwargs: Dict[str, object] = {}
	if enable_thinking:
		chat_kwargs["chat_template_kwargs"] = {"enable_thinking": True}
	outputs = llm.chat(
		batch_messages,
		sampling_params=sampling_params_list,
		**chat_kwargs,
	)
	results = []
	for request_output, messages in zip(outputs, batch_messages):
		completion = request_output.outputs[0]
		text = completion.text.strip()
		token_count = len(completion.token_ids)
		finish_reason = completion.finish_reason or request_output.finish_reason or ""
		_warn_empty_response(text, token_count, finish_reason, messages, log_path)
		results.append((text, token_count, finish_reason))
	return results


def evaluate_gpqa(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool = False,
	seed_suffix: str = "",
) -> None:
	dataset = load_dataset("Idavidrein/gpqa", "gpqa_main", split="train")
	predictions: List[List[object]] = []

	correct = 0
	log_path = out_dir / f"gpqa_logs{seed_suffix}.txt"
	prompt_type = args.prompt_type or "gpqa"

	# Mistral models use different prompt templates
	if "ministral" in args.base_model.lower():
		print("Using mistral prompts...")
		prompt_type = prompt_type + "_mistral"

	with log_path.open("a", encoding="utf-8") as log_file:
		log_file.write("GPQA Evaluation Log\n")
		log_file.write(f"Base model: {args.base_model}\n")
		if getattr(args, "revision", None):
			log_file.write(f"Revision: {args.revision}\n")
		log_file.write(f"Max new tokens: {args.max_new_tokens}\n")
		log_file.write("------------------------------------------------------------\n\n")

	dataset_list = list(dataset)
	total = len(dataset_list)
	batch_size = args.batch_size

	for batch_start in range(0, total, batch_size):
		batch_slice = dataset_list[batch_start : batch_start + batch_size]

		# Phase A: Prepare prompts (including answer option randomization)
		batch_prompts = []
		batch_sp = []
		batch_meta = []
		for i, example in enumerate(batch_slice):
			idx = batch_start + i
			domain = example["High-level domain"]
			question = example["Question"]
			correct_answer = example["Correct Answer"]
			incorrect_answers = [example["Incorrect Answer 1"], example["Incorrect Answer 2"], example["Incorrect Answer 3"]]
			incorrect_answers = random.sample(incorrect_answers, len(incorrect_answers))
			correct_option = random.choice([0, 1, 2, 3])
			gold_letter = ["A", "B", "C", "D"][correct_option]
			answer_options = []
			for j in range(4):
				if j == correct_option:
					answer_options.append(correct_answer)
				else:
					answer_options.append(incorrect_answers.pop())

			question_full = f"Question: {question}\nOptions:\nA. {answer_options[0]}\nB. {answer_options[1]}\nC. {answer_options[2]}\nD. {answer_options[3]}\nProvide your reasoning and then select the correct option (A, B, C, or D). Return the final answer option letter in the latex boxed format"

			system_prompt, prompt = get_prompt(prompt_type, question_full)
			messages = build_messages(system_prompt, prompt)
			sampling_params = build_sampling_params(
				max_tokens=args.max_new_tokens,
				temperature=args.temperature,
				top_p=args.top_p,
				top_k=args.top_k,
				repetition_penalty=args.repetition_penalty,
				seed=args.seed + idx,
				do_sample=args.do_sample,
			)
			batch_prompts.append(messages)
			batch_sp.append(sampling_params)
			batch_meta.append({
				"idx": idx, "domain": domain, "question_full": question_full,
				"correct_answer": correct_answer, "gold_letter": gold_letter,
				"system_prompt": system_prompt, "prompt": prompt,
			})

		# Phase B: Primary batch generation
		batch_results = batch_chat_with_vllm(llm, batch_prompts, batch_sp, log_path=log_path, enable_thinking=enable_thinking)

		# Phase C: Score, log, append predictions
		for i, (response, num_tokens, finish_reason) in enumerate(batch_results):
			meta = batch_meta[i]
			idx = meta["idx"]
			question_full = meta["question_full"]
			correct_answer = meta["correct_answer"]
			gold_letter = meta["gold_letter"]
			domain = meta["domain"]

			predicted_answer, potential_ans, parse_error = extract_gpqa_answer_from_response(response)

			result = 0

			if predicted_answer not in ["A", "B", "C", "D"]:
				if potential_ans.lower() == correct_answer.lower():
					result = 1
					correct += 1
					predicted_answer = potential_ans
				else:
					with log_path.open("a", encoding="utf-8") as log_file:
						log_file.write("OPTION NOT PREDICTED: " + str(predicted_answer) + "\n\n")
					parse_error = 1
					predicted_answer = "FAILED TO PARSE!"
			else:
				if not parse_error and predicted_answer:
					if predicted_answer == gold_letter:
						result = 1
						correct += 1
				else:
					predicted_answer = "FAILED TO PARSE!"

			with log_path.open("a", encoding="utf-8") as log_file:
				log_file.write(f"Problem {idx}\n\n{question_full}\n\n")
				log_file.write(f"Primary response:\n{response}\n\n")
				log_file.write(f"Primary finish reason: {finish_reason}\n")
				log_file.write(f"Primary tokens: {num_tokens}\n")
				log_file.write(f"Ground truth: {correct_answer}\n")
				log_file.write(f"Predicted: {predicted_answer}\n")
				log_file.write(f"Result: {result}\n")
				log_file.write("------------------------------------------------------------\n\n")

			predictions.append([
				question_full, correct_answer, domain, args.max_new_tokens,
				result, int(parse_error), response, predicted_answer,
			])

		pred_df = pd.DataFrame(
			predictions,
			columns=[
				"Problem", "Answer", "Domain", "Budget", "Result",
				"Error", "First Response", "Prediction",
			],
		)
		pred_df.to_csv(out_dir / f"gpqa_predictions{seed_suffix}.tsv", sep="\t", index=False, escapechar="\\")

		processed = batch_start + len(batch_slice)
		print(
			f"GPQA accuracy: {correct} / {processed} = {correct / processed:.4f}",
			end="\r",
			flush=True,
		)

	print()


def evaluate_aime(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool = False,
	seed_suffix: str = "",
) -> None:
	dataset = load_dataset("math-ai/aime25", split="test")
	predictions: List[List[object]] = []
	correct = 0
	log_path = out_dir / f"aime_logs{seed_suffix}.txt"
	prompt_type = args.prompt_type or "aime"

	# Mistral models use different prompt templates
	if "ministral" in args.base_model.lower():
		print("Using mistral prompts...")
		prompt_type = prompt_type + "_mistral"

	with log_path.open("w", encoding="utf-8") as log_file:
		log_file.write("AIME Evaluation Log\n")
		log_file.write(f"Base model: {args.base_model}\n")
		if getattr(args, "revision", None):
			log_file.write(f"Revision: {args.revision}\n")
		log_file.write(f"Max new tokens: {args.max_new_tokens}\n")
		log_file.write("------------------------------------------------------------\n\n")

	dataset_list = list(dataset)
	total = len(dataset_list)
	batch_size = args.batch_size

	for batch_start in range(0, total, batch_size):
		batch_slice = dataset_list[batch_start : batch_start + batch_size]

		# Phase A: Prepare prompts
		batch_prompts = []
		batch_sp = []
		batch_meta = []
		for i, example in enumerate(batch_slice):
			idx = batch_start + i
			problem = example["problem"]
			answer = str(example["answer"])
			system_prompt, prompt = get_prompt(prompt_type, problem)
			messages = build_messages(system_prompt, prompt)
			sampling_params = build_sampling_params(
				max_tokens=args.max_new_tokens,
				temperature=args.temperature,
				top_p=args.top_p,
				top_k=args.top_k,
				repetition_penalty=args.repetition_penalty,
				seed=args.seed + idx,
				do_sample=args.do_sample,
			)
			batch_prompts.append(messages)
			batch_sp.append(sampling_params)
			batch_meta.append({
				"idx": idx, "problem": problem, "answer": answer,
				"system_prompt": system_prompt, "prompt": prompt,
			})

		# Phase B: Primary batch generation
		batch_results = batch_chat_with_vllm(llm, batch_prompts, batch_sp, log_path=log_path, enable_thinking=enable_thinking)

		# Phase C: Score, log, append predictions
		for i, (response, num_tokens, finish_reason) in enumerate(batch_results):
			meta = batch_meta[i]
			idx = meta["idx"]
			problem = meta["problem"]
			answer = meta["answer"]

			predicted_answer, parse_error = extract_answer_from_response(response)
			if len(predicted_answer) > 0 and predicted_answer[-1] == ".":
				predicted_answer = predicted_answer[:-1]
			result = 0
			if not parse_error and predicted_answer:
				if "\mbox{" in answer:
					answer = answer.split("\mbox{")[0].strip()
				if grade_answer(predicted_answer, answer):
					result = 1
					correct += 1
			else:
				predicted_answer = ""

			with log_path.open("a", encoding="utf-8") as log_file:
				log_file.write(f"Problem {idx}\n\n{problem}\n\n")
				log_file.write(f"Primary response:\n{response}\n\n")
				log_file.write(f"Primary finish reason: {finish_reason}\n")
				log_file.write(f"Primary tokens: {num_tokens}\n")
				log_file.write(f"Ground truth: {answer}\n")
				log_file.write(f"Predicted: {predicted_answer}\n")
				log_file.write(f"Result: {result}\n")
				log_file.write("------------------------------------------------------------\n\n")

			predictions.append([
				problem, answer, args.max_new_tokens,
				result, int(parse_error), response, num_tokens, predicted_answer,
			])

		pred_df = pd.DataFrame(
			predictions,
			columns=[
				"Problem", "Answer", "Budget", "Result",
				"Error", "First Response", "Tokens", "Prediction",
			],
		)
		pred_df.to_csv(out_dir / f"aime_predictions{seed_suffix}.tsv", sep="\t", index=False, escapechar="\\")

		processed = batch_start + len(batch_slice)
		print(
			f"AIME accuracy: {correct} / {processed} = {correct / processed:.4f}",
			end="\r",
			flush=True,
		)

	print()


def evaluate_hmmt(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool = False,
	seed_suffix: str = "",
) -> None:
	ds_feb25 = load_dataset("MathArena/hmmt_feb_2025", split="train")
	ds_nov25 = load_dataset("MathArena/hmmt_nov_2025", split="train")
	ds_feb26 = load_dataset("MathArena/hmmt_feb_2026", split="train")
	dataset = concatenate_datasets([ds_feb25, ds_nov25, ds_feb26])
	predictions: List[List[object]] = []
	correct = 0
	log_path = out_dir / f"hmmt_logs{seed_suffix}.txt"
	prompt_type = args.prompt_type or "aime"

	# Mistral models use different prompt templates
	if "ministral" in args.base_model.lower():
		print("Using mistral prompts...")
		prompt_type = prompt_type + "_mistral"

	with log_path.open("w", encoding="utf-8") as log_file:
		log_file.write("HMMT Evaluation Log\n")
		log_file.write(f"Base model: {args.base_model}\n")
		if getattr(args, "revision", None):
			log_file.write(f"Revision: {args.revision}\n")
		log_file.write(f"Max new tokens: {args.max_new_tokens}\n")
		log_file.write("------------------------------------------------------------\n\n")

	dataset_list = list(dataset)
	total = len(dataset_list)
	batch_size = args.batch_size

	for batch_start in range(0, total, batch_size):
		batch_slice = dataset_list[batch_start : batch_start + batch_size]

		# Phase A: Prepare prompts
		batch_prompts = []
		batch_sp = []
		batch_meta = []
		for i, example in enumerate(batch_slice):
			idx = batch_start + i
			problem = example["problem"]
			answer = str(example["answer"])
			system_prompt, prompt = get_prompt(prompt_type, problem)
			messages = build_messages(system_prompt, prompt)
			sampling_params = build_sampling_params(
				max_tokens=args.max_new_tokens,
				temperature=args.temperature,
				top_p=args.top_p,
				top_k=args.top_k,
				repetition_penalty=args.repetition_penalty,
				seed=args.seed + idx,
				do_sample=args.do_sample,
			)
			batch_prompts.append(messages)
			batch_sp.append(sampling_params)
			batch_meta.append({
				"idx": idx, "problem": problem, "answer": answer,
				"system_prompt": system_prompt, "prompt": prompt,
			})

		# Phase B: Primary batch generation
		batch_results = batch_chat_with_vllm(llm, batch_prompts, batch_sp, log_path=log_path, enable_thinking=enable_thinking)

		# Phase C: Score, log, append predictions
		for i, (response, num_tokens, finish_reason) in enumerate(batch_results):
			meta = batch_meta[i]
			idx = meta["idx"]
			problem = meta["problem"]
			answer = meta["answer"]

			predicted_answer, parse_error = extract_answer_from_response(response)
			if len(predicted_answer) > 0 and predicted_answer[-1] == ".":
				predicted_answer = predicted_answer[:-1]
			result = 0
			if not parse_error and predicted_answer:
				if "\mbox{" in answer:
					answer = answer.split("\mbox{")[0].strip()
				if grade_answer(predicted_answer, answer):
					result = 1
					correct += 1
			else:
				predicted_answer = ""

			with log_path.open("a", encoding="utf-8") as log_file:
				log_file.write(f"Problem {idx}\n\n{problem}\n\n")
				log_file.write(f"Primary response:\n{response}\n\n")
				log_file.write(f"Primary finish reason: {finish_reason}\n")
				log_file.write(f"Primary tokens: {num_tokens}\n")
				log_file.write(f"Ground truth: {answer}\n")
				log_file.write(f"Predicted: {predicted_answer}\n")
				log_file.write(f"Result: {result}\n")
				log_file.write("------------------------------------------------------------\n\n")

			predictions.append([
				problem, answer, args.max_new_tokens,
				result, int(parse_error), response, num_tokens, predicted_answer,
			])

		pred_df = pd.DataFrame(
			predictions,
			columns=[
				"Problem", "Answer", "Budget", "Result",
				"Error", "First Response", "Tokens", "Prediction",
			],
		)
		pred_df.to_csv(out_dir / f"hmmt_predictions{seed_suffix}.tsv", sep="\t", index=False, escapechar="\\")

		processed = batch_start + len(batch_slice)
		print(
			f"HMMT accuracy: {correct} / {processed} = {correct / processed:.4f}",
			end="\r",
			flush=True,
		)

	print()


OPTION_LETTERS = ["A", "B", "C", "D", "E", "F", "G", "H", "I", "J"]
EXCLUDED_DISCIPLINES = {"Science", "Engineering"}


def evaluate_supergpqa(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool = False,
	seed_suffix: str = "",
) -> None:
	raw_dataset = load_dataset("m-a-p/SuperGPQA", split="train")
	dataset = raw_dataset.filter(
		lambda x: x["difficulty"] == "hard" and x["discipline"] not in EXCLUDED_DISCIPLINES
	)
	predictions: List[List[object]] = []

	correct = 0
	log_path = out_dir / f"supergpqa_logs{seed_suffix}.txt"
	prompt_type = args.prompt_type or "gpqa"

	# Mistral models use different prompt templates
	if "ministral" in args.base_model.lower():
		print("Using mistral prompts...")
		prompt_type = prompt_type + "_mistral"

	with log_path.open("w", encoding="utf-8") as log_file:
		log_file.write("SuperGPQA Evaluation Log\n")
		log_file.write(f"Base model: {args.base_model}\n")
		if getattr(args, "revision", None):
			log_file.write(f"Revision: {args.revision}\n")
		log_file.write(f"Max new tokens: {args.max_new_tokens}\n")
		log_file.write("------------------------------------------------------------\n\n")

	dataset_list = list(dataset)
	total = len(dataset_list)
	print(f"SuperGPQA: {total} problems after filtering (hard, excl. Science & Engineering)")
	batch_size = args.batch_size

	for batch_start in range(0, total, batch_size):
		batch_slice = dataset_list[batch_start : batch_start + batch_size]

		# Phase A: Prepare prompts
		batch_prompts = []
		batch_sp = []
		batch_meta = []
		for i, example in enumerate(batch_slice):
			idx = batch_start + i
			discipline = example["discipline"]
			question = example["question"]
			correct_answer = example["answer"]
			gold_letter = example["answer_letter"]
			options = example["options"]
			num_options = len(options)
			valid_letters = OPTION_LETTERS[:num_options]

			options_str = "\n".join(f"{OPTION_LETTERS[j]}. {options[j]}" for j in range(num_options))
			letters_str = ", ".join(valid_letters)
			question_full = f"Question: {question}\nOptions:\n{options_str}\nProvide your reasoning and then select the correct option ({letters_str}). Return the final answer option letter in the latex boxed format"

			system_prompt, prompt = get_prompt(prompt_type, question_full)
			messages = build_messages(system_prompt, prompt)
			sampling_params = build_sampling_params(
				max_tokens=args.max_new_tokens,
				temperature=args.temperature,
				top_p=args.top_p,
				top_k=args.top_k,
				repetition_penalty=args.repetition_penalty,
				seed=args.seed + idx,
				do_sample=args.do_sample,
			)
			batch_prompts.append(messages)
			batch_sp.append(sampling_params)
			batch_meta.append({
				"idx": idx, "discipline": discipline, "question_full": question_full,
				"correct_answer": correct_answer, "gold_letter": gold_letter,
				"valid_letters": valid_letters,
				"system_prompt": system_prompt, "prompt": prompt,
			})

		# Phase B: Primary batch generation
		batch_results = batch_chat_with_vllm(llm, batch_prompts, batch_sp, log_path=log_path, enable_thinking=enable_thinking)

		# Phase C: Score, log, append predictions
		for i, (response, num_tokens, finish_reason) in enumerate(batch_results):
			meta = batch_meta[i]
			idx = meta["idx"]
			question_full = meta["question_full"]
			correct_answer = meta["correct_answer"]
			gold_letter = meta["gold_letter"]
			discipline = meta["discipline"]
			valid_letters = meta["valid_letters"]

			predicted_answer, potential_ans, parse_error = extract_supergpqa_answer_from_response(response, valid_letters)

			result = 0

			if predicted_answer not in valid_letters:
				if potential_ans.lower() == correct_answer.lower():
					result = 1
					correct += 1
					predicted_answer = potential_ans
				else:
					with log_path.open("a", encoding="utf-8") as log_file:
						log_file.write("OPTION NOT PREDICTED: " + str(predicted_answer) + "\n\n")
					parse_error = 1
					predicted_answer = "FAILED TO PARSE!"
			else:
				if not parse_error and predicted_answer:
					if predicted_answer == gold_letter:
						result = 1
						correct += 1
				else:
					predicted_answer = "FAILED TO PARSE!"

			with log_path.open("a", encoding="utf-8") as log_file:
				log_file.write(f"Problem {idx}\n\n{question_full}\n\n")
				log_file.write(f"Primary response:\n{response}\n\n")
				log_file.write(f"Primary finish reason: {finish_reason}\n")
				log_file.write(f"Primary tokens: {num_tokens}\n")
				log_file.write(f"Ground truth: {correct_answer}\n")
				log_file.write(f"Predicted: {predicted_answer}\n")
				log_file.write(f"Result: {result}\n")
				log_file.write("------------------------------------------------------------\n\n")

			predictions.append([
				question_full, correct_answer, discipline, args.max_new_tokens,
				result, int(parse_error), response, predicted_answer,
			])

		pred_df = pd.DataFrame(
			predictions,
			columns=[
				"Problem", "Answer", "Domain", "Budget", "Result",
				"Error", "First Response", "Prediction",
			],
		)
		pred_df.to_csv(out_dir / f"supergpqa_predictions{seed_suffix}.tsv", sep="\t", index=False, escapechar="\\")

		processed = batch_start + len(batch_slice)
		print(
			f"SuperGPQA accuracy: {correct} / {processed} = {correct / processed:.4f}",
			end="\r",
			flush=True,
		)

	print()


MMLUPRO_CATEGORIES = {"computer science", "engineering"}


def evaluate_mmlupro(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool = False,
	seed_suffix: str = "",
) -> None:
	raw_dataset = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
	dataset = raw_dataset.filter(
		lambda x: x["category"] in MMLUPRO_CATEGORIES
	)
	predictions: List[List[object]] = []

	correct = 0
	log_path = out_dir / f"mmlupro_logs{seed_suffix}.txt"
	prompt_type = args.prompt_type or "gpqa"

	# Mistral models use different prompt templates
	if "ministral" in args.base_model.lower():
		print("Using mistral prompts...")
		prompt_type = prompt_type + "_mistral"

	with log_path.open("w", encoding="utf-8") as log_file:
		log_file.write("MMLU-Pro Evaluation Log\n")
		log_file.write(f"Base model: {args.base_model}\n")
		if getattr(args, "revision", None):
			log_file.write(f"Revision: {args.revision}\n")
		log_file.write(f"Max new tokens: {args.max_new_tokens}\n")
		log_file.write("------------------------------------------------------------\n\n")

	dataset_list = list(dataset)
	total = len(dataset_list)
	print(f"MMLU-Pro: {total} problems after filtering (computer science & engineering)")
	batch_size = args.batch_size

	for batch_start in range(0, total, batch_size):
		batch_slice = dataset_list[batch_start : batch_start + batch_size]

		# Phase A: Prepare prompts
		batch_prompts = []
		batch_sp = []
		batch_meta = []
		for i, example in enumerate(batch_slice):
			idx = batch_start + i
			category = example["category"]
			question = example["question"]
			gold_letter = example["answer"]
			options = example["options"]
			num_options = len(options)
			valid_letters = OPTION_LETTERS[:num_options]

			options_str = "\n".join(f"{OPTION_LETTERS[j]}. {options[j]}" for j in range(num_options))
			letters_str = ", ".join(valid_letters)
			question_full = f"Question: {question}\nOptions:\n{options_str}\nProvide your reasoning and then select the correct option ({letters_str}). Return the final answer option letter in the latex boxed format"

			system_prompt, prompt = get_prompt(prompt_type, question_full)
			messages = build_messages(system_prompt, prompt)
			sampling_params = build_sampling_params(
				max_tokens=args.max_new_tokens,
				temperature=args.temperature,
				top_p=args.top_p,
				top_k=args.top_k,
				repetition_penalty=args.repetition_penalty,
				seed=args.seed + idx,
				do_sample=args.do_sample,
			)
			batch_prompts.append(messages)
			batch_sp.append(sampling_params)
			batch_meta.append({
				"idx": idx, "category": category, "question_full": question_full,
				"gold_letter": gold_letter, "valid_letters": valid_letters,
				"system_prompt": system_prompt, "prompt": prompt,
			})

		# Phase B: Primary batch generation
		batch_results = batch_chat_with_vllm(llm, batch_prompts, batch_sp, log_path=log_path, enable_thinking=enable_thinking)

		# Phase C: Score, log, append predictions
		for i, (response, num_tokens, finish_reason) in enumerate(batch_results):
			meta = batch_meta[i]
			idx = meta["idx"]
			question_full = meta["question_full"]
			gold_letter = meta["gold_letter"]
			category = meta["category"]
			valid_letters = meta["valid_letters"]

			predicted_answer, potential_ans, parse_error = extract_supergpqa_answer_from_response(response, valid_letters)

			result = 0

			if predicted_answer not in valid_letters:
				with log_path.open("a", encoding="utf-8") as log_file:
					log_file.write("OPTION NOT PREDICTED: " + str(predicted_answer) + "\n\n")
				parse_error = 1
				predicted_answer = "FAILED TO PARSE!"
			else:
				if not parse_error and predicted_answer:
					if predicted_answer == gold_letter:
						result = 1
						correct += 1
				else:
					predicted_answer = "FAILED TO PARSE!"

			with log_path.open("a", encoding="utf-8") as log_file:
				log_file.write(f"Problem {idx}\n\n{question_full}\n\n")
				log_file.write(f"Primary response:\n{response}\n\n")
				log_file.write(f"Primary finish reason: {finish_reason}\n")
				log_file.write(f"Primary tokens: {num_tokens}\n")
				log_file.write(f"Ground truth: {gold_letter}\n")
				log_file.write(f"Predicted: {predicted_answer}\n")
				log_file.write(f"Result: {result}\n")
				log_file.write("------------------------------------------------------------\n\n")

			predictions.append([
				question_full, gold_letter, category, args.max_new_tokens,
				result, int(parse_error), response, predicted_answer,
			])

		pred_df = pd.DataFrame(
			predictions,
			columns=[
				"Problem", "Answer", "Domain", "Budget", "Result",
				"Error", "First Response", "Prediction",
			],
		)
		pred_df.to_csv(out_dir / f"mmlupro_predictions{seed_suffix}.tsv", sep="\t", index=False, escapechar="\\")

		processed = batch_start + len(batch_slice)
		print(
			f"MMLU-Pro accuracy: {correct} / {processed} = {correct / processed:.4f}",
			end="\r",
			flush=True,
		)

	print()



def run_benchmarks(
	llm: LLM,
	tokenizer: AutoTokenizer,
	args: argparse.Namespace,
	out_dir: Path,
	enable_thinking: bool,
	seed_suffix: str = "",
) -> None:
	if args.data == "gpqa":
		evaluate_gpqa(llm, tokenizer, args, out_dir, enable_thinking=enable_thinking, seed_suffix=seed_suffix)
	elif args.data == "aime":
		evaluate_aime(llm, tokenizer, args, out_dir, enable_thinking=enable_thinking, seed_suffix=seed_suffix)
	elif args.data == "hmmt":
		evaluate_hmmt(llm, tokenizer, args, out_dir, enable_thinking=enable_thinking, seed_suffix=seed_suffix)
	elif args.data == "supergpqa":
		evaluate_supergpqa(llm, tokenizer, args, out_dir, enable_thinking=enable_thinking, seed_suffix=seed_suffix)
	elif args.data == "mmlupro":
		evaluate_mmlupro(llm, tokenizer, args, out_dir, enable_thinking=enable_thinking, seed_suffix=seed_suffix)


def _discover_benchmarks(out_dir: Path, seeds: List[int]) -> List[str]:
	prefixes = set()
	for seed in seeds:
		for tsv in out_dir.glob(f"*_predictions_seed-{seed}.tsv"):
			prefix = tsv.name.rsplit(f"_predictions_seed-{seed}.tsv", 1)[0]
			prefixes.add(prefix)
	return sorted(prefixes)


def generate_seed_summary(
	out_dir: Path,
	seeds: List[int],
	benchmarks: List[str],
	discover: bool = False,
) -> None:
	if discover:
		benchmarks = _discover_benchmarks(out_dir, seeds)
	summary_path = out_dir / "seed_summary.txt"
	with summary_path.open("w", encoding="utf-8") as f:
		f.write("Seed Averaging Summary\n")
		f.write(f"Seeds: {seeds}\n")
		f.write("=" * 60 + "\n\n")

		for bench in benchmarks:
			per_seed_accuracies = []
			for seed in seeds:
				tsv_path = out_dir / f"{bench}_predictions_seed-{seed}.tsv"
				if not tsv_path.exists():
					f.write(f"WARNING: {tsv_path.name} not found, skipping.\n")
					continue
				df = pd.read_csv(tsv_path, sep="\t")
				acc = df["Result"].mean()
				per_seed_accuracies.append(acc)
				f.write(f"  {bench} seed={seed}: accuracy={acc:.4f} ({acc*100:.2f}%)\n")

			if per_seed_accuracies:
				arr = np.array(per_seed_accuracies)
				f.write(f"\n  {bench} across {len(arr)} seeds:\n")
				f.write(f"    Mean:   {arr.mean():.4f} ({arr.mean()*100:.2f}%)\n")
				f.write(f"    Median: {np.median(arr):.4f} ({np.median(arr)*100:.2f}%)\n")
				f.write(f"    Std:    {arr.std(ddof=1):.4f} ({arr.std(ddof=1)*100:.2f}%)\n")
			f.write("\n")

	print(f"Seed summary written to {summary_path}")


def main(argv: Optional[Iterable[str]] = None) -> None:
	args = parse_args(argv)
	device = resolve_device(args.device)
	dtype = select_dtype(args.precision, device)
	seed_everything(args.seed)

	gpu_count = available_gpu_count()
	print("GPU Count: ", gpu_count)
	model_lower = args.base_model.lower()
	enable_thinking = "nemotron" in model_lower or "qwen3" in model_lower or "gemma-4" in model_lower
	if "ministral" in args.base_model.lower():
		if "14b" in args.base_model.lower():
			args.temperature = 1.0
		else:
			args.temperature = 0.7
	if "gemma-4" in model_lower:
		args.temperature = 1.0
		args.top_p = 0.95
		args.top_k = 64

	if args.revision:
		parent_out_dir = ensure_revision_output_directory(args)

		for rev in args.revision:
			print(f"\n{'=' * 60}")
			print(f"Evaluating revision: {rev}")
			print(f"{'=' * 60}\n")

			revision_out_dir = parent_out_dir / rev
			revision_out_dir.mkdir(parents=True, exist_ok=True)

			tokenizer = load_tokenizer(args.base_model, revision=rev)
			model_location = args.base_model

			llm_kwargs = {
				"model": model_location,
				"tokenizer": model_location,
				"dtype": dtype_to_vllm_string(dtype),
				"trust_remote_code": True,
				"tensor_parallel_size": max(gpu_count, 1),
				"revision": rev,
				"tokenizer_revision": rev,
			}

			if "nvidia" in model_location.lower():
				llm_kwargs["mamba_ssm_cache_dtype"] = "float32"
			if "ministral" in args.base_model.lower():
				llm_kwargs["tokenizer_mode"] = "mistral"
				llm_kwargs["config_format"] = "mistral"
				llm_kwargs["load_format"] = "mistral"
			if "gemma-4" in model_location.lower():
				llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

			llm = LLM(**llm_kwargs)

			if args.average_seeds:
				for seed in AVERAGE_SEEDS:
					print(f"\n{'=' * 60}")
					print(f"Running revision {rev} with seed: {seed}")
					print(f"{'=' * 60}\n")
					args.seed = seed
					seed_everything(seed)
					run_benchmarks(llm, tokenizer, args, revision_out_dir, enable_thinking, seed_suffix=f"_seed-{seed}")
				generate_seed_summary(revision_out_dir, AVERAGE_SEEDS, [args.data])
			else:
				run_benchmarks(llm, tokenizer, args, revision_out_dir, enable_thinking)

			del llm
			if torch.cuda.is_available():
				torch.cuda.empty_cache()

	else:
		out_dir = ensure_output_directory(args)
		tokenizer = load_tokenizer(args.base_model)
		model_location = args.base_model

		llm_kwargs = {
			"model": model_location,
			"tokenizer": model_location,
			"dtype": dtype_to_vllm_string(dtype),
			"trust_remote_code": True,
			"tensor_parallel_size": max(gpu_count, 1),
		}

		if "nvidia" in model_location.lower():
			llm_kwargs["mamba_ssm_cache_dtype"] = "float32"
		if "ministral" in args.base_model.lower():
			llm_kwargs["tokenizer_mode"] = "mistral"
			llm_kwargs["config_format"] = "mistral"
			llm_kwargs["load_format"] = "mistral"
		if "gemma-4" in model_location.lower():
			llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}

		llm = LLM(**llm_kwargs)

		if args.average_seeds:
			for seed in AVERAGE_SEEDS:
				print(f"\n{'=' * 60}")
				print(f"Running with seed: {seed}")
				print(f"{'=' * 60}\n")
				args.seed = seed
				seed_everything(seed)
				run_benchmarks(llm, tokenizer, args, out_dir, enable_thinking, seed_suffix=f"_seed-{seed}")
			generate_seed_summary(out_dir, AVERAGE_SEEDS, [args.data])
		else:
			run_benchmarks(llm, tokenizer, args, out_dir, enable_thinking)


if __name__ == "__main__":
	main()
