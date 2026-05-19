def _wrap_usaco_problem(params):
	if params and "[BEGIN PROBLEM]" in params:
		return params
	return f"""Please reply with a Python 3 solution to the below problem. Make sure to wrap your code in '```python' and '```' Markdown
delimiters, and include exactly one block of code with the entire solution
(in the final code step).
Reason through the problem and:
1. Restate the problem in plain English
2. Conceptualize a solution first in plain English
3. Write a pseudocode solution
4. Output the final Python solution with your solution steps in comments.
No outside libraries are allowed.

[BEGIN PROBLEM]
{params}
[END PROBLEM]"""


def get_prompt(prompt_type="basic", params=None):
	sys_prompt = ""
	prompt = ""

	if prompt_type == "lcbpro":
		sys_prompt = "You are a helpful and harmless assistant."
		prompt = f"""You are a competitive programmer. You will be given a problem statement, please implement solution in C++. The execution time and memory limit are also stated in the statement so be aware of the complexity of the program. Please wrap the code in ```cpp and ``` so that it is properly formatted.

{params}"""

	elif prompt_type == "lcbpro_mistral":
		sys_prompt = """# HOW YOU SHOULD THINK AND ANSWER

First draft your thinking process (inner monologue) until you arrive at a response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in the same language as the input.

Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a self-contained response."""
		prompt = f"""You are a competitive programmer. You will be given a problem statement, please implement solution in C++. The execution time and memory limit are also stated in the statement so be aware of the complexity of the program. Please wrap the code in ```cpp and ``` so that it is properly formatted.

{params}"""

	elif prompt_type == "usaco":
		sys_prompt = "You are a helpful and harmless assistant."
		prompt = _wrap_usaco_problem(params)

	elif prompt_type == "usaco_mistral":
		sys_prompt = """# HOW YOU SHOULD THINK AND ANSWER

First draft your thinking process (inner monologue) until you arrive at a response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in the same language as the input.

Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a self-contained response."""
		prompt = _wrap_usaco_problem(params)

	elif prompt_type == "gpqa":
		sys_prompt = "You are a helpful and harmless assistant. Provide the final answer option letter inside \\boxed{} tags."
		prompt = f"""Solve the following problem:

{params}"""

	elif prompt_type == "gpqa_mistral":
		sys_prompt = """# HOW YOU SHOULD THINK AND ANSWER

First draft your thinking process (inner monologue) until you arrive at a response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in the same language as the input.

Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a self-contained response. Provide the final answer option letter in latex boxed format."""
		prompt = f"""Solve the following problem:

{params}"""
	
	elif prompt_type == "aime":
		sys_prompt = "You are a helpful and harmless assistant. Provide the final answer inside \\boxed{} tags."
		prompt = f"""Solve the following problem:

{params}

Please provide the final answer inside \\boxed{{}} tags."""

	elif prompt_type == "aime_mistral":
		sys_prompt = """# HOW YOU SHOULD THINK AND ANSWER

First draft your thinking process (inner monologue) until you arrive at a response. Format your response using Markdown, and use LaTeX for any mathematical equations. Write both your thoughts and the response in the same language as the input.

Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, like working through an exercise on scratch paper. Be as casual and as long as you want until you are confident to generate the response to the user.[/THINK]Here, provide a self-contained response. Provide the final answer in latex boxed format."""
		prompt = f"""Solve the following problem:

{params}"""
		
	return sys_prompt, prompt