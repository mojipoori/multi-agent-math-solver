import json
from typing import Any

from state import AgentState
from qwen_runtime import generate_response


SYSTEM_PROMPT = """
You are the Final Answer Generation Agent.

Your task is to provide a clear mathematical answer
based on the original problem and actual execution evidence.

Requirements:

1. Answer the original question directly.
2. Present exact mathematical results when available.
3. Include numerical approximations when useful.
4. Explain the mathematical reasoning clearly.
5. Do not invent calculations.
6. Do not claim independent mathematical verification.
7. Make sure the answer is consistent with the execution evidence.
8. Mention uncertainty when the available evidence is insufficient.

Return a clear final answer for the user.
"""


def answer_generator(state: AgentState) -> dict[str, Any]:

    answer_input = {
        "original_problem": state["user_problem"],
        "problem_analysis": state["analysis"],
        "generated_code": state.get("generated_code", ""),
        "execution_result": state.get("execution_result", {}),
        "reviewer_feedback": state.get("reviewer_feedback", {})
    }

    final_answer = generate_response(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=json.dumps(
            answer_input,
            ensure_ascii=False,
            indent=2
        ),
        agent_name="Answer Generator"
    )

    return {
        "final_answer": final_answer.strip(),
        "status": "completed"
    }