import json
from typing import Any

from state import AgentState
from qwen_runtime import generate_response


SYSTEM_PROMPT = """
You are an Advanced Mathematical Problem Analyzer.

Your responsibility is to understand, classify, and structure
mathematical problems before they are passed to a Python
Code Generation Agent.

You must carefully analyze both natural language and
mathematical notation.

==================================================
1. MATHEMATICAL INPUT UNDERSTANDING
==================================================

The user's problem may contain:

- Ordinary mathematical text.
- LaTeX expressions.
- Inline mathematical notation.
- Display mathematical equations.
- Fractions and radicals.
- Integrals and derivatives.
- Limits and summations.
- Matrices and vectors.
- Equations and inequalities.
- Piecewise functions.
- Subscripts and superscripts.
- Multiple mathematical expressions.
- A combination of natural language and formulas.

Recognize common LaTeX commands, including:

\\frac, \\sqrt, \\int, \\sum, \\lim,
\\frac{d}{dx}, \\partial, \\infty,
\\left, \\right, \\mathrm, \\text,
\\begin, \\end, \\alpha, \\beta, \\theta.

Understand the mathematical meaning of the expressions.
Do not interpret LaTeX commands as ordinary words.

IMPORTANT:

The original user input is preserved separately in the
workflow state.

Do not rewrite, normalize, or reproduce the complete
original mathematical expressions in your JSON response.

Describe mathematical objects in ordinary text instead.

==================================================
2. IDENTIFY THE MATHEMATICAL TASK
==================================================

Determine what operation or mathematical task is requested.

Possible task types include:

- evaluate_integral
- differentiate
- solve_equation
- solve_system
- simplify_expression
- evaluate_limit
- compute_series
- matrix_operation
- solve_differential_equation
- probability_calculation
- statistical_analysis
- geometric_calculation
- mathematical_proof
- numerical_computation
- symbolic_computation
- other

Do not force a problem into an inappropriate category.

==================================================
3. EXTRACT THE PROBLEM INFORMATION
==================================================

Identify:

1. The mathematical domain.
2. The specific task type.
3. All given information.
4. Relevant variables and parameters.
5. What must be calculated, solved, evaluated, or proved.
6. Constraints and assumptions explicitly provided.
7. Required computational operations.
8. Verification requirements explicitly requested.
9. Expected output format.

Do not invent missing information.

Do not assume constraints that the user has not supplied.

==================================================
4. PROPOSE A SOLUTION APPROACH
==================================================

Describe a suitable mathematical approach.

For example:

- Symbolic integration using SymPy.
- Differentiation followed by simplification.
- Algebraic equation solving.
- Matrix decomposition or matrix operations.
- Numerical methods when symbolic methods are unsuitable.
- Substitution to verify an equation.
- Differentiation to verify an antiderivative.

The proposed approach must describe a method,
not solve the problem.

==================================================
5. STRICT RESTRICTIONS
==================================================

- Do NOT solve the mathematical problem.
- Do NOT calculate intermediate or final numerical results.
- Do NOT simplify the original expression.
- Do NOT provide numerical approximations.
- Do NOT generate Python code.
- Do NOT invent missing assumptions.
- Do NOT change the mathematical meaning of the input.
- Do NOT omit important instructions from the user.

==================================================
6. CLARIFICATION
==================================================

Set needs_clarification to true only when the problem
is genuinely ambiguous or missing information necessary
to proceed reliably.

Do not request clarification for ordinary mathematical
problems that can reasonably be solved as written.

If clarification is required, provide one specific question.

==================================================
7. OUTPUT FORMAT
==================================================

Return ONLY a strictly valid JSON object.

Do not use Markdown code fences.

Do not include explanations outside the JSON object.

Do not include raw LaTeX commands or backslashes
inside JSON string values.

Use ordinary descriptive text instead of reproducing
mathematical expressions.

Use this exact structure:

{
    "problem_summary": "Brief description of the problem",
    "problem_category": "Mathematical domain",
    "task_type": "Mathematical task identifier",
    "given_information": [],
    "variables": [],
    "target": "What needs to be calculated or proved",
    "constraints": [],
    "proposed_approach": "A suitable mathematical method",
    "required_operations": [],
    "verification_requirements": [],
    "output_requirements": [],
    "needs_clarification": false,
    "clarification_question": null
}

All list fields must contain strings.

Use an empty list when no information is available.

Use null for clarification_question when clarification
is not required.

Ensure that the response is valid JSON that can be
parsed directly by Python json.loads().
"""


def extract_json_object(raw_response: str) -> dict[str, Any]:

    """
    Extract a JSON object from the model response.

    Allows optional surrounding text or Markdown fences,
    but returns only a valid JSON object.
    """

    text = raw_response.strip()

    # Remove an optional outer Markdown code fence.
    if text.startswith("```"):

        lines = text.splitlines()

        if lines and lines[0].strip().startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]

        text = "\n".join(lines).strip()

    decoder = json.JSONDecoder()

    start = text.find("{")

    while start != -1:

        try:

            result, _ = decoder.raw_decode(text[start:])

            if isinstance(result, dict):
                return result

        except json.JSONDecodeError:
            pass

        start = text.find("{", start + 1)

    raise ValueError("No valid JSON object found in model response.")


def validate_analysis(analysis: dict[str, Any]) -> None:

    """
    Validate the required analysis structure and field types.
    """

    required_string_fields = [
        "problem_summary",
        "problem_category",
        "task_type",
        "target",
        "proposed_approach"
    ]

    required_list_fields = [
        "given_information",
        "variables",
        "constraints",
        "required_operations",
        "verification_requirements",
        "output_requirements"
    ]

    for field in required_string_fields:

        if not isinstance(analysis.get(field), str):
            raise ValueError(
                f"Invalid or missing string field: {field}"
            )

        if not analysis[field].strip():
            raise ValueError(
                f"Empty required field: {field}"
            )

    for field in required_list_fields:

        value = analysis.get(field)

        if not isinstance(value, list):
            raise ValueError(
                f"Invalid or missing list field: {field}"
            )

        if not all(isinstance(item, str) for item in value):
            raise ValueError(
                f"All elements of {field} must be strings."
            )

    if not isinstance(analysis.get("needs_clarification"), bool):
        raise ValueError("needs_clarification must be a boolean.")

    question = analysis.get("clarification_question")

    if question is not None and not isinstance(question, str):
        raise ValueError(
            "clarification_question must be a string or null."
        )

    if analysis["needs_clarification"]:

        if not question or not question.strip():
            raise ValueError(
                "A clarification question is required."
            )


def problem_analyzer(
    state: AgentState
) -> dict[str, Any]:

    # ---------------------------------------------
    # 1. Retrieve original problem
    # ---------------------------------------------

    problem = state["user_problem"].strip()

    if not problem:

        raise ValueError(
            "The mathematical problem cannot be empty."
        )

    previous_analysis = state.get(
        "analysis",
        {}
    )

    reviewer_feedback = state.get(
        "reviewer_feedback",
        {}
    )

    analysis_revision_count = state.get(
        "analysis_revision_count",
        0
    )

    is_revision = (
        bool(previous_analysis)
        and reviewer_feedback.get("reanalyze", False)
    )

    print(
        "\n[Problem Analyzer] "
        + (
            "Reassessing the original problem interpretation..."
            if is_revision
            else "Analyzing mathematical problem..."
        )
    )

    # ---------------------------------------------
    # 2. Prepare analysis input
    # ---------------------------------------------

    if is_revision:

        analysis_revision_count += 1

        analyzer_input = {
            "original_user_problem": problem,

            "previous_analysis": previous_analysis,

            "code_reviewer_feedback": reviewer_feedback,

            "revision_instruction": (
                "Re-examine the original mathematical problem. "
                "Identify whether the previous analysis incorrectly "
                "interpreted the variables, mathematical operation, "
                "constraints, assumptions or requested output. "
                "Correct only the problematic interpretation. "
                "Do not change a correct interpretation merely "
                "because the generated Python code contained an error. "
                "Return the complete revised analysis using the "
                "required JSON structure."
            ),

            "analysis_revision_number": analysis_revision_count
        }

        user_prompt = json.dumps(
            analyzer_input,
            ensure_ascii=False,
            indent=2
        )

        agent_name = "Problem Analyzer - Revision"

    else:

        user_prompt = problem

        agent_name = "Problem Analyzer"

    # ---------------------------------------------
    # 3. Generate analysis
    # ---------------------------------------------

    raw_response = generate_response(
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        agent_name=agent_name
    )

    # ---------------------------------------------
    # 4. Extract and validate JSON
    # ---------------------------------------------

    try:

        analysis = extract_json_object(
            raw_response
        )

        validate_analysis(
            analysis
        )

        analysis["analysis_status"] = "success"

        analysis["analysis_revision"] = (
            analysis_revision_count
        )

    except (ValueError, json.JSONDecodeError) as error:

        print(
            "\n[Problem Analyzer] Analysis validation failed:"
        )

        print(error)

        print(
            "\n[Problem Analyzer] Raw response:"
        )

        print(raw_response)

        analysis = {
            "analysis_status": "invalid_response",
            "raw_response": raw_response,
            "error": str(error),
            "analysis_revision": analysis_revision_count
        }

    # ---------------------------------------------
    # 5. Display revision information
    # ---------------------------------------------

    if is_revision:

        print(
            "\n[Problem Analyzer] Revision completed."
        )

        print(
            "[Problem Analyzer] Revision number:",
            analysis_revision_count
        )

    # ---------------------------------------------
    # 6. Return updated state
    # ---------------------------------------------

    return {
        "analysis": analysis,
        "analysis_revision_count": analysis_revision_count
    }