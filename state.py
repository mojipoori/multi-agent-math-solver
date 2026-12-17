from typing import Any, TypedDict


class AgentState(TypedDict, total=False):

    # Original mathematical problem
    user_problem: str

    # Problem Analyzer output
    analysis: dict[str, Any]

    # Problem Analyzer revision counter
    analysis_revision_count: int

    # Implementation Planner output
    implementation_plan: dict[str, Any]

    # Context7 documentation retrieval
    documentation_context: str
    documentation_sources: list[dict[str, Any]]
    documentation_search_status: str

    # Generated Python script
    generated_code: str

    # Actual Python execution evidence
    execution_result: dict[str, Any]

    # Code Reviewer feedback
    reviewer_feedback: dict[str, Any]

    # Retry history
    retry_history: list[dict[str, Any]]
    last_failure_fingerprint: str
    consecutive_failure_count: int

    # Final response
    final_answer: str

    # Workflow control
    attempt_count: int
    max_attempts: int

    # Final workflow status
    status: str