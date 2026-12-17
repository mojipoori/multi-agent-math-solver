from langgraph.graph import StateGraph, START, END

from state import AgentState

from problem_analyzer import problem_analyzer
from implementation_planner import implementation_planner

from documentation_search import (
    documentation_search,
    should_search_documentation
)

from code_generator import code_generator
from execution.executor import python_executor
from code_reviewer import code_reviewer
from answer_generator import answer_generator


# =================================================
# 1. Retry Policy
# =================================================

MAX_PLANNER_REVISIONS = 6
MAX_ANALYSIS_REVISIONS = 2

REPEAT_FAILURE_LIMITS = {
    "API_COMPATIBILITY": 3,
    "API_USAGE": 3,
    "LIBRARY_SELECTION": 3,
    "IMPLEMENTATION_STRATEGY": 4,
    "MATHEMATICAL_LOGIC": 4,
    "PROBLEM_ANALYSIS": 2,
    "PYTHON_SYNTAX": 3,
    "VARIABLE_ERROR": 3,
    "RUNTIME_ERROR": 3,
    "OUTPUT_ERROR": 3,
    "UNKNOWN": 3
}


def get_repeat_failure_limit(category: str) -> int:

    return REPEAT_FAILURE_LIMITS.get(
        category,
        3
    )


# =================================================
# 2. Route after Problem Analysis
# =================================================

def route_after_analysis(state: AgentState):

    analysis = state.get("analysis", {})

    if analysis.get("analysis_status") != "success":

        print(
            "\n[LangGraph] Analysis failed -> Failure Handler"
        )

        return "failure_handler"

    if analysis.get("needs_clarification", False):

        print(
            "\n[LangGraph] Clarification required -> Failure Handler"
        )

        return "failure_handler"

    print(
        "\n[LangGraph] Analysis accepted -> Implementation Planner"
    )

    return "implementation_planner"


# =================================================
# 3. Route after Implementation Planning
# =================================================

def route_after_planning(state: AgentState):

    plan = state.get("implementation_plan", {})

    if plan.get("planning_status") != "success":

        print(
            "\n[LangGraph] Implementation planning failed "
            "-> Failure Handler"
        )

        return "failure_handler"

    if plan.get("needs_clarification", False):

        print(
            "\n[LangGraph] Implementation clarification required "
            "-> Failure Handler"
        )

        return "failure_handler"

    planning_mode = plan.get(
        "planning_mode",
        "initial"
    )

    feedback = state.get(
        "reviewer_feedback",
        {}
    )

    # Initial planning always proceeds through documentation research.
    if planning_mode != "revision":

        print(
            "\n[LangGraph] Initial plan accepted -> Context7"
        )

        return "documentation_search"

    # A revised plan only needs another documentation search
    # when Reviewer or execution evidence requests it.
    needs_documentation = (
        feedback.get("search_documentation", False)
        or should_search_documentation(state)
    )

    if needs_documentation:

        print(
            "\n[LangGraph] Revised plan accepted -> Context7"
        )

        return "documentation_search"

    print(
        "\n[LangGraph] Revised plan accepted. "
        "No additional documentation search required."
    )

    return "code_generator"


# =================================================
# 4. Route after Code Review
# =================================================

def route_after_review(state: AgentState):

    feedback = state.get(
        "reviewer_feedback",
        {}
    )

    decision = feedback.get("decision")

    category = feedback.get(
        "error_category",
        "UNKNOWN"
    )

    same_failure_count = state.get(
        "consecutive_failure_count",
        0
    )

    attempt_count = state.get(
        "attempt_count",
        0
    )

    max_attempts = state.get(
        "max_attempts",
        20
    )

    plan = state.get(
        "implementation_plan",
        {}
    )

    planner_revision_count = plan.get(
        "planning_revision",
        0
    )

    analysis_revision_count = state.get(
        "analysis_revision_count",
        0
    )

    print(
        "\n[LangGraph] Code Review Decision:",
        decision
    )

    print(
        "[LangGraph] Error Category:",
        category
    )

    print(
        "[LangGraph] Same Failure Count:",
        same_failure_count
    )

    # ---------------------------------------------
    # ACCEPT
    # ---------------------------------------------

    if decision == "ACCEPT":

        print(
            "[LangGraph] ACCEPT -> Answer Generator"
        )

        return "answer_generator"

    # ---------------------------------------------
    # STOP or invalid decision
    # ---------------------------------------------

    if decision != "REVISE":

        print(
            "[LangGraph] STOP -> Failure Handler"
        )

        return "failure_handler"

    # ---------------------------------------------
    # Maximum code generation attempts
    # ---------------------------------------------

    if attempt_count >= max_attempts:

        print(
            "[LangGraph] Maximum code generation attempts reached."
        )

        return "failure_handler"

    # ---------------------------------------------
    # Repeated failure detection
    # ---------------------------------------------

    repeat_limit = get_repeat_failure_limit(
        category
    )

    if same_failure_count >= repeat_limit:

        print(
            "\n[LangGraph] Repeated failure threshold reached."
        )

        print(
            "[LangGraph] Consecutive failures:",
            same_failure_count
        )

        print(
            "[LangGraph] Allowed repetitions:",
            repeat_limit
        )

        return "failure_handler"

    # ---------------------------------------------
    # Reanalyze original problem
    # ---------------------------------------------

    if feedback.get("reanalyze", False):

        if analysis_revision_count >= MAX_ANALYSIS_REVISIONS:

            print(
                "[LangGraph] Maximum Problem Analyzer revisions reached."
            )

            return "failure_handler"

        print(
            "\n[LangGraph] Problem interpretation needs revision."
        )

        print(
            "[LangGraph] REVISE -> Problem Analyzer"
        )

        return "problem_analyzer"

    # ---------------------------------------------
    # Decide whether planning must be repeated
    # ---------------------------------------------

    needs_documentation = (
        feedback.get("search_documentation", False)
        or should_search_documentation(state)
    )

    needs_replanning = (
        feedback.get("replan", False)
        or needs_documentation
    )

    # Repeated mathematical logic errors are escalated.
    if (
        category in {
            "MATHEMATICAL_LOGIC",
            "IMPLEMENTATION_STRATEGY"
        }
        and same_failure_count >= 2
    ):

        needs_replanning = True

        print(
            "[LangGraph] Repeated mathematical or strategy error "
            "-> Escalating to Implementation Planner"
        )

    # ---------------------------------------------
    # Implementation Planner revision
    # ---------------------------------------------

    if needs_replanning:

        if planner_revision_count >= MAX_PLANNER_REVISIONS:

            print(
                "[LangGraph] Maximum Implementation Planner "
                "revisions reached."
            )

            return "failure_handler"

        print(
            "[LangGraph] Reassessing implementation strategy "
            "-> Implementation Planner"
        )

        return "implementation_planner"

    # ---------------------------------------------
    # Direct code correction
    # ---------------------------------------------

    print(
        "[LangGraph] Local implementation correction "
        "-> Code Generator"
    )

    return "code_generator"


# =================================================
# 5. Failure Handler
# =================================================

def failure_handler(state: AgentState):

    analysis = state.get("analysis", {})

    plan = state.get("implementation_plan", {})

    reviewer = state.get("reviewer_feedback", {})

    category = reviewer.get(
        "error_category",
        "UNKNOWN"
    )

    same_failure_count = state.get(
        "consecutive_failure_count",
        0
    )

    repeat_limit = get_repeat_failure_limit(
        category
    )

    # ---------------------------------------------
    # Problem Analyzer failure
    # ---------------------------------------------

    if analysis.get("analysis_status") != "success":

        message = (
            "The Problem Analyzer could not produce "
            "a valid structured analysis."
        )

        status = "analysis_failed"

    # ---------------------------------------------
    # Problem clarification
    # ---------------------------------------------

    elif analysis.get("needs_clarification", False):

        message = (
            "Clarification is required: "
            + str(
                analysis.get("clarification_question")
            )
        )

        status = "needs_clarification"

    # ---------------------------------------------
    # Implementation Planner failure
    # ---------------------------------------------

    elif (
        plan
        and plan.get("planning_status") != "success"
    ):

        message = (
            "The Implementation Planner could not produce "
            "a valid implementation plan. "
            + str(plan.get("error", ""))
        )

        status = "planning_failed"

    # ---------------------------------------------
    # Implementation clarification
    # ---------------------------------------------

    elif plan.get("needs_clarification", False):

        message = (
            "Implementation clarification is required: "
            + str(
                plan.get("clarification_question")
            )
        )

        status = "implementation_needs_clarification"

    # ---------------------------------------------
    # Reviewer STOP
    # ---------------------------------------------

    elif reviewer.get("decision") == "STOP":

        message = (
            "The Code Reviewer stopped the workflow. "
            + str(
                reviewer.get("reason", "")
            )
        )

        status = "review_stopped"

    # ---------------------------------------------
    # Repeated identical failures
    # ---------------------------------------------

    elif same_failure_count >= repeat_limit:

        message = (
            "The workflow stopped because the same "
            "failure persisted across multiple attempts. "
            + str(
                reviewer.get("reason", "")
            )
        )

        status = "stagnated"

    # ---------------------------------------------
    # Maximum code generation attempts
    # ---------------------------------------------

    elif state.get("attempt_count", 0) >= state.get(
        "max_attempts",
        20
    ):

        message = (
            "Maximum code generation attempts reached. "
            + str(
                reviewer.get("reason", "")
            )
        )

        status = "max_attempts_reached"

    # ---------------------------------------------
    # General failure
    # ---------------------------------------------

    else:

        message = (
            "The workflow could not complete successfully. "
            + str(
                reviewer.get("reason", "")
            )
        )

        status = "workflow_failed"

    print(
        "\n[LangGraph] Workflow terminated:",
        status
    )

    return {
        "final_answer": message,
        "status": status
    }


# =================================================
# 6. Build Workflow
# =================================================

def build_workflow():

    builder = StateGraph(AgentState)

    # ---------------------------------------------
    # Register nodes
    # ---------------------------------------------

    builder.add_node(
        "problem_analyzer",
        problem_analyzer
    )

    builder.add_node(
        "implementation_planner",
        implementation_planner
    )

    builder.add_node(
        "documentation_search",
        documentation_search
    )

    builder.add_node(
        "code_generator",
        code_generator
    )

    builder.add_node(
        "python_executor",
        python_executor
    )

    builder.add_node(
        "code_reviewer",
        code_reviewer
    )

    builder.add_node(
        "answer_generator",
        answer_generator
    )

    builder.add_node(
        "failure_handler",
        failure_handler
    )

    # =================================================
    # Initial workflow
    # =================================================

    builder.add_edge(
        START,
        "problem_analyzer"
    )

    # =================================================
    # Problem Analysis Routing
    # =================================================

    builder.add_conditional_edges(
        "problem_analyzer",
        route_after_analysis,
        {
            "implementation_planner": "implementation_planner",
            "failure_handler": "failure_handler"
        }
    )

    # =================================================
    # Implementation Planning Routing
    # =================================================

    builder.add_conditional_edges(
        "implementation_planner",
        route_after_planning,
        {
            "documentation_search": "documentation_search",
            "code_generator": "code_generator",
            "failure_handler": "failure_handler"
        }
    )

    # =================================================
    # Context7 Documentation Research
    # =================================================

    builder.add_edge(
        "documentation_search",
        "code_generator"
    )

    # =================================================
    # Code Generation and Execution
    # =================================================

    builder.add_edge(
        "code_generator",
        "python_executor"
    )

    builder.add_edge(
        "python_executor",
        "code_reviewer"
    )

    # =================================================
    # Code Review Routing
    # =================================================

    builder.add_conditional_edges(
        "code_reviewer",
        route_after_review,
        {
            "problem_analyzer": "problem_analyzer",
            "implementation_planner": "implementation_planner",
            "code_generator": "code_generator",
            "answer_generator": "answer_generator",
            "failure_handler": "failure_handler"
        }
    )

    # =================================================
    # Terminal Nodes
    # =================================================

    builder.add_edge(
        "answer_generator",
        END
    )

    builder.add_edge(
        "failure_handler",
        END
    )

    return builder.compile()