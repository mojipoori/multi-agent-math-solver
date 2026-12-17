from workflow import build_workflow


# =================================================
# Application Configuration
# =================================================

MAX_CODE_GENERATION_ATTEMPTS = 20
LANGGRAPH_RECURSION_LIMIT = 200


# =================================================
# 1. Display Problem Analysis
# =================================================

def display_problem_analysis(final_state):

    analysis = final_state.get("analysis", {})

    print("\n" + "=" * 60)
    print("PROBLEM ANALYSIS")
    print("=" * 60)

    if not analysis:
        print("No problem analysis available.")
        return

    for key, value in analysis.items():

        print(f"\n{key.replace('_', ' ').title()}:")

        if isinstance(value, list):

            if not value:
                print("  None")
            else:
                for item in value:
                    print(f"  - {item}")

        else:
            print(value)


# =================================================
# 2. Display Implementation Plan
# =================================================

def display_implementation_plan(final_state):

    plan = final_state.get("implementation_plan", {})

    print("\n" + "=" * 60)
    print("IMPLEMENTATION PLAN")
    print("=" * 60)

    if not plan:
        print("No implementation plan available.")
        return

    print("Planning Status:", plan.get("planning_status", "Unknown"))
    print("Planning Mode:", plan.get("planning_mode", "Unknown"))
    print("Planning Revision:", plan.get("planning_revision", 0))

    if plan.get("planning_status") != "success":

        print(
            "Error:",
            plan.get("error", "No additional information.")
        )
        return

    print("\nImplementation Summary:")
    print(plan.get("implementation_summary", ""))

    # ---------------------------------------------
    # Selected libraries
    # ---------------------------------------------

    print("\nSelected Libraries:")

    libraries = plan.get("selected_libraries", [])

    if not libraries:
        print("  No external libraries selected.")

    for library in libraries:

        print(f"\n  Library: {library.get('name')}")
        print(f"  Import Name: {library.get('import_name')}")
        print(
            "  Installed Version:",
            library.get("installed_version", "Unknown")
        )
        print(f"  Purpose: {library.get('purpose', '')}")

        print("  Required Modules:")

        for module in library.get("required_modules", []):
            print(f"    - {module}")

        print("  Required APIs:")

        for api in library.get("required_apis", []):
            print(f"    - {api}")

    # ---------------------------------------------
    # Documentation questions
    # ---------------------------------------------

    print("\nDocumentation Questions:")

    questions = plan.get("documentation_questions", [])

    if not questions:
        print("  No documentation questions.")

    for question in questions:

        print(
            f"  [{question.get('library', 'Unknown')}] "
            f"{question.get('question', '')}"
        )

    # ---------------------------------------------
    # Implementation steps
    # ---------------------------------------------

    print("\nImplementation Steps:")

    for index, step in enumerate(
        plan.get("implementation_steps", []),
        start=1
    ):
        print(f"  {index}. {step}")

    # ---------------------------------------------
    # Verification strategy
    # ---------------------------------------------

    print("\nVerification Strategy:")

    for item in plan.get("verification_strategy", []):
        print(f"  - {item}")

    # ---------------------------------------------
    # Implementation constraints
    # ---------------------------------------------

    print("\nImplementation Constraints:")

    for item in plan.get("implementation_constraints", []):
        print(f"  - {item}")

    if plan.get("needs_clarification", False):

        print("\nClarification Required:")
        print(plan.get("clarification_question"))


# =================================================
# 3. Display Context7 Documentation Research
# =================================================

def display_documentation_results(final_state):

    print("\n" + "=" * 60)
    print("CONTEXT7 DOCUMENTATION RESEARCH")
    print("=" * 60)

    status = final_state.get(
        "documentation_search_status",
        "not_requested"
    )

    sources = final_state.get(
        "documentation_sources",
        []
    )

    print("Search Status:", status)
    print("Retrieved Sources:", len(sources))

    if not sources:
        print("No documentation sources were retrieved.")
        return

    for index, source in enumerate(sources, start=1):

        print(f"\nSource {index}")

        print("  Library:", source.get("library", "Unknown"))
        print(
            "  Requested Version:",
            source.get("requested_version", "Unknown")
        )
        print("  Title:", source.get("title", "Unknown"))
        print(
            "  Documentation Page:",
            source.get("page_title", "")
        )
        print(
            "  Source Reference:",
            source.get("source", "")
        )
        print("  Type:", source.get("type", "Unknown"))
        print("  Rank:", source.get("rank", "Unknown"))


# =================================================
# 4. Display Generated Python Code
# =================================================

def display_generated_code(final_state):

    print("\n" + "=" * 60)
    print("GENERATED PYTHON CODE")
    print("=" * 60)

    generated_code = final_state.get("generated_code", "")

    if generated_code:
        print(generated_code)
    else:
        print("No code was generated.")


# =================================================
# 5. Display Python Execution Results
# =================================================

def display_execution_results(final_state):

    print("\n" + "=" * 60)
    print("PYTHON EXECUTION RESULTS")
    print("=" * 60)

    execution = final_state.get("execution_result", {})

    if not execution:
        print("No execution results available.")
        return

    print("\n--- STDOUT ---")
    print(execution.get("stdout", ""))

    print("\n--- STDERR ---")
    print(execution.get("stderr", ""))

    print("\n--- EXECUTION METADATA ---")

    print("Exit Code:", execution.get("exit_code"))
    print("Timed Out:", execution.get("timed_out"))
    print("Duration:", execution.get("duration_ms"), "ms")
    print("Output Truncated:", execution.get("output_truncated"))


# =================================================
# 6. Display Code Review
# =================================================

def display_code_review(final_state):

    print("\n" + "=" * 60)
    print("CODE REVIEW")
    print("=" * 60)

    feedback = final_state.get("reviewer_feedback", {})

    if not feedback:
        print("No code review information available.")
        return

    print("Decision:", feedback.get("decision", "Unknown"))
    print("Error Category:", feedback.get("error_category", "Unknown"))
    print("Replan:", feedback.get("replan", False))
    print(
        "Search Documentation:",
        feedback.get("search_documentation", False)
    )
    print("Reanalyze:", feedback.get("reanalyze", False))
    print(
        "Same Failure Count:",
        feedback.get("same_failure_count", 0)
    )

    print("\nReview Details:")

    print(
        feedback.get(
            "review_text",
            feedback.get("reason", "")
        )
    )

    errors = feedback.get("identified_errors", [])

    if errors:

        print("\nIdentified Errors:")

        for error in errors:
            print(f"  - {error}")

    instructions = feedback.get("correction_instructions", [])

    if instructions:

        print("\nCorrection Instructions:")

        for instruction in instructions:
            print(f"  - {instruction}")


# =================================================
# 7. Display Retry History
# =================================================

def display_retry_history(final_state):

    print("\n" + "=" * 60)
    print("RETRY HISTORY")
    print("=" * 60)

    history = final_state.get("retry_history", [])

    if not history:
        print("No retry events recorded.")
        return

    for event in history:

        print(
            f"\nAttempt: {event.get('attempt')}"
        )

        print(
            "  Decision:",
            event.get("decision")
        )

        print(
            "  Error Category:",
            event.get("error_category")
        )

        print(
            "  Consecutive Failures:",
            event.get("consecutive_failure_count")
        )

        print(
            "  Review Summary:",
            event.get("review_summary", "")
        )


# =================================================
# 8. Display Final Answer
# =================================================

def display_final_answer(final_state):

    print("\n" + "=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)

    print(
        final_state.get(
            "final_answer",
            "No final answer available."
        )
    )


# =================================================
# 9. Display Workflow Summary
# =================================================

def display_workflow_summary(final_state):

    plan = final_state.get("implementation_plan", {})

    print("\n" + "=" * 60)
    print("WORKFLOW SUMMARY")
    print("=" * 60)

    print("Final Status:", final_state.get("status", "Unknown"))

    print(
        "Code Generation Attempts:",
        final_state.get("attempt_count", 0)
    )

    print(
        "Maximum Allowed Attempts:",
        final_state.get(
            "max_attempts",
            MAX_CODE_GENERATION_ATTEMPTS
        )
    )

    print(
        "Planner Revisions:",
        plan.get("planning_revision", 0)
    )

    print(
        "Analyzer Revisions:",
        final_state.get("analysis_revision_count", 0)
    )

    print(
        "Consecutive Same Failures:",
        final_state.get("consecutive_failure_count", 0)
    )

    print(
        "Documentation Search Status:",
        final_state.get(
            "documentation_search_status",
            "not_requested"
        )
    )


# =================================================
# 10. Display All Results
# =================================================

def display_results(final_state):

    display_problem_analysis(final_state)

    display_implementation_plan(final_state)

    display_documentation_results(final_state)

    display_generated_code(final_state)

    display_execution_results(final_state)

    display_code_review(final_state)

    display_retry_history(final_state)

    display_final_answer(final_state)

    display_workflow_summary(final_state)


# =================================================
# 11. Main Application
# =================================================

def main():

    print("=" * 60)
    print("LOCAL QWEN MATHEMATICAL CODE EXECUTION AGENT")
    print("=" * 60)

    print("\nInitializing LangGraph workflow...")

    graph = build_workflow()

    print("Workflow initialized successfully.")

    print("\nAvailable agents:")
    print("  1. Problem Analyzer")
    print("  2. Implementation Planner")
    print("  3. Context7 Documentation Research")
    print("  4. Code Generator")
    print("  5. Python Executor")
    print("  6. Code Reviewer")
    print("  7. Answer Generator")

    print(
        "\nMaximum code generation attempts:",
        MAX_CODE_GENERATION_ATTEMPTS
    )

    # ---------------------------------------------
    # Interactive problem loop
    # ---------------------------------------------

    while True:

        user_problem = input(
            "\nEnter a mathematical problem (or 'exit'): "
        ).strip()

        if user_problem.lower() in {"exit", "quit"}:

            print("\nExiting Mathematical Agent.")
            break

        if not user_problem:
            continue

        # -----------------------------------------
        # Initialize state for a new problem
        # -----------------------------------------

        initial_state = {
            "user_problem": user_problem,

            "analysis": {},
            "analysis_revision_count": 0,

            "implementation_plan": {},

            "documentation_context": "",
            "documentation_sources": [],
            "documentation_search_status": "not_requested",

            "generated_code": "",

            "execution_result": {},

            "reviewer_feedback": {},

            "retry_history": [],
            "last_failure_fingerprint": "",
            "consecutive_failure_count": 0,

            "final_answer": "",

            "attempt_count": 0,
            "max_attempts": MAX_CODE_GENERATION_ATTEMPTS,

            "status": "running"
        }

        # -----------------------------------------
        # Execute LangGraph workflow
        # -----------------------------------------

        print(
            "\n[Main] Starting mathematical problem workflow..."
        )

        final_state = graph.invoke(
            initial_state,
            config={
                "recursion_limit": LANGGRAPH_RECURSION_LIMIT
            }
        )

        print(
            "\n[Main] Workflow execution completed."
        )

        # -----------------------------------------
        # Display complete results
        # -----------------------------------------

        display_results(final_state)

        print("\nReady for the next problem.")


# =================================================
# Application Entry Point
# =================================================

if __name__ == "__main__":

    main()