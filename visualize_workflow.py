from pathlib import Path

from workflow import build_workflow


def main():

    # Build the LangGraph workflow.
    graph = build_workflow()

    # Generate Mermaid diagram.
    mermaid_code = graph.get_graph().draw_mermaid()

    # Save the diagram.
    output_path = Path("workflow_diagram.mmd")

    output_path.write_text(
        mermaid_code,
        encoding="utf-8"
    )

    print("Workflow diagram generated successfully.")
    print(f"Saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()