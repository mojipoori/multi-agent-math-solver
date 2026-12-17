## Workflow Architecture

The system uses a LangGraph-based multi-agent workflow to solve mathematical problems through symbolic computation, code execution, documentation retrieval, and iterative error correction.

### Workflow Diagram

```mermaid
%%{init: {
  "theme": "base",
  "themeVariables": {
    "fontFamily": "Inter, Segoe UI, sans-serif",
    "fontSize": "14px",
    "lineColor": "#64748B",
    "textColor": "#1E293B"
  },
  "flowchart": {
    "curve": "linear",
    "nodeSpacing": 40,
    "rankSpacing": 55,
    "htmlLabels": true
  }
}}%%

flowchart TD

    __start__([Start])
    problem_analyzer(Problem Analyzer)
    implementation_planner(Implementation Planner)
    documentation_search(Documentation Search)
    code_generator(Code Generator)
    python_executor(Python Executor)
    code_reviewer(Code Reviewer)
    answer_generator(Answer Generator)
    failure_handler(Failure Handler)
    __end__([End])

    __start__ --> problem_analyzer

    problem_analyzer -->|Analysis accepted| implementation_planner
    problem_analyzer -->|Analysis failed or clarification required| failure_handler

    implementation_planner -->|Initial plan or documentation required| documentation_search
    implementation_planner -->|Revision without documentation| code_generator
    implementation_planner -->|Planning failed or clarification required| failure_handler

    documentation_search --> code_generator
    code_generator --> python_executor
    python_executor --> code_reviewer

    code_reviewer -->|ACCEPT| answer_generator
    code_reviewer -->|REVISE: Code correction| code_generator
    code_reviewer -->|REPLAN or API issue| implementation_planner
    code_reviewer -->|REANALYZE| problem_analyzer
    code_reviewer -->|STOP or retry limit reached| failure_handler

    answer_generator --> __end__
    failure_handler --> __end__

    classDef terminal fill:#172554,stroke:#1E40AF,color:#FFFFFF,stroke-width:2px
    classDef analysis fill:#DBEAFE,stroke:#3B82F6,color:#1E3A8A,stroke-width:1.5px
    classDef planning fill:#F3E8FF,stroke:#A855F7,color:#581C87,stroke-width:1.5px
    classDef documentation fill:#CCFBF1,stroke:#14B8A6,color:#134E4A,stroke-width:1.5px
    classDef generation fill:#E0E7FF,stroke:#6366F1,color:#312E81,stroke-width:1.5px
    classDef execution fill:#FFEDD5,stroke:#F97316,color:#7C2D12,stroke-width:1.5px
    classDef review fill:#FEF3C7,stroke:#EAB308,color:#713F12,stroke-width:2.5px
    classDef success fill:#DCFCE7,stroke:#22C55E,color:#14532D,stroke-width:1.5px
    classDef failure fill:#FEE2E2,stroke:#EF4444,color:#7F1D1D,stroke-width:1.5px

    class __start__,__end__ terminal
    class problem_analyzer analysis
    class implementation_planner planning
    class documentation_search documentation
    class code_generator generation
    class python_executor execution
    class code_reviewer review
    class answer_generator success
    class failure_handler failure

    linkStyle default stroke:#64748B,stroke-width:1.5px
```

### Agent Responsibilities

- **Problem Analyzer:** Interprets the mathematical problem, identifies variables, constraints, and required operations.

- **Implementation Planner:** Designs the implementation strategy, selects suitable libraries and APIs, and revises the plan when necessary.

- **Documentation Search:** Retrieves relevant, version-specific library documentation using Context7.

- **Code Generator:** Generates Python code based on the problem analysis, implementation plan, documentation, and previous feedback.

- **Python Executor:** Executes the generated code locally and captures execution results, errors, and output.

- **Code Reviewer:** Evaluates execution results, identifies errors, and determines whether to correct the code, revise the plan, reanalyze the problem, or stop.

- **Answer Generator:** Produces the final response with the generated code, execution results, solution steps, and verification status.

- **Failure Handler:** Terminates unsuccessful workflows when errors cannot be resolved, retry limits are reached, or clarification is required.
