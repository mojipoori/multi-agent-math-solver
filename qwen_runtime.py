
import json

from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


MODEL_SERVER_URL = "http://127.0.0.1:8765"

MAX_NEW_TOKENS = 512


def generate_response(
    system_prompt: str,
    user_prompt: str,
    agent_name: str = "Qwen"
) -> str:

    payload = {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "max_new_tokens": MAX_NEW_TOKENS
    }

    request_data = json.dumps(
        payload,
        ensure_ascii=False
    ).encode("utf-8")

    request = Request(
        url=f"{MODEL_SERVER_URL}/generate",
        data=request_data,
        headers={
            "Content-Type": "application/json"
        },
        method="POST"
    )

    print(f"\n{'=' * 20} {agent_name} {'=' * 20}")
    print("Generating:\n")

    generated_chunks = []

    try:

        with urlopen(request) as response:

            for raw_line in response:

                line = raw_line.decode(
                    "utf-8"
                ).strip()

                if not line.startswith("data:"):
                    continue

                event_data = json.loads(
                    line[len("data:"):].strip()
                )

                if "error" in event_data:
                    raise RuntimeError(
                        event_data["error"]
                    )

                text_chunk = event_data.get("text", "")

                if text_chunk:

                    print(
                        text_chunk,
                        end="",
                        flush=True
                    )

                    generated_chunks.append(
                        text_chunk
                    )

    except HTTPError as error:

        detail = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"Model Server returned HTTP {error.code}: {detail}"
        ) from error

    except URLError as error:

        raise RuntimeError(
            "Cannot connect to Qwen Model Server. "
            "Start model_server.py before running main.py."
        ) from error

    finally:

        print("\n")

    return "".join(generated_chunks).strip()
