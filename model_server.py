
import copy
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock, Thread

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer
)


# Model configuration
MODEL_PATH = r"C:\Users\DMFRendering\Models\Qwen3-1.7B"

HOST = "127.0.0.1"
PORT = 8765

MAX_NEW_TOKENS = 512
MAX_REQUEST_SIZE = 2_000_000

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

DTYPE = (
    torch.float16
    if DEVICE.type == "cuda"
    else torch.float32
)


# Global model instances
tokenizer = None
model = None

# Only one generation at a time on the GPU
inference_lock = Lock()


def load_model():

    global tokenizer, model

    if model is not None:
        return

    if not Path(MODEL_PATH).is_dir():
        raise FileNotFoundError(
            f"Model directory not found: {MODEL_PATH}"
        )

    print(f"Loading Qwen3-1.7B on {DEVICE}...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=DTYPE,
        low_cpu_mem_usage=True,
        local_files_only=True
    )

    model.to(DEVICE)
    model.eval()

    print("Qwen3-1.7B loaded successfully.")
    print(f"Model server ready at http://{HOST}:{PORT}")


def stream_generation(
    system_prompt: str,
    user_prompt: str
):

    with inference_lock:

        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        inputs = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_tensors="pt",
            return_dict=True
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        streamer = TextIteratorStreamer(
            tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        errors = []

        # Avoid inheriting unnecessary sampling settings
        generation_config = copy.deepcopy(
            model.generation_config
        )

        generation_config.do_sample = False
        generation_config.temperature = None
        generation_config.top_p = None
        generation_config.top_k = None
        generation_config.max_new_tokens = MAX_NEW_TOKENS
        generation_config.pad_token_id = tokenizer.eos_token_id

        def generate():

            try:

                with torch.inference_mode():

                    model.generate(
                        **inputs,
                        generation_config=generation_config,
                        streamer=streamer
                    )

            except Exception as error:

                errors.append(error)

                # Ensure the streaming iterator terminates
                streamer.end()

        generation_thread = Thread(
            target=generate,
            daemon=True
        )

        generation_thread.start()

        try:

            for text_chunk in streamer:
                yield text_chunk

        finally:

            generation_thread.join()

        if errors:
            raise RuntimeError(
                "Qwen generation failed."
            ) from errors[0]


class ModelRequestHandler(BaseHTTPRequestHandler):

    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        print("[Model Server]", format % args)

    def send_json(self, status_code, data):

        response = json.dumps(
            data,
            ensure_ascii=False
        ).encode("utf-8")

        self.send_response(status_code)

        self.send_header(
            "Content-Type",
            "application/json; charset=utf-8"
        )

        self.send_header(
            "Content-Length",
            str(len(response))
        )

        self.send_header(
            "Connection",
            "close"
        )

        self.end_headers()
        self.wfile.write(response)

    def do_GET(self):

        if self.path == "/health":

            self.send_json(
                200,
                {
                    "status": "ready",
                    "model": "Qwen3-1.7B",
                    "model_loaded": model is not None,
                    "device": str(DEVICE)
                }
            )

        else:

            self.send_json(
                404,
                {"error": "Endpoint not found"}
            )

    def write_sse(self, data):

        message = (
            "data: "
            + json.dumps(data, ensure_ascii=False)
            + "\n\n"
        ).encode("utf-8")

        # HTTP/1.1 chunked transfer encoding
        self.wfile.write(
            f"{len(message):X}\r\n".encode("ascii")
        )

        self.wfile.write(message)
        self.wfile.write(b"\r\n")
        self.wfile.flush()

    def finish_stream(self):

        self.wfile.write(b"0\r\n\r\n")
        self.wfile.flush()

    def do_POST(self):

        if self.path != "/generate":

            self.send_json(
                404,
                {"error": "Endpoint not found"}
            )
            return

        try:

            content_length = int(
                self.headers.get("Content-Length", 0)
            )

            if content_length <= 0 or content_length > MAX_REQUEST_SIZE:
                self.send_json(
                    413,
                    {"error": "Invalid request size"}
                )
                return

            request_data = self.rfile.read(content_length)

            payload = json.loads(
                request_data.decode("utf-8")
            )

            system_prompt = payload["system_prompt"]
            user_prompt = payload["user_prompt"]

            if not isinstance(system_prompt, str) or not isinstance(user_prompt, str):
                raise ValueError("Prompts must be strings.")

        except (ValueError, KeyError, UnicodeDecodeError, json.JSONDecodeError):

            self.send_json(
                400,
                {"error": "Invalid generation request"}
            )
            return

        # Start a streaming HTTP response
        self.send_response(200)

        self.send_header(
            "Content-Type",
            "text/event-stream; charset=utf-8"
        )

        self.send_header(
            "Transfer-Encoding",
            "chunked"
        )

        self.send_header(
            "Cache-Control",
            "no-cache"
        )

        self.send_header(
            "X-Accel-Buffering",
            "no"
        )

        self.end_headers()

        connected = True

        try:

            for text_chunk in stream_generation(
                system_prompt,
                user_prompt
            ):

                if connected:

                    try:

                        self.write_sse({
                            "text": text_chunk
                        })

                    except (BrokenPipeError, ConnectionResetError, OSError):

                        connected = False

            if connected:

                self.write_sse({
                    "done": True
                })

        except Exception as error:

            if connected:

                try:

                    self.write_sse({
                        "error": str(error)
                    })

                except OSError:
                    connected = False

        finally:

            if connected:

                try:
                    self.finish_stream()

                except OSError:
                    pass


class ModelHTTPServer(ThreadingHTTPServer):

    daemon_threads = True
    allow_reuse_address = True


def main():

    # Load the model exactly once before accepting requests
    load_model()

    server = ModelHTTPServer(
        (HOST, PORT),
        ModelRequestHandler
    )

    print("\nModel Server is running.")
    print("Waiting for inference requests...")
    print("Press CTRL+C to stop the server.\n")

    try:

        server.serve_forever()

    except KeyboardInterrupt:

        print("\nStopping Model Server...")

    finally:

        server.shutdown()
        server.server_close()

        print("Model Server stopped.")


if __name__ == "__main__":
    main()
