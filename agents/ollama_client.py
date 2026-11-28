
import json
import urllib.request
import urllib.error


class OllamaClient:
    """
    Client for communicating with a locally hosted Ollama model.

    Supports:
    1. General text generation.
    2. Structured JSON generation for evidence extraction.
    """

    def __init__(
        self,
        model="qwen2.5:3b",
        host="http://localhost:11434",
        timeout=900
    ):
        self.model = model
        self.host = host.rstrip("/")
        self.timeout = timeout

    def _send_request(
        self,
        messages: list,
        json_mode: bool = False,
        temperature: float = 0.1,
        max_tokens: int = 500
    ) -> str:
        """
        Shared method for sending requests to Ollama.
        """

        url = f"{self.host}/api/chat"

        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "keep_alive": "10m",
            "options": {
                "temperature": temperature,
                "num_ctx": 2048,
                "num_predict": max_tokens
            }
        }

        if json_mode:
            payload["format"] = "json"

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json"
            },
            method="POST"
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout
            ) as response:

                result = json.loads(
                    response.read().decode("utf-8")
                )

            if "message" not in result:
                raise RuntimeError(
                    "Ollama returned an unexpected response."
                )

            return result["message"]["content"]

        except urllib.error.HTTPError as error:

            error_details = error.read().decode(
                "utf-8",
                errors="replace"
            )

            raise RuntimeError(
                f"Ollama HTTP error {error.code}: {error_details}"
            ) from error

        except urllib.error.URLError as error:

            raise RuntimeError(
                "Could not connect to Ollama. "
                "Ensure the Ollama application is running."
            ) from error

        except TimeoutError as error:

            raise RuntimeError(
                f"Ollama request timed out after {self.timeout} seconds."
            ) from error

    def generate(self, prompt: str) -> str:
        """
        Generate a scientific research response.
        """

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific research assistant. "
                    "Use only the supplied evidence. "
                    "Do not invent findings, statistics or citations. "
                    "Cite claims using the exact source filename "
                    "and page number. Identify insufficient evidence."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        return self._send_request(
            messages=messages,
            json_mode=False,
            temperature=0.1,
            max_tokens=500
        )

    def generate_json(self, prompt: str) -> str:
        """
        Generate structured JSON for research evidence extraction.
        """

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a scientific evidence extraction agent. "
                    "Return strictly valid JSON. "
                    "Use only the supplied passage. "
                    "Never invent research information. "
                    "Use empty lists when information is unavailable."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ]

        return self._send_request(
            messages=messages,
            json_mode=True,
            temperature=0,
            max_tokens=450
        )
