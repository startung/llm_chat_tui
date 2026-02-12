"""Ollama API client for LLM Chat TUI."""

import json
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from llm_chat_tui.config import Config


class OllamaError(Exception):
    """Base exception for Ollama API errors."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        """Initialize the error.

        Args:
            message: Error message.
            status_code: Optional HTTP status code.
        """
        super().__init__(message)
        self.status_code = status_code


class OllamaConnectionError(OllamaError):
    """Exception for connection errors."""

    pass


class OllamaTimeoutError(OllamaError):
    """Exception for timeout errors."""

    pass


class OllamaAPIError(OllamaError):
    """Exception for API errors (4xx, 5xx responses)."""

    pass


class OllamaClient:
    """Client for interacting with the Ollama API."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 60.0,
        max_retries: int = 3,
    ) -> None:
        """Initialize the Ollama client.

        Args:
            base_url: The base URL for the Ollama API.
            api_key: Optional API key for authentication.
            timeout: Request timeout in seconds.
            max_retries: Maximum number of retries for failed requests.
        """
        self.base_url = base_url or Config.OLLAMA_URL
        self.api_key = api_key or Config.OLLAMA_API_KEY
        self.timeout = timeout
        self.max_retries = max_retries
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=self._get_headers(),
            timeout=timeout,
        )

    def _get_headers(self) -> dict[str, str]:
        """Get request headers including auth if configured."""
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    async def _make_request(
        self,
        method: str,
        path: str,
        json_data: dict[str, Any] | None = None,
    ) -> httpx.Response:
        """Make an HTTP request with retry logic.

        Args:
            method: HTTP method.
            path: API path.
            json_data: Optional JSON payload.

        Returns:
            HTTP response.

        Raises:
            OllamaConnectionError: If connection fails after retries.
            OllamaTimeoutError: If request times out.
            OllamaAPIError: If API returns an error response.
        """
        last_error: Exception | None = None

        for attempt in range(self.max_retries):
            try:
                response = await self.client.request(
                    method,
                    path,
                    json=json_data,
                )

                if response.status_code >= 500:
                    # Server error, retry
                    if attempt < self.max_retries - 1:
                        import asyncio

                        await asyncio.sleep(0.5 * (attempt + 1))  # Exponential backoff
                        continue
                    raise OllamaAPIError(
                        f"Server error: {response.status_code}",
                        response.status_code,
                    )

                if response.status_code >= 400:
                    # Client error, don't retry
                    raise OllamaAPIError(
                        f"API error: {response.status_code} - {response.text}",
                        response.status_code,
                    )

                return response

            except httpx.TimeoutException as e:
                last_error = OllamaTimeoutError(f"Request timed out after {self.timeout}s")
                if attempt < self.max_retries - 1:
                    import asyncio

                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from e

            except httpx.ConnectError as e:
                last_error = OllamaConnectionError(
                    f"Failed to connect to Ollama at {self.base_url}. "
                    "Is the server running?"
                )
                if attempt < self.max_retries - 1:
                    import asyncio

                    await asyncio.sleep(0.5 * (attempt + 1))
                    continue
                raise last_error from e

            except httpx.HTTPStatusError as e:
                raise OllamaAPIError(
                    f"HTTP error: {e.response.status_code}",
                    e.response.status_code,
                ) from e

        raise last_error or OllamaError("Request failed after all retries")

    async def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
    ) -> AsyncGenerator[str, None]:
        """Send a chat request and stream the response.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            model: The model to use, defaults to Config.OLLAMA_MODEL.

        Yields:
            Chunks of the response content as they arrive.

        Raises:
            OllamaConnectionError: If connection fails.
            OllamaTimeoutError: If request times out.
            OllamaAPIError: If API returns an error.
        """
        model = model or Config.OLLAMA_MODEL
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
        }

        try:
            async with self.client.stream(
                "POST",
                "/chat",
                json=payload,
                timeout=self.timeout,
            ) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as e:
                    raise OllamaAPIError(
                        f"API error: {e.response.status_code} - {e.response.text}",
                        e.response.status_code,
                    ) from e

                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if "message" in data and "content" in data["message"]:
                                yield data["message"]["content"]
                            elif "error" in data:
                                raise OllamaAPIError(f"API error: {data['error']}")
                        except json.JSONDecodeError:
                            continue

        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(
                f"Streaming request timed out after {self.timeout}s"
            ) from e
        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Lost connection to Ollama at {self.base_url}"
            ) from e
        except httpx.ReadError as e:
            raise OllamaConnectionError(
                "Connection broken while receiving response"
            ) from e

    async def check_connection(self) -> bool:
        """Check if the Ollama server is reachable.

        Returns:
            True if connection successful, False otherwise.
        """
        try:
            response = await self.client.get("/tags", timeout=5.0)
            return response.status_code == 200
        except Exception:
            return False

    async def preload_model(self, model: str | None = None) -> None:
        """Preload a model into memory to reduce first response latency.

        Args:
            model: The model to preload, defaults to Config.OLLAMA_MODEL.

        Raises:
            OllamaConnectionError: If connection fails.
            OllamaAPIError: If API returns an error.
        """
        model = model or Config.OLLAMA_MODEL
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": False,
            "options": {"temperature": 0},
        }

        try:
            response = await self.client.post(
                "/chat",
                json=payload,
                timeout=120.0,  # Longer timeout for model loading
            )
            response.raise_for_status()
        except httpx.TimeoutException as e:
            raise OllamaTimeoutError(
                f"Model loading timed out. The model may be very large."
            ) from e
        except httpx.ConnectError as e:
            raise OllamaConnectionError(
                f"Failed to connect to Ollama at {self.base_url}"
            ) from e
        except httpx.HTTPStatusError as e:
            raise OllamaAPIError(
                f"API error: {e.response.status_code} - {e.response.text}",
                e.response.status_code,
            ) from e

    async def close(self) -> None:
        """Close the HTTP client."""
        await self.client.aclose()
