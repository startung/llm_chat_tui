"""Main TUI application for LLM Chat."""

import asyncio
from datetime import datetime
from pathlib import Path

from textual.app import App, ComposeResult
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.widgets import Button, Footer, Input, Static

from llm_chat_tui.api import (
    OllamaAPIError,
    OllamaClient,
    OllamaConnectionError,
    OllamaTimeoutError,
)
from llm_chat_tui.config import Config


class ChatMessage(Static):
    """A widget to display a chat message in a bubble style."""

    DEFAULT_CSS = """
    ChatMessage {
        width: 80%;
        height: auto;
        margin: 1 0;
        padding: 1 2;
        border: none
    }
    ChatMessage.user {
        border-left: heavy $success;
        background: $surface;
    }
    ChatMessage.assistant {
        border-right: heavy $accent;
        background: $surface;
    }
    """

    OLD_DEFAULT_CSS = """
    ChatMessage {
        width: auto;
        max-width: 80%;
        height: auto;
        margin: 1 0;
        padding: 1 2;
        border: solid $primary;
    }
    ChatMessage.user {
        border: solid $success;
        background: $success-darken-2;
    }
    ChatMessage.assistant {
        border: solid $accent;
        background: $accent-darken-2;
    }
    """

    def __init__(self, role: str, content: str) -> None:
        """Initialize a chat message.

        Args:
            role: The role of the message sender (user/assistant).
            content: The message content.
        """
        super().__init__(content)
        self.role = role
        self.add_class(role)


class ChatApp(App):
    """Main chat application."""

    theme = "dracula"

    CSS = """
    Screen {
        align: center middle;
    }
    #main-container {
        width: 100%;
        height: 100%;
    }
    #chat-scroll {
        height: 1fr;
        border: solid $primary-darken-2;
        background: $surface-darken-1;
    }
    #messages-container {
        width: 100%;
        height: auto;
        padding: 1 2;
    }
    #input-container {
        height: auto;
        padding: 1;
        border-top: solid $primary-darken-2;
    }
    #message-input {
        width: 1fr;
    }
    #send-button {
        width: 8;
    }
    #welcome {
        text-align: center;
        padding: 2;
        color: $text-muted;
    }
    .message-row {
        width: 100%;
        height: auto;
    }
    .assistant-row {
        align-horizontal: right;
    }
    """

    def __init__(self) -> None:
        """Initialize the chat application."""
        super().__init__()
        self.messages: list[dict[str, str]] = []
        self.client = OllamaClient()
        self.current_response: ChatMessage | None = None
        self._streaming_task: asyncio.Task | None = None
        self._interrupt_requested = False
        self._model_loaded = False

    BINDINGS = [
        ("escape", "interrupt", "Interrupt"),
        ("f1", "toggle_help", "Toggle Help"),
        ("ctrl+q", "quit", "Quit"),
    ]

    def compose(self) -> ComposeResult:
        """Compose the UI layout."""
        with Vertical(id="main-container"):
            with VerticalScroll(id="chat-scroll"), Vertical(id="messages-container"):
                yield Static(
                    f"Welcome to LLM Chat TUI!\nModel: {Config.OLLAMA_MODEL}\nLoading model...",
                    id="welcome",
                )

            with Horizontal(id="input-container"):
                yield Input(placeholder="Type your message...", id="message-input")
                yield Button("Send", id="send-button", variant="primary", flat=True)

        yield Footer()

    async def on_mount(self) -> None:
        """Load the model when the app starts."""
        asyncio.create_task(self._load_model())

    async def _load_model(self) -> None:
        """Background task to preload the model."""
        try:
            await self.client.preload_model()
            self._model_loaded = True
            # Update welcome message
            welcome = self.query_one("#welcome", Static)
            welcome.update(
                f"Welcome to LLM Chat TUI!\nModel: {Config.OLLAMA_MODEL}\nReady!"
            )
        except Exception as e:
            # Update welcome message with error
            welcome = self.query_one("#welcome", Static)
            welcome.update(
                f"Welcome to LLM Chat TUI!\nModel: {Config.OLLAMA_MODEL}\n⚠️ {e}"
            )

    async def on_button_pressed(self, event: Button.Pressed) -> None:
        """Handle send button press."""
        if event.button.id == "send-button":
            await self.send_message()

    async def on_input_submitted(self, event: Input.Submitted) -> None:
        """Handle input submission (Enter key)."""
        if event.input.id == "message-input":
            await self.send_message()

    async def send_message(self) -> None:
        """Send a message and get the response."""
        # If already streaming, ignore new messages
        if self._streaming_task is not None and not self._streaming_task.done():
            return

        input_widget = self.query_one("#message-input", Input)
        user_message = input_widget.value.strip()

        if not user_message:
            return

        input_widget.value = ""

        # Add user message to UI and history
        self.messages.append({"role": "user", "content": user_message})
        messages_container = self.query_one("#messages-container", Vertical)

        # Remove welcome message if present
        try:
            welcome = messages_container.query_one("#welcome", Static)
            welcome.remove()
        except Exception:
            pass

        # Create horizontal container for user message (left aligned)
        user_row = Horizontal(classes="message-row")
        await messages_container.mount(user_row)
        user_row.mount(ChatMessage("user", user_message))
        self.scroll_to_bottom()

        # Create horizontal container for assistant message (right aligned)
        assistant_row = Horizontal(classes="message-row assistant-row")
        await messages_container.mount(assistant_row)
        self.current_response = ChatMessage("assistant", "")
        assistant_row.mount(self.current_response)
        self.scroll_to_bottom()

        # Start streaming in a task so it can be interrupted
        self._interrupt_requested = False
        self._streaming_task = asyncio.create_task(
            self._stream_response(self.current_response)
        )

    async def _stream_response(self, response_widget: ChatMessage) -> None:
        """Stream the LLM response with support for interruption."""
        response_text = ""

        try:
            async for chunk in self.client.chat(self.messages):
                if self._interrupt_requested:
                    response_text += "\n\n[interrupted]"
                    response_widget.update(response_text)
                    break
                response_text += chunk
                response_widget.update(response_text)
                self.scroll_to_bottom()

        except OllamaConnectionError as e:
            error_msg = f"⚠️ Connection error: {e}"
            response_widget.update(error_msg)
            response_text = error_msg

        except OllamaTimeoutError as e:
            error_msg = f"⏱️ Timeout: {e}"
            response_widget.update(error_msg)
            response_text = error_msg

        except OllamaAPIError as e:
            error_msg = f"❌ API error: {e}"
            response_widget.update(error_msg)
            response_text = error_msg

        except Exception as e:
            error_msg = f"💥 Unexpected error: {e}"
            response_widget.update(error_msg)
            response_text = error_msg

        finally:
            # Add assistant response to history (even if error occurred)
            self.messages.append({"role": "assistant", "content": response_text})
            self.current_response = None
            self._streaming_task = None
            self.scroll_to_bottom()

    def action_interrupt(self) -> None:
        """Action to interrupt streaming (bound to Escape key)."""
        if self._streaming_task is not None:
            self._interrupt_requested = True

    def action_toggle_help(self) -> None:
        """Toggle the footer visibility (bound to F1 key)."""
        footer = self.query_one(Footer)
        footer.styles.display = "none" if footer.styles.display == "block" else "block"

    def scroll_to_bottom(self) -> None:
        """Scroll the chat container to the bottom."""
        chat_scroll = self.query_one("#chat-scroll", VerticalScroll)
        chat_scroll.scroll_end(animate=False)

    def _get_history_dir(self) -> Path:
        """Get the directory for saving conversation history."""
        history_dir = Path.home() / ".local" / "share" / "llm_chat_tui"
        history_dir.mkdir(parents=True, exist_ok=True)
        return history_dir

    def _save_conversation(self) -> None:
        """Save the conversation to a markdown file."""
        if not self.messages:
            return

        history_dir = self._get_history_dir()
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        filename = f"chat_{timestamp}.md"
        filepath = history_dir / filename

        # Calculate approximate token counts
        total_chars = sum(len(msg["content"]) for msg in self.messages)
        # Rough estimate: ~4 characters per token
        estimated_tokens = total_chars // 4

        # Build markdown content
        lines = [
            f"# Chat Session - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"**Model:** {Config.OLLAMA_MODEL}",
            f"**Estimated Tokens:** ~{estimated_tokens}",
            f"**Messages:** {len(self.messages)}",
            "",
            "---",
            "",
        ]

        for msg in self.messages:
            role = msg["role"].capitalize()
            content = msg["content"]
            lines.append(f"## {role}")
            lines.append("")
            lines.append(content)
            lines.append("")
            lines.append("---")
            lines.append("")

        try:
            filepath.write_text("\n".join(lines), encoding="utf-8")
        except Exception as e:
            # Log error but don't crash on save failure
            print(f"Warning: Failed to save conversation: {e}")

    async def on_unmount(self) -> None:
        """Clean up on app exit."""
        self._save_conversation()
        await self.client.close()


def main() -> None:
    """Run the chat application."""
    app = ChatApp()
    app.run()


if __name__ == "__main__":
    main()
