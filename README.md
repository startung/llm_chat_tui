# LLM Chat TUI v1.0

A terminal-based chat interface for interacting with Large Language Models via Ollama's API.

![Screenshot](screenshot.png)

## Features

- 💬 Interactive terminal UI with SMS-style chat bubbles
- 🎨 Dracula theme for comfortable viewing
- ⚡ Model preloading for fast first response
- 💾 Automatic conversation history saved as markdown
- ⌨️ Keyboard shortcuts for efficient use
- 🔧 Configurable via environment variables
- 🛡️ Robust error handling with retry logic
- 🚀 Built with Python and Textual

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed and running locally (or accessible via configured URL)
- [uv](https://docs.astral.sh/uv/) for package management

## Installation

1. Clone the repository:
```bash
git clone https://github.com/startung/llm_chat_tui
cd llm_chat_tui
```

2. Create a `.env` file with your configuration:
```bash
LLM_URL=http://localhost:11434/api
LLM_API_KEY=your-api-key-if-required
MODEL_NAME=llama3.2:latest
```

3. Install dependencies with uv:
```bash
uv sync
```

## Usage

Run the application:

```bash
uv run llm-chat
```

Or using Python module:

```bash
uv run python -m llm_chat_tui
```

### Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `Enter` | Send message |
| `Escape` | Interrupt streaming response |
| `F1` | Toggle help footer |
| `Ctrl+Q` | Quit application |

## Configuration

The application reads configuration from environment variables (via `.env` file):

| Variable | Description | Default |
|----------|-------------|---------|
| `LLM_URL` | Ollama API base URL | `http://localhost:11434/api` |
| `LLM_API_KEY` | API key (if required by your Ollama setup) | - |
| `MODEL_NAME` | Model name to use | `llama3.2:latest` |

## Conversation History

All conversations are automatically saved as markdown files when you exit the application.

**Location:** `~/.local/share/llm_chat_tui/`

**Filename format:** `chat_YYYY-MM-DD_HH-MM-SS.md`

Each saved conversation includes:
- Timestamp of the session
- Model name used
- Estimated token count
- Full conversation transcript

To view your chat history:
```bash
ls ~/.local/share/llm_chat_tui/
cat ~/.local/share/llm_chat_tui/chat_*.md
```

## Development

### Project Structure

```
llm_chat_tui/
├── src/
│   └── llm_chat_tui/
│       ├── __init__.py
│       ├── app.py          # Main TUI application
│       ├── api.py          # Ollama API client
│       └── config.py       # Configuration management
├── tests/
├── .env                    # Environment configuration (not in git)
├── .gitignore
├── pyproject.toml          # Project metadata and dependencies
└── README.md
```

### Running Tests

```bash
uv run pytest
```

### Code Formatting

```bash
uv run ruff format .
uv run ruff check --fix .
```

## Changelog

### v1.0
- Initial release
- SMS-style chat interface with Dracula theme
- Model preloading for improved performance
- Conversation history persistence
- Keyboard shortcuts (Escape, F1, Ctrl+Q)
- Error handling and retry logic

## License

This project is licensed under the GNU General Public License v3.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.
