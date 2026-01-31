# Deep Research

A multi-agent research system with a Gradio UI. Given a topic, it plans research, runs searches, synthesizes findings, and can optionally email a report.

## Setup

1. Create a virtual environment and install dependencies:

   ```bash
   python -m venv .venv
   source .venv/bin/activate   # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. Copy `.env.example` to `.env` and set your API keys (OpenAI, Anthropic, SendGrid if using email, etc.).

3. Run the app:

   ```bash
   python deep_research.py
   ```

The Gradio UI will open in your browser.

## Requirements

- Python 3.10+
- OpenAI API key (required)
- Anthropic API key (for some agents)
- Optional: SendGrid API key for email delivery

## License

MIT
