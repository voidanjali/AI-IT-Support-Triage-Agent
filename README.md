# AI IT Support Triage Agent

A polished Python project demonstrating **agentic AI** concepts through an **enterprise IT helpdesk triage assistant**. The agent uses a **ReAct-style loop**, domain tools, memory, guardrails, evaluation, and a **Streamlit UI**.

This project is a stronger fit for the ServiceNow AI. Accelerate bootcamp because it demonstrates the kinds of topics highlighted in the JD: **agentic AI foundations, design patterns, tool use, memory, evaluation, red-teaming/safety, and practical enterprise use cases**.

## Why this project is a better fit

Instead of being a generic CLI demo, this version is framed as a practical **IT support / incident triage assistant**. It can:

- classify IT issues into categories
- estimate severity and priority
- suggest next troubleshooting steps
- recommend assignment groups for escalation
- retain short-term conversation context
- block unsafe or prompt-injection style inputs
- run a small evaluation suite
- provide a simple chat UI with Streamlit

## Core concepts demonstrated

- **Agentic design pattern:** ReAct-style Thought → Action → Observation loop
- **Tool use:** Knowledge base, ticket classifier, severity estimator, calculator, datetime
- **Memory:** short-term conversation context plus persistent facts
- **Guardrails:** prompt injection checks, blocked topics, output filtering
- **Evaluation:** repeatable test cases for triage behavior
- **Practical UI:** Streamlit chat interface
- **Model flexibility:** works with **OpenAI API** or **Anthropic API**

## Project structure

```text
triage/
├── agent.py          # Core ReAct-style agent
├── provider.py       # OpenAI / Anthropic provider abstraction
├── tools.py          # IT triage domain tools
├── guardrails.py     # Input/output safety checks
├── memory.py         # Short-term + long-term memory
├── evaluator.py      # Evaluation suite
├── main.py           # CLI entry point
├── app.py            # Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

### Option A: Use OpenAI API

Add this to `.env`:

```env
LLM_PROVIDER=openai
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4.1-mini
```

### Option B: Use Anthropic API

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your_anthropic_api_key_here
ANTHROPIC_MODEL=claude-3-5-haiku-20241022
```

## Run the project

### CLI

```bash
python main.py
python main.py --demo
python main.py --eval
```

### Streamlit UI

```bash
streamlit run app.py
```

## Example use cases

- “My VPN is not working and I cannot access internal dashboards.”
- “I am locked out because MFA codes are not working on my phone.”
- “My laptop is very slow after updates.”
- “My whole team cannot connect to VPN and work is blocked.”

## Resume-ready bullets

- Built an **AI IT Support Triage Agent** in Python using a **ReAct-style agent architecture** with tool calling, memory, and guardrails.
- Designed domain tools for **ticket classification, severity estimation, knowledge lookup, and incident support workflows**.
- Added **short-term and persistent memory** to maintain conversation context across interactions.
- Implemented a small **evaluation suite** to test triage accuracy and structured response quality.
- Developed a **Streamlit UI** for interactive issue triage and agent trace visualization.
- Integrated support for **OpenAI API** and **Anthropic API** through a lightweight provider abstraction.

## Notes

This is an **IT support project**, not a medical system. It is designed as a bootcamp / portfolio demo for enterprise AI workflows.
