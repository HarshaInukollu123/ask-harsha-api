---
title: Interest in agentic AI
topics: [agentic ai, langgraph, langchain, rag, agents, learning, design philosophy, interests]
---

# Interest in agentic AI

## Why Harsha is focused on agentic AI
Harsha is moving from enterprise application development into AI engineering, and agentic AI is his main focus. He wants to build agents that reason, retrieve knowledge, use tools and pause for human approval before acting, and he is aiming for Agentic AI Engineer and Developer roles. He uses LLMs and GitHub Copilot every day at work, which is what first led him to write Markdown-based agent instructions for structured debugging.

## How he learns it
Harsha learns by building. He works through the LangChain, LangGraph and LangSmith ecosystem with real projects and working code, concept by concept, and he settles the architecture of a project before writing code. His goal is production-grade work, not demos: environment-based configuration, logging, type hints, validation and tests from the start.

## Design principles he applies
- **LangGraph for production workflows.** He chose LangGraph over higher-level multi-agent frameworks such as CrewAI for explicit control over state, routing and approvals.
- **Human in the loop.** Risky actions pause for human approval. His incident-response agent asks for Slack approval on high-severity incidents.
- **Hybrid retrieval.** He combines keyword search (BM25) with dense embeddings and merges results with reciprocal rank fusion, rather than relying on embeddings alone.
- **Confidence-aware routing.** Agents re-investigate when their confidence is low instead of guessing.
- **Reliability layers.** PII redaction, prompt-injection protection, output validation, versioned prompts, cost tracking and fallbacks, as in his support-ticket classifier.
- **Model tiering.** Smaller, cheaper models for simple steps such as classification, and stronger models for reasoning, to control cost.
- **Observability.** He traces and evaluates agent behavior with LangSmith, and uses Prometheus and Grafana for application monitoring.

## What he has built and is building
- **Completed:** incident-response-agent, support-ticket-classifier and researcher-agent (see the projects notes).
- **In progress:** this Ask Harsha chatbot, and a Finance Assistant Agent.
- **In progress:** a personal expense assistant, a LangGraph agent that chats over a Postgres transactions database. It covers tool calling, structured output, streaming, middleware, persistence with checkpointers and stores, evaluations, observability and guardrails, plus an MCP server, with a Chainlit chat UI.
- **Planning:** a public GitHub repository of short daily lessons on the LangChain, LangGraph and LangSmith ecosystem, each with a real-world example, to share on LinkedIn.

## Topics he works with most
LangGraph (state graphs, conditional routing, parallel workers, checkpointers and stores, human-in-the-loop interrupts), LangChain, RAG and agentic RAG, tool calling, structured outputs, Model Context Protocol (MCP), prompt engineering, evaluations, guardrails and observability.
