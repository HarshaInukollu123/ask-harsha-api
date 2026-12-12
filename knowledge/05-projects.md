---
title: Projects
topics: [projects, portfolio, github, agents, rag]
---

# Projects

All completed projects are on Harsha's GitHub at https://github.com/HarshaInukollu123

## incident-response-agent (completed)
A fully autonomous LangGraph incident-response agent. It receives alerts from monitoring tools such as PagerDuty, Datadog and custom webhooks, and classifies severity from P1 to P4 with GPT-4o-mini. It investigates root causes in parallel across four specialized worker agents (logs, metrics, database and network). If its confidence is below 0.7 it re-investigates, for up to two rounds. For P1 and P2 incidents it pauses for human approval through Slack buttons before resolving, then notifies stakeholders on Slack and creates Jira tickets. It demonstrates parallel investigation, stateful workflows and human-in-the-loop approval. Repository: https://github.com/HarshaInukollu123/incident-response-agent

## support-ticket-classifier (completed)
A production-aware AI support-ticket classifier. It takes a raw customer support ticket and returns a structured classification: the type of issue, which team should handle it, how urgent it is and the customer's sentiment. It automates ticket routing with a large language model and adds production reliability features: PII redaction, prompt-injection protection, output validation, cost tracking, versioned prompts and automatic fallback when the model misbehaves. Repository: https://github.com/HarshaInukollu123/support-ticket-classifier

## researcher-agent (completed)
An autonomous research and summarization agent built with LangChain and LangGraph. Repository: https://github.com/HarshaInukollu123/researcher-agent

## Ask Harsha (in progress)
This chatbot: a RAG assistant that answers questions about Harsha's work, skills, education and job interests from curated notes. A LangGraph flow classifies each question, retrieves with hybrid search (BM25 keyword search plus embeddings, merged with reciprocal rank fusion) and answers only from the retrieved notes. Guardrails refuse private topics and prompt-injection attempts, and a resume request returns a download button. Built with FastAPI and OpenAI, traced with LangSmith, and deployed on Render. Repository: https://github.com/HarshaInukollu123/ask-harsha-api

## Expense Assistant Agent (in progress)
A LangGraph expense tracker that users chat with in plain language. It answers questions over a Postgres transactions database using tool calling and structured output, and covers streaming, middleware, persistence with checkpointers and stores, evaluations, observability and guardrails, plus an MCP server and a Chainlit chat UI. Repository: https://github.com/HarshaInukollu123/expense-agent
