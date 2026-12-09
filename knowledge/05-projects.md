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
This chatbot: a RAG assistant that answers questions about Harsha's work and experience, built with LangGraph, hybrid retrieval and LangSmith tracing.

## Finance Assistant Agent (in progress)
A finance-focused agent project that Harsha is currently building.
