# Amazon Bedrock AI Engineer Roadmap

**Goal:** Become an AI Engineer proficient in Amazon Bedrock, with the skills recruiters ask for and a portfolio that proves them.
**Region:** eu-north-1 (Stockholm). **Budget:** $100 credits, budget alert set.
**Started:** 2026-11-21

## Region note (eu-north-1)
Model availability here is narrower than in us-east-1. Many models are reached through
cross-region inference profiles (IDs prefixed `eu.`), so use the profile ID, not the base model ID.
Before Week 1, run `aws bedrock list-inference-profiles --region eu-north-1` and
`aws bedrock list-foundation-models --region eu-north-1` and note what is available.
Knowledge Bases, Agents and Guardrails features may also differ by region, so check the
console and docs before each week. If a feature is missing, use eu-west-1 or us-east-1 for that lab.

## Skills recruiters ask for
1. Calling foundation models: Converse/ConverseStream, prompt engineering, model selection
2. RAG: Knowledge Bases, embeddings, vector stores
3. Agents: tool use, action groups, multi-step workflows
4. Guardrails, safety, PII handling
5. Evaluation: eval jobs, LLM-as-judge
6. Production AWS: IAM, Lambda, API Gateway, S3, CloudWatch, CDK/Terraform
7. Cost and performance: prompt caching, batch inference, provisioned throughput
8. Customization: fine-tuning, distillation (optional)
9. Python plus a deployed, public project

## 8-week plan

| Week | Topic | Output | Done |
|---|---|---|---|
| 1 | Converse API, streaming, system prompts, tool use, multi-turn, token/cost tracking | CLI chatbot with cost meter | [ ] |
| 2 | Prompt engineering, structured output, prompt caching, model comparison | Model benchmark notebook | [ ] |
| 3 | Embeddings, Knowledge Bases, chunking | RAG Q&A over own documents | [ ] |
| 4 | Agents and tool-use loops | Agent with 2-3 real tools | [ ] |
| 5 | Guardrails and evaluation | Eval suite with test set | [ ] |
| 6 | Lambda, API Gateway, IAM least privilege, CloudWatch, CDK | Live API endpoint | [ ] |
| 7 | Capstone: production RAG or agent app with simple UI | Public GitHub repo, README, architecture diagram | [ ] |
| 8 | AWS AI Practitioner / ML Engineer Associate prep, resume | Updated resume and LinkedIn | [ ] |

## Cost rules
- Learn on cheap models (Nova Micro/Lite, Haiku). Use larger models only for comparisons.
- OpenSearch Serverless has a high monthly minimum. Avoid it for learning; use S3 Vectors or pgvector, and delete resources after each session.
- Keep `max_tokens` low and log token usage from every response.
- Check Cost Explorer weekly.
- Keep `.env` out of git (add to `.gitignore`). Prefer an AWS profile or SSO over long-lived keys.

## Weekly routine
1. Read the docs page for the topic (30 min)
2. Build the output in a notebook (2-3 h)
3. Write 3 bullets on what you built and the measured result (cost, latency, accuracy) for your resume
4. Clean up AWS resources
