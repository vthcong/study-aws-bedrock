# Model benchmark

Date: 2026-11-30. Region: eu-north-1. Cases: 14 route, 8 reason. One run per case, temperature 0.

| model | route | reason | all | first token p50 | p50 | p95 | $ per 1,000 |
|---|---|---|---|---|---|---|---|
| nova-micro | 86% | 50% | 73% | 0.31s | 0.31s | 0.96s | 0.0046 |
| nova-lite | 93% | 62% | 82% | 0.33s | 0.33s | 0.64s | 0.0078 |
| nova-2-lite | 71% | 12% | 50% | 0.44s | 0.61s | 0.96s | 0.1205 |
| nova-pro | 79% | 50% | 68% | 0.43s | 0.43s | 0.68s | 0.1066 |
| haiku-4.5 | 100% | 50% | 82% | 0.40s | 0.42s | 4.47s | 0.1855 |
