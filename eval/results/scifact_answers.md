# SciFact answer quality (50-claim sample)

- generate: `python -m eval.answer_quality generate` at `0ba2e683fd75358d75fffec57b98052d16a6ec34`, 2026-12-10T20:21:32Z
- generator: ollama llama3.2:3b; retrieval: hybrid rrf_k=60, no rewrite, top 5
- judge: Claude sonnet via Claude CLI (app provider 'claude')
- sample: {'n': 50, 'seed': 0}, gold labels {'SUPPORT': 32, 'CONTRADICT': 18}
- intervals: 95% bootstrap over answers, 1000 resamples, seed 0

| metric | value |
|---|---|
| verdict accuracy (no judge) | 0.760 [0.640, 0.860] (n=50) |
| verdict accuracy, gold abstract in top 5 | 0.750 [0.604, 0.854] (n=48) |
| faithfulness (judged) | 0.850 [0.780, 0.913] (n=50) |
| answer relevance 1-5 (judged) | 3.860 [3.500, 4.200] (n=50) |
| answer relevance 4 or 5 (judged) | 0.620 [0.480, 0.760] (n=50) |

Verdicts given: {'NOT ENOUGH INFORMATION': 5, 'CONTRADICTED': 22, 'SUPPORTED': 23, None: 0}. Judge replies that could not be parsed: 0 of 50.
