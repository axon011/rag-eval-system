# SciFact answers scored with RAGAs

The same 50 answers as `scifact_answers.json`, scored again with the ragas library. Means over claims with a 95% bootstrap interval (1000 resamples, seed 0).

- command: `python -m eval.ragas_run` at `106d3c7be80783dd1ad6080a17799aa216108826`
- date (UTC): 2026-12-11T10:35:48Z
- ragas 0.4.4; judge: Claude sonnet via Claude CLI (app provider 'claude'), no local settings loaded; embeddings: sentence-transformers/all-MiniLM-L6-v2
- judge calls: 354 made in total over all runs, 0 by the run that wrote this file, 250 replies used (cap 400)
- answers: `eval/results/scifact_answers.json` (generator ollama llama3.2:3b, hybrid, top 5)

| metric | value | how it ran |
|---|---|---|
| faithfulness | 0.712 [0.634, 0.780] (n=50) | ragas.metrics.collections.Faithfulness (LLM: statement split + NLI, 2 calls) |
| answer_relevancy | 0.661 [0.591, 0.721] (n=50) | ragas.metrics.collections.AnswerRelevancy (LLM + embeddings, strictness=2) |
| context_recall | 0.960 [0.910, 1.000] (n=50) | ragas.metrics.collections.ContextRecall (LLM, reference = SciFact gold rationale sentences) |
| context_precision | 0.216 [0.192, 0.240] (n=50) | ragas.metrics.IDBasedContextPrecision (no LLM, reference ids = SciFact qrels) |

Context precision has a ceiling here: most claims have one relevant abstract and the pipeline retrieves 5, so the best possible score is usually 0.2. The mean ceiling over these claims is 0.248.

## ragas faithfulness against the own judge

Both judges are Claude Sonnet and both read the same five abstracts. They differ in the prompt: ragas first rewrites the answer into standalone statements, then judges each one; the own judge splits and judges in one call.

| | value |
|---|---|
| claims scored by both | 50 |
| own judge faithfulness | 0.850 |
| ragas faithfulness | 0.712 |
| mean difference, ragas minus own (paired) | -0.137 [-0.192, -0.087] (n=50) |
| Spearman rank correlation | 0.679 [0.477, 0.817] (n=50) |
| claims with exactly equal scores | 14 |
| claims within 0.1 | 20 |
| ragas lower / higher | 32 / 4 |

### Where the gap comes from: verdict statements

The answers start with a verdict (SUPPORTED, CONTRADICTED, NOT ENOUGH INFORMATION) and often repeat it ("The claim is supported by the sources"). The own judge's prompt says to ignore the verdict. ragas turns it into statements and asks whether the abstracts imply them, which they often do not, since the abstracts never mention the claim. Verdict statements are found with a regex (`VERDICT_STATEMENT`).

| | value |
|---|---|
| ragas statements | 249 |
| of which verdict statements | 57 |
| verdict statements judged unsupported | 38 of 70 unsupported statements |
| ragas faithfulness without verdict statements | 0.819 [0.734, 0.888] (n=50) |
| difference to own judge without verdict statements (paired) | -0.031 [-0.072, +0.006] (n=50) |

## Largest disagreements

### claim 48: ragas 0.14, own judge 0.75

- claim: A total of 1,000 people in the UK are asymptomatic carriers of vCJD infection.
- gold CONTRADICT, answer verdict NOT ENOUGH INFORMATION
- own judge, unsupported: "There is no information provided about the prevalence of asymptomatic carriers of vCJD infection in the general population or in specific groups in the UK."
- ragas, unsupported: "The answer to whether the claim is supported or contradicted by the sources is NOT ENOUGH INFORMATION."; "The claim that a total of 1,000 people in the UK are asymptomatic carriers of vCJD infection is not supported by the sources."; "The claim that a total of 1,000 people in the UK are asymptomatic carriers of vCJD infection is not contradicted by the sources."; "The finding that a high proportion of archived appendix specimens were valine homozygous for PRNP codon 129 suggests a possible link between vCJD carrier status and certain genetic markers."; "The sources provide no information about the prevalence of asymptomatic carriers of vCJD infection in the general population of the UK."; "The sources provide no information about the prevalence of asymptomatic carriers of vCJD infection in specific groups in the UK."
- why (my reading): the answer says NOT ENOUGH INFORMATION. ragas made 7 statements, 3 of them the verdict ("not supported", "not contradicted", "NOT ENOUGH INFORMATION"), and rejected all 3. It also rejected "the sources provide no information about prevalence", rightly: the abstract reports 493 per million. The own judge counted the verdict sentence as supported.

### claim 3: ragas 0.50, own judge 1.00

- claim: 1,000 genomes project enables mapping of genetic sequence variation consisting of rare variants with larger penetrance effects than common variants.
- gold SUPPORT, answer verdict NOT ENOUGH INFORMATION
- own judge, unsupported: none
- ragas, unsupported: "The claim is not supported by the sources."; "The claim is not contradicted by the sources."
- why (my reading): 2 of ragas' 4 statements are the two halves of the verdict ("not supported", "not contradicted"), rejected as statements about a claim the abstracts never mention. The own judge was told to ignore the verdict. Both judges accept the 2 factual statements.

### claim 1029: ragas 0.50, own judge 1.00

- claim: Reduced responsiveness to interleukin-2 in regulatory T cells is associated with greater resistance to autoimmune diseases such as Type 1 Diabetes.
- gold CONTRADICT, answer verdict CONTRADICTED
- own judge, unsupported: none
- ragas, unsupported: "The claim is contradicted by Source 2."; "Source 2 states that reduced IL-2 production underpins the autoimmune dysregulatory effects of susceptibility alleles in autoimmune diseases like Type 1 Diabetes."
- why (my reading): ragas rejected the verdict sentence and also the paraphrase of Source 2. That abstract describes a twofold IL-2 reduction in a mouse model (Idd3), not "autoimmune diseases like Type 1 Diabetes". The own judge accepted the paraphrase. Here ragas is stricter, and I think right.

### claim 1163: ragas 0.50, own judge 1.00

- claim: The DdrB protein from Deinococcus radiodurans is an alternative SSB.
- gold SUPPORT, answer verdict CONTRADICTED
- own judge, unsupported: none
- ragas, unsupported: "The answer is CONTRADICTED."; "The claim states that the DdrB protein is an alternative SSB."; "Source 1 contradicts the claim that the DdrB protein is an alternative SSB."
- why (my reading): ragas turned the verdict into 3 statements (the verdict word, a restatement of the claim, "Source 1 contradicts the claim") and rejected all 3. Both judges accept the 3 factual statements about DdrB.

Judge replies that could not be parsed: 0.
