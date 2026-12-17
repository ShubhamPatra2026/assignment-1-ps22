# Technical and critical analysis

How to use this file: the theory below is complete. Measured values are **not** typed in here. They are written by the code to `artifacts/analysis_a.md` and `artifacts/analysis_b.md` from your own run. Lines marked **[WRITE]** need your team's interpretation.

<!-- cell:theory_a -->
## Metric definitions: Pipeline A

Let $Q$ be the questions, $C_q = (c_1, \dots, c_{10})$ the ranked candidates for question $q$, and $G_q$ its set of distinct correct answers.

**When is a candidate correct?** After lower-casing and removing punctuation and articles:

$$F_1(c, g) = \frac{2PR}{P+R}, \quad P = \frac{|c \cap g|}{|c|}, \quad R = \frac{|c \cap g|}{|g|}, \qquad \text{correct if } F_1 \ge 0.5 \text{ (main) or } c = g \text{ (exact match)}$$

Only answers that at least two people agree on count as correct (the consensus, a span confirmed by a validator, or the same span from two crowdworkers). Spans that match each other under the rule above are merged into one relevant answer. The results table also shows the scores when every raw crowd answer counts.

**Recall@K.** QA and information retrieval use two versions. We report the first and store both:

$$\text{Recall@}K = \frac{1}{|Q|}\sum_{q} \mathbb{1}\left[\exists\, k \le K : c_k \text{ correct}\right], \qquad \text{set-Recall@}K = \frac{1}{|Q|}\sum_q \frac{|\{g \in G_q \text{ found in top } K\}|}{|G_q|}$$

**Mean Reciprocal Rank**, where $r_q$ is the rank of the first correct candidate (the term is 0 if there is none):

$$\text{MRR} = \frac{1}{|Q|}\sum_q \frac{1}{r_q} = \sum_{k=1}^{10} \frac{\text{Recall@}k - \text{Recall@}(k-1)}{k}$$

The second form follows because Recall@$k$ − Recall@$(k-1)$ is the share of questions with $r_q = k$. It is checked in the unit tests. It shows that **MRR is a discounted sum of the gains in the Recall@K curve**, and that $\text{MRR} - \text{Recall@}1 = \sum_{k \ge 2} \Delta\text{Recall@}k / k$.

**Mean Average Precision.** Only candidates that find a *new* correct answer count as useful:

$$\text{AP}_q = \frac{1}{|G_q|}\sum_{k=1}^{10} \frac{\#\text{useful}_{\le k}}{k} \cdot \#\text{new}_k, \qquad \text{MAP} = \frac{1}{|Q|}\sum_q \text{AP}_q$$

If $|G_q| = 1$ for every question, AP $= 1/r_q$ and **MAP = MRR**. The two differ only where annotators gave different answers.

**No-answer decision and confidence.** With null logit $s_\varnothing$ (the minimum over all windows) and best span logit $s_1$, the system abstains when $s_\varnothing - s_1 > \tau$. Confidence is a softmax over all pooled spans plus the option $s_\varnothing - \tau$, divided by a temperature $T$. Both $\tau$ and $T$ are fitted on separate train-split questions, never on the evaluation sample.

$$\text{ECE} = \sum_b \frac{n_b}{n} \left| \text{accuracy}_b - \text{confidence}_b \right|$$

### Built-in biases

| Metric | What it rewards | What it cannot see |
|---|---|---|
| Recall@K | Any hit in the top K | Order within the top K; it can only rise as K grows, so a high K always looks good |
| MRR | An early first hit | Everything after the first hit; moving from rank 1 to 2 costs 0.50, from 9 to 10 only 0.01 |
| MAP | Finding all correct answers early | Depends on how completely annotators marked the answers |
| Token-F1 / exact match | Word overlap with the gold span | Meaning: "not guilty" and "guilty" share a token (F1 = 0.67), while "car" and "vehicle" score 0 |
| All of them | Order | The confidence values: a wrong answer at 0.99 costs the same as a wrong answer at 0.20 |
<!-- /cell -->

## Interpretation guide: diminishing returns (Critical Analysis 1)

1. State the cut-off K* and the rule behind it. The code uses two. Rule 1: after K, the remaining candidates add less than 0.02 recall each on average. Rule 2: 95% of Recall@10 is reached. If they differ, say so and give a range. The bootstrap range shows how much K* depends on the sample.
2. Turn recall into questions: with 375 answerable questions, 0.0027 is one question. Ignore "gains" of one or two questions.
3. Explain *why* the curve flattens, using the measured overlap of ranks 2-10 with rank 1 (new boundaries for the same guess) and the number of questions with no correct span at all.
4. **[WRITE]** Say who pays for a larger K: a person reading the list, or a re-ranker/LLM that has to process it. The useful K differs between them.

## Interpretation guide: low Recall@1, high MRR (Critical Analysis 2)

1. First state the limit: if Recall@1 = 0 for a question, its reciprocal rank is at most 0.5. The assignment's "low Recall@1 but high MRR" therefore means a correct span at rank 2 or 3, or a system-level gap between the two averages.
2. Separate the two causes the code isolates. *Boundary*: the top span overlaps the right one, so the model understood but cut differently. *Distractor*: the top span is elsewhere, usually another entity of the same type.
3. Compare conf(rank 2) / conf(rank 1) in near misses and in correct cases. A ratio near 1 in near misses means the model is hesitating and its confidence is informative. A low ratio there means overconfident ordering.
4. Leave out the questions where the final output was "no answer". The code lists them apart, because their mistake is the abstention.
5. **[WRITE]** Pick two real cases from the table and explain what misled the model. `analysis_a.md` prints the article text around both spans.

<!-- cell:theory_b -->
## Metric definitions: Pipeline B

**Second check for unanswerable questions.** Besides writing an answer, the LLM is asked whether the passages state the answer at all. With $p$ the probability of its first word, the system abstains when

$$P(\text{not stated}) = \frac{p(\text{No})}{p(\text{Yes}) + p(\text{No})} > \tau_B$$

$\tau_B$ depends on the model, because each LLM has its own scale. It was fitted on separate train-split questions: the value that flags most unanswerable questions while at most 10% of the answerable ones are refused. The check is a trade-off, not a free gain: it catches more unanswerable questions and refuses some answerable ones.

**Faithfulness.** An LLM judge splits the answer $a$ into atomic claims $S(a)$, then checks each against the retrieved context $X$ only:

$$\text{Faithfulness}(a, X) = \frac{|\{s \in S(a) : X \text{ supports } s\}|}{|S(a)|}$$

The judge must quote its evidence. *Strict* faithfulness also requires that quote to exist in $X$, which catches a judge that invents its evidence. An abstention makes no claims, so the ratio is 0/0: it is left out of the mean and scored under unanswerable detection.

**Answer Relevance.** The judge sees only the question and the answer, never the context, and rates directness $D$ and conciseness $C$ from 1 to 5 (rescaled to 0-1 below):

$$\text{Relevance}(q, a) = (0.75\,D + 0.25\,C)\,(1 - \rho)\,\mathbb{1}[a \text{ is not circular}], \qquad \text{and } 0 \text{ if } D = 0$$

- $\rho$ is the share of repeated text: repeated trigrams, or sentences with cosine similarity above 0.9 to an earlier one.
- An answer is circular if it contains no content word that was not already in the question.
- The 0.75/0.25 weights are our choice, not a standard. Directness weighs more because the assignment puts missing the core question first.

**Why embedding similarity is not in the score.** $\cos(q, a)$ rewards repeating the question. In our judge check, the circular answer "The Marrow Bridge was designed by the designer of the bridge" gets a far higher cosine than the correct answer "Ada Penrose". We report it only as a diagnostic.

### Built-in biases

| Metric | Bias | Effect |
|---|---|---|
| Faithfulness | Blind to correctness and usefulness | Copying an irrelevant sentence scores 1.0 |
| Faithfulness | Depends on claim splitting | Restating a supported fact raises the ratio; our code removes restatements |
| Faithfulness | Depends on retrieval | A true answer is "unfaithful" if the right passage was not retrieved |
| Answer Relevance | Cannot see truth | A confident wrong name scores 1.0 |
| LLM-as-a-Judge | Can favour its own outputs, fluent text and longer text | Can inflate scores when one model writes and judges |
| LLM-as-a-Judge | A small model misses support that is phrased differently | Deflates Faithfulness; the judge audit measures how often |
| Token-F1 on generated text | Punishes correct full sentences | Understates Pipeline B compared with Pipeline A |
<!-- /cell -->

## Extractive or generative: what each can and cannot get wrong

| | Pipeline A: extractive | Pipeline B: RAG + LLM |
|---|---|---|
| Can it invent text? | No. Every output is a piece of the article | Yes, so it needs a faithfulness metric |
| Typical error | Wrong boundary, or a distractor of the same type | Missed passage, over-refusal, or an answer where none exists |
| Saying "no answer" | A tunable threshold with a measurable trade-off | An instruction the LLM may or may not follow |
| Uncertainty | Confidence for every candidate | None from this pipeline |
| Natural metric | Rank-aware, reference-based | Judge-based, partly reference-free |
| Cost on CPU | One encoder pass per window | Hundreds of prompt tokens plus generation |

## Correlation with human judgement

The assignment's main question is how well metrics agree with people, and only people can supply that data.

1. Copy `artifacts/human_ratings/TEMPLATE.csv` to `artifacts/human_ratings/<name>.csv` for each team member. Work independently, and do not open `row_key.json`.
2. Rate 1-5: **correctness** against the gold answer, **faithfulness** to the `context` column only, **relevance** to the question only. Give a correct abstention 5 for correctness; leave the other two empty for abstentions.
3. Re-run `python dev4_generative_eval_synthesis.py`. It adds rater agreement and the Spearman correlation of each metric with your ratings to `analysis_b.md`. No LLM calls are repeated.

$$\rho = \text{Pearson correlation of the ranks of } (x_i, y_i)$$

**[WRITE]** Then answer, with numbers from your run:
- Which metric follows human correctness best? Is it a reference-based one?
- Is any metric-to-human correlation higher than your rater agreement? It should not be; if it is, suspect a small sample.
- Find one case where people and a metric clearly disagree, and explain why.

With about 25 questions per system, correlations are rough. Report n and p, and do not rank metrics on small differences.

## Limits to state in the report

- Pipeline B is measured on 100 questions, which gives wide intervals. Quote the confidence intervals, not just the means.
- The "no answer" flag is weak in Pipeline A. `analysis_a.md` gives the numbers and the reason. Larger SQuAD 2.0 models did not fix it in our trial; training on NewsQA itself probably would, but needs a GPU.
- NewsQA questions were written from headlines and summaries, without seeing the article, so some are vague or depend on the article to make sense.
- In the default setting retrieval searches only the question's own article, because that is what the "unanswerable" label refers to. In our trial the top 4 passages held the answer for 87% of questions within the article and 56% across all loaded articles; quote the two numbers printed by your own run.
- The Pipeline A model was trained on SQuAD 2.0, not NewsQA, so the results are zero-shot transfer.

## References

- Trischler et al. (2017), *NewsQA: A Machine Comprehension Dataset*, RepL4NLP.
- Rajpurkar et al. (2018), *Know What You Don't Know: Unanswerable Questions for SQuAD*, ACL.
- Guo et al. (2017), *On Calibration of Modern Neural Networks*, ICML.
- Lewis et al. (2020), *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*, NeurIPS.
- Es et al. (2024), *RAGAS: Automated Evaluation of Retrieval Augmented Generation*, EACL (demos).
- Zheng et al. (2023), *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena*, NeurIPS.
