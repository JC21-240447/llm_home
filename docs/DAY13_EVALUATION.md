# Day 13: final evaluation of Model A (task 11)

Written by `scripts/day13_score_summary.py` (day13-v2) on 2026-12-08 08:12, from part A (`docs/DAY13_AUTO_EVALUATION.md`, 2026-12-08 08:04) and 6 scorer(s).

Final model: `runs/day12/main_s44/best.pt` (tiny, dropout 0.1, 1,001,856 parameters). Criteria: the task 6 document (Tables 5-10), unchanged.

## Final evaluation table

Values for generation are shown as greedy + limits / sampling.

| Item | Guideline | Result | Meets the guideline |
| --- | --- | --- | --- |
| A1 Perplexity (test) | far below the untrained value | 11.35 (untrained 1,668; counting baseline 12.86) | **yes** |
| A2 Completion rate | >= 90 % | 100% / 100% | **yes** |
| A3 Repetition rate | <= 5 % | 0% / 0% | **yes** |
| H1 correct Japanese (mean) | >= 3.5 | 4.41 / 4.45 (all 4.43) | **yes** |
| H2 natural (mean) | >= 3.5 | 3.98 / 3.92 (all 3.95) | **yes** |
| H3 makes sense (mean) | >= 3.5 | 3.77 / 3.77 (all 3.77) | **yes** |
| H4 company terms (mean) | >= 3.5 | 4.10 / 4.16 (all 4.13) | **yes** |
| Outputs with H3 <= 2 | <= 10 % | 11% / 12% (all 12%) | **no** |
| Agreement (within 1 point) | >= 70 % per item | H1 81%, H2 80%, H3 82%, H4 86% | **yes** |

**8 of 9 judged items meet the guidelines.**

## Human scores

![human scores](figures/day13_human_scores.png)

200 outputs of the final model (100 beginnings x 2 methods), shuffled, method hidden; each output's score is the mean over the scorers (baba, meguro, otomo, sandar, shin, sugai). H4 is not scored for out-of-scope beginnings.

| Method | H1 correct Japanese | H2 natural | H3 makes sense | H4 company terms | H3 <= 2 |
| --- | --- | --- | --- | --- | --- |
| greedy+limits | 4.41 | 3.98 | 3.77 | 4.10 | 11% |
| sample | 4.45 | 3.92 | 3.77 | 4.16 | 12% |
| both | 4.43 | 3.95 | 3.77 | 4.13 | 12% |

### By kind of beginning (both methods)

| Kind | Outputs | H1 | H2 | H3 | H4 | H3 <= 2 |
| --- | --- | --- | --- | --- | --- | --- |
| Department or branch (部署・勤務地で始まる) | 40 | 4.94 | 4.78 | 4.82 | 4.93 | 0% |
| Item (項目で始まる) | 40 | 4.49 | 3.99 | 3.58 | 3.40 | 5% |
| Count or rank (人数・順位を聞く) | 40 | 4.14 | 3.57 | 3.40 | 4.25 | 15% |
| Wording not in training (学習にない言い方) | 40 | 4.51 | 4.14 | 4.23 | 4.60 | 10% |
| Key term variant (用語とその言い換え) | 20 | 4.24 | 3.64 | 3.07 | 2.83 | 10% |
| Out of scope (対象外) | 20 | 3.88 | 2.92 | 2.54 | - | 45% |

### Agreement between scorers

| Item | Within 1 point | Cohen's kappa |
| --- | --- | --- |
| H1 correct Japanese | 81% | 0.21 |
| H2 natural | 80% | 0.26 |
| H3 makes sense | 82% | 0.33 |
| H4 company terms | 86% | 0.44 |

Within 1 point is the guideline (task 6, 6-4). Kappa counts only exact agreement and removes agreement expected by chance (1 = perfect, 0 = chance), so it is a stricter reference. When most scores are 4 or 5, two scorers are often within 1 point by chance alone, so read both together.

### Problem types (outputs given the type by at least one scorer)

| Type | Outputs | Automatic check (part A, final model, greedy / sample) |
| --- | --- | --- |
| G Grammar error (文法の誤り) | 51 | - |
| R Repetition (繰り返し) | 10 | repetitive 0% / repetitive 0% |
| T Wrong term use (用語の誤り) | 74 | wrong unit 10% / wrong unit 13% |
| O Off topic (話題がずれる) | 54 | - |
| U Unfinished (途中で終わる) | 7 | unfinished 0% / unfinished 0% |
| N Invented name (存在しない名前) | 14 | - |

### Lowest and highest scored outputs

| | Method | Beginning | Text | Mean score | Types | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| low | greedy+limits | 電車が | 高は誰？ | 1.44 | G,O | 書き出しと続きがつながらない／話題がずれる; 社員データに関係のない話題/条件; 「電車が高は」は文になっていない |
| low | sample | 昼ごはんに | 多いですか。 | 1.89 | G,N,O | 書き出しと続きがつながらない／話題がずれる; 文章が成り立っていない。; 社員データに関係のない話題/条件; 「昼ごはんに多い」はつながらない |
| low | greedy+limits | 昼ごはんに | 高いですか。 | 1.89 | N,O | 書き出しと続きがつながらない／話題がずれる; 社員データに関係のない話題/条件; 「昼ごはんに高い」はつながらない |
| low | greedy+limits | 天気が | 高い社員は誰ですか。 | 2.17 | G,N,O | 書き出しと続きがつながらない／話題がずれる; 社員データに関係のない話題/条件; 「天気が高い」はつながらない |
| low | sample | 週末は | ？ | 2.17 | O,U | 文章が成り立っていない。; 社員データに関係のない話題/条件; 何を聞きたいのか分からない |
| low | sample | 横浜事業所に部長は | 平均えて。 | 2.21 | G,N,O,U | 文法・語のつながりに問題; 文章がつながっていない。意味が分からない。; 文が途中で終わっている; 「平均えて」は日本語になっていない |
| low | greedy+limits | 週末は | 誰ですか。 | 2.22 | O | 書き出しと続きがつながらない／話題がずれる; 社員データに関係のない話題/条件; 何についての「誰」か不明 |
| low | sample | 製造部門を除いて、 | が高いですか。 | 2.25 | G,O,U | 書き出しと続きがつながらない／話題がずれる; 文章がつながっていない。意味が分からない。; 「が高いですか」の前に対象となる項目がなく、文として不完全。; 比べる項目が抜けている |
| high | greedy+limits | 役職ごとの | 月収の中央値を出してください。 | 5.00 | - | - |
| high | sample | 月収が最も低い人の | 氏名と勤務地を見せてください。 | 5.00 | - | - |
| high | greedy+limits | 東京本社で | 働く社員の残業時間の中央値を出してください。 | 5.00 | - | - |
| high | greedy+limits | 福岡支社の | 社員を一覧にしてください。 | 5.00 | - | - |
| high | greedy+limits | 人事部の | 社員を一覧にしてください。 | 5.00 | - | - |

## Notes

- Generation values are for the final model (best.pt). last.pt is in part A (A1-A5 only).
- The guidelines were set in task 6 before this evaluation and are not changed here. If a guideline is revised later, the change is recorded with its date, because scores under different criteria cannot be compared directly.
