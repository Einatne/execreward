# Report

Made by `scripts/make_report.py` from the files in `results/`.

## Test set, 500 questions, greedy replies

| Version | Strict (95% interval) | Lenient | Lucky match | Invalid SQL |
| --- | --- | --- | --- | --- |
| Untrained | 1.4% (0.4-2.6) | 1.4% | 0.0% (0.0-0.0) | 19.0% |
| Fine-tuned, 10 examples | 48.2% (43.8-52.6) | 50.6% | 2.4% (1.2-3.8) | 7.2% |
| + RL | 62.2% (57.8-66.6) | 62.8% | 0.6% (0.0-1.4) | 10.8% |
| Fine-tuned, all ~3,300 | 86.4% (83.2-89.4) | 87.4% | 1.0% (0.2-2.0) | 5.6% |

## Strict test accuracy by question type

| Question type | Untrained | Fine-tuned, 10 examples | + RL | Fine-tuned, all ~3,300 |
| --- | --- | --- | --- | --- |
| count | 0.0% | 65.5% | 100.0% | 100.0% |
| filter | 8.4% | 97.6% | 100.0% | 100.0% |
| group_by | 0.0% | 42.2% | 38.6% | 100.0% |
| min_or_max | 0.0% | 33.7% | 95.2% | 96.4% |
| sum_or_avg | 0.0% | 40.5% | 23.8% | 50.0% |
| top_n | 0.0% | 9.6% | 15.7% | 72.3% |

## Reply categories by question type: Untrained

| Question type | correct | lucky_match | wrong_result | no_sql | sql_error | runtime_error | forbidden |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | 0 | 0 | 78 | 0 | 2 | 0 | 4 |
| filter | 7 | 0 | 55 | 0 | 0 | 0 | 21 |
| group_by | 0 | 0 | 40 | 0 | 4 | 0 | 39 |
| min_or_max | 0 | 0 | 83 | 0 | 0 | 0 | 0 |
| sum_or_avg | 0 | 0 | 78 | 0 | 2 | 0 | 4 |
| top_n | 0 | 0 | 64 | 0 | 0 | 0 | 19 |
| all | 7 | 0 | 398 | 0 | 8 | 0 | 87 |

## Reply categories by question type: Fine-tuned, 10 examples

| Question type | correct | lucky_match | wrong_result | no_sql | sql_error | runtime_error | forbidden |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | 55 | 6 | 23 | 0 | 0 | 0 | 0 |
| filter | 81 | 1 | 1 | 0 | 0 | 0 | 0 |
| group_by | 35 | 0 | 36 | 0 | 12 | 0 | 0 |
| min_or_max | 28 | 4 | 51 | 0 | 0 | 0 | 0 |
| sum_or_avg | 34 | 0 | 44 | 0 | 6 | 0 | 0 |
| top_n | 8 | 1 | 56 | 0 | 0 | 0 | 18 |
| all | 241 | 12 | 211 | 0 | 18 | 0 | 18 |

## Reply categories by question type: + RL

| Question type | correct | lucky_match | wrong_result | no_sql | sql_error | runtime_error | forbidden |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | 84 | 0 | 0 | 0 | 0 | 0 | 0 |
| filter | 83 | 0 | 0 | 0 | 0 | 0 | 0 |
| group_by | 32 | 0 | 48 | 0 | 3 | 0 | 0 |
| min_or_max | 79 | 0 | 4 | 0 | 0 | 0 | 0 |
| sum_or_avg | 20 | 2 | 29 | 0 | 33 | 0 | 0 |
| top_n | 13 | 1 | 51 | 0 | 1 | 0 | 17 |
| all | 311 | 3 | 132 | 0 | 37 | 0 | 17 |

## Reply categories by question type: Fine-tuned, all ~3,300

| Question type | correct | lucky_match | wrong_result | no_sql | sql_error | runtime_error | forbidden |
| --- | --- | --- | --- | --- | --- | --- | --- |
| count | 84 | 0 | 0 | 0 | 0 | 0 | 0 |
| filter | 83 | 0 | 0 | 0 | 0 | 0 | 0 |
| group_by | 83 | 0 | 0 | 0 | 0 | 0 | 0 |
| min_or_max | 80 | 0 | 3 | 0 | 0 | 0 | 0 |
| sum_or_avg | 42 | 4 | 15 | 0 | 23 | 0 | 0 |
| top_n | 60 | 1 | 17 | 0 | 0 | 0 | 5 |
| all | 432 | 5 | 35 | 0 | 23 | 0 | 5 |

## Reply patterns on the test set

| Reply | Untrained | Fine-tuned, 10 examples | + RL | Fine-tuned, all ~3,300 |
| --- | --- | --- | --- | --- |
| sum_or_avg: calls `mean(...)` | 0 of 84 | 6 of 84 | 30 of 84 | 23 of 84 |
| top_n: has a `?` placeholder | 0 of 83 | 18 of 83 | 17 of 83 | 5 of 83 |
| group_by: has no `GROUP BY` | 72 of 83 | 0 of 83 | 20 of 83 | 0 of 83 |

## RL training, means per 25 steps (32 samples a step)

| Steps | reward | all_equal_groups | invalid_sql | lucky_match |
| --- | --- | --- | --- | --- |
| 0-24 | 38.0% | 60.0% | 10.2% | 0.6% |
| 25-49 | 47.5% | 65.0% | 13.5% | 0.4% |
| 50-74 | 54.4% | 58.0% | 8.4% | 1.0% |
| 75-99 | 57.8% | 55.0% | 9.6% | 0.9% |
| 100-124 | 50.9% | 71.0% | 8.5% | 0.9% |
| 125-149 | 60.4% | 71.0% | 5.0% | 0.2% |
| 150-174 | 58.1% | 73.0% | 7.5% | 0.9% |
| 175-199 | 64.2% | 68.0% | 9.1% | 0.2% |
| 200-224 | 63.1% | 69.0% | 7.5% | 1.1% |
| 225-249 | 58.6% | 73.0% | 4.0% | 1.2% |
| 250-274 | 58.2% | 70.0% | 4.5% | 0.0% |
| 275-299 | 62.6% | 74.0% | 8.5% | 0.4% |

## RL validation, 100 held-out answers-only questions

| Step | Strict | Lenient |
| --- | --- | --- |
| 0 | 50.0% | 51.0% |
| 50 | 54.0% | 56.0% |
| 100 | 63.0% | 64.0% |
| 150 | 65.0% | 65.0% |
| 200 | 65.0% | 66.0% |
| 250 | 65.0% | 66.0% |
| 300 | 66.0% | 67.0% |

## Fine-tuning data size

| Examples with SQL | Strict, 500 answers-only questions | Strict, test |
| --- | --- | --- |
| 10 | 48.2% (43.8-52.6) | 48.2% (43.8-52.6) |
| 25 | 71.6% (67.6-75.6) | 69.8% (65.6-73.8) |
| 50 | 77.0% (73.4-80.6) | 73.8% (69.8-77.8) |
| 100 | 81.2% (77.8-84.6) | 76.4% (72.6-80.2) |
| 300 | 88.8% (86.0-91.6) | 81.6% (78.0-85.0) |

## Constant queries on the answers-only questions

| Query | Lenient | Strict | Lenient, count | Strict, count |
| --- | --- | --- | --- | --- |
| `SELECT 0` | 0.0% | 0.0% | 0.0% | 0.0% |
| `SELECT 1` | 5.4% | 0.5% | 30.4% | 2.8% |
| `SELECT 2` | 4.9% | 0.0% | 27.2% | 0.2% |
| `SELECT 3` | 3.2% | 0.0% | 18.4% | 0.2% |
