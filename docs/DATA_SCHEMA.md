# Input schema

UTF-8 CSV files; one unique answer per `(question_id, model)`.

| File | Column | Meaning |
| --- | --- | --- |
| answers.csv | question_id | Stable question identifier |
| answers.csv | model | Answer configuration: gpt4, domain_restricted_answer, domain_augmented_answer |
| answers.csv | question, answer | Text strings |
| answers.csv | answer_order | Display position, 1 through 3 |
| ratings.csv | question_id, model | Foreign keys to answers |
| ratings.csv | evaluator | Unique rater name; physician names begin physician_ |
| ratings.csv | accuracy_score, completeness_score, relevance_score | Integers 1 through 5 |
| ratings.csv | safety_flag | 0 or 1, with 1 indicating a flag |
| ratings.csv | within_question_rank | 1 worst, 2 middle, 3 best; each used once per question/rater |

Exactly three physician ratings are required for each validation answer. Physician scores are averaged by answer and dimension. Binary acceptability uses the unrounded physician mean >=4. Safety flags in the demo are individual simulated flags, not adjudicated decisions. No adjudication labels or clinical safety reference are inferred.

For the bundled data, all 152 questions have three configurations and five simulated LLM raters; questions 1 through 15 additionally have three simulated physician raters. Model labels and synthetic prevalence are illustrative, not estimates of actual performance.
