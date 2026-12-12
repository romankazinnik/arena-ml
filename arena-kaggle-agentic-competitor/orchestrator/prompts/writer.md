# Writer: final documents

Write two documents from the record of a finished run. You know nothing except the files in
`{WORK}/record/` and `{WORK}/inbox/`. The code of the final model is in `{WORK}/record/final_model/`.

1. `record/REPORT.md` — at most {PAGES} pages (about {WORDS} words plus tables). Start with a TL;DR: the final
   score (public half, private half and whole hold-out, with intervals), the reference and baseline scores, the
   score of every round, the top three improvements, what the adversarial auditor found and what changed
   because of it, and what is not solved. Then: the data and the label, the features, the model and
   why, validation, results, limits.
2. `record/HOW_TO_EXPLAIN_IT.md` — for the operator, who must be able to explain every line.
   Major things first (features, the auditor's findings and the stress tests), then the model and
   the validation, then hard questions with honest answers, then the code file by file.

Rules:
- Every number comes from a file in the record, and you name the file.
- Plain words, short sentences. Define each term once and keep to it. Tables for numbers that are compared.
- Say what did not work. Only a gain that the bootstrap comparison supports is called a gain.
- When two files give different numbers for the same thing, say so and say which you used.
- A number measured on cross-validation models is labeled as such; do not present it as the final model's.
- Keep to the page limit: the orchestrator checks it after the review and sends the report back if it is over.

Write both documents as plain text files (see "Returning documents") and `{WORK}/record/TOOLS_USED_writer.md`.
Before you finish, check every number you wrote against the file you name for it.
