
## Returning documents
Notes for yourself (`NOTEBOOK.md`, `TURN.md`, `TOOLS_USED.md`), code and stress files: write them as files.
A document written for others is written as a **plain text file** under the exact name given here. The
orchestrator asks for these files explicitly and files each under its final name afterwards:

{DOC_FILES}

Then check that each file exists and is complete (`wc -w <file>`). Your final message is short: {FINAL_MESSAGE}
Do not repeat a document in the message.

Only if the write of such a file is refused: return that document as text in your final message instead, between
markers exactly like this, with nothing after the last one, and do not work around the refusal in any other way:

```
==== FILE: <the final path, relative to {WORK}> ====
<the full text of the file>
==== END FILE ====
```
