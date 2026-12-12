# Small LLM with LoRA adapters

Starting point for the rung 'small_llm': one approved small language model, its weights frozen, with LoRA
adapters and a classification head on the last token. Nothing is generated; the model is used as a classifier.
Change the two lines below; the code reads the base model's name from here.

rung: small_llm
base_model: CHANGE_ME
predicted_primary: CHANGE_ME
