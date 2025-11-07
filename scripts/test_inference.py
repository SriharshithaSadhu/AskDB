import os
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def run(prompt: str, model_id: str):
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id)
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(**inputs, max_length=128)
    print(tokenizer.decode(outputs[0], skip_special_tokens=True))

if __name__ == "__main__":
    model_id = os.environ.get("ASKDB_NL2SQL_MODEL") or input("Enter model id (e.g., YourUserName/nl2sql-askdb): ")
    prompt = (
        "Schema: students(id, name, score)\n"
        "Question: Show students who scored above 90.\n"
        "SQL:"
    )
    run(prompt, model_id)
