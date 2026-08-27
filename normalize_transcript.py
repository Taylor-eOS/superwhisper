from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "superwhisper/s1-mini"
INPUT_PATH = "input.txt"
OUTPUT_PATH = "output.txt"
STYLING = "semi-formal"
STRUCTURE = "prose"
CONTEXT = "general"
SYSTEM = "You are a text normalizer for speech-to-text transcripts. Clean the transcript and output only the cleaned text."

def load_model():
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype="auto")
    return tok, model

def normalize(tok, model, transcript, styling, structure, context):
    control = f"[Styling: {styling}] [Structure: {structure}] [Context: {context}]"
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{control}\n{transcript}"},
    ]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,)
    inputs = tok(text, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
    return tok.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)

def read_transcript(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().strip()

def write_result(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def main():
    transcript = read_transcript(INPUT_PATH)
    tok, model = load_model()
    cleaned = normalize(tok, model, transcript, STYLING, STRUCTURE, CONTEXT)
    write_result(OUTPUT_PATH, cleaned)
    print(cleaned)

if __name__ == "__main__":
    main()
