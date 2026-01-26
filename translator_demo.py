from transformers import pipeline

MODELS_CACHE = {}

def get_translator(model_name):
    if model_name not in MODELS_CACHE:
        print("Loading model into memory...")
        MODELS_CACHE[model_name] = pipeline(
            "translation",
            model=model_name,
            device=-1
        )
    return MODELS_CACHE[model_name]



MODELS = {
    "1": ("Swedish", "Helsinki-NLP/opus-mt-en-sv"),
    "2": ("French",  "Helsinki-NLP/opus-mt-en-fr"),
    "3": ("German",  "Helsinki-NLP/opus-mt-en-de"),
    "4": ("Spanish", "Helsinki-NLP/opus-mt-en-es"),
    "5": ("Russian", "Helsinki-NLP/opus-mt-en-ru"),
    "6": ("Italian", "Helsinki-NLP/opus-mt-en-it")
}

def translate_long_text(translator, text, max_length=512):
    # split by blank lines first (paragraphs)
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    outputs = []

    for p in parts:
        # If a paragraph is still long, further split by sentences
        if len(p) > 800:  # char-based heuristic
            sentences = p.replace("\n", " ").split(". ")
            chunk = ""
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                candidate = (chunk + " " + s).strip()
                if len(candidate) < 800:
                    chunk = candidate
                else:
                    out = translator(chunk, max_length=max_length, truncation=True)
                    outputs.append(out[0]["translation_text"])
                    chunk = s
            if chunk:
                out = translator(chunk, max_length=max_length, truncation=True)
                outputs.append(out[0]["translation_text"])
        else:
            out = translator(p, max_length=max_length, truncation=True)
            outputs.append(out[0]["translation_text"])

    return "\n\n".join(outputs)


def main():
    # Step one is to ask user for the input text, what they want translated. 

    try:
        with open("input.txt", "r", encoding="utf-8") as f:
            text = f.read().strip()
    except FileNotFoundError:
        print("input.txt not found. Please create input.txt with the text to translate.")
        return

    if not text:
        print("No text provided. Please enter some text.")
        return
    # Next prompt the language menu, so user can select target language. 

    print("\nChoose a target language:")
    for key, (lang, _) in MODELS.items():
        print(f"{key}. {lang}")

    choice = input("\nEnter the desired language number: ").strip()
    if choice not in MODELS: 
        print("Invalid choice, exiting menu.")
        return
    
    target_language, model_name = MODELS[choice]

    # Now we need to build the translator pipeline

    translator = get_translator(model_name)

    translated = translate_long_text(translator, text, max_length=512)


    # Finally print the resulting text

    print(f"\nTarget language: {target_language}")
    print(f"Translation:")
    print(translated)

if __name__ == "__main__":
    main()