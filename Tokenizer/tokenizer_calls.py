from Tokenizer.RegexTokenizer import RegexTok

tok = RegexTok("TinyStories-tk1-10k")

with open("data\\TinyStoriesDataSets\\TinyStories-train-sample-500M.txt", 'r', encoding="utf-8") as f:
        text = f.read()

# / Training
# tok.register_special_tokens({"<|endoftext|>": 50000})
# tok.train(text=text, vocab_length=1000, verbose=True, save=True, name="Name")

enc = tok.encode(text)

# / Alternatively:
# enc = list()
# with open("data\\TinyStoriesDataSets\\TinyStories-train-sample-1B.txt", 'r', encoding="utf-8") as f: 
#         for line in f:
#                 enc.extend(tok.encode(line))

print(len(enc))
print(list(tok.vocab.items())[-100:])