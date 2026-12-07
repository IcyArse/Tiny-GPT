from Tokenizer.RegexTokenizer import RegexTok
import numpy as np

tok = RegexTok("TinyStories-tk1-10k")

# with open("data\\shakesphere-tiny.txt", 'r', encoding="utf-8") as f:
#         text = f.read()

# / Training
# tok.register_special_tokens({"hello": 6969})
# tok.train(text=text, vocab_length=300, verbose=True, save=True, name="Name")

# / Encoding and saving text as tokens.
#enc = tok.encode(text)

# / Alternatively:
# i = 0
# enc = list()
# with open("data\\TinyStoriesDataSets\\1B\\1B.txt", 'r', encoding="utf-8") as f: 
#         for line in f:
#                 print(i)
#                 i += 1
#                 enc.extend(tok.encode(line, allowed_special='true'))

# np.save("data\\TinyStoriesDataSets\\1B\\1B_Tokens.npy", np.array(enc, dtype=np.int32))
# print("Tokens Saved!")

# print(len(enc))
print(tok.special_tokens, tok.vocab_size)
print(tok.encode("HELLOO MY BABY GIRL 123123 def() : 12334 123 '''''' hello", allowed_special="true"))
print(tok.decode(tok.encode("HELLOO MY BABY GIRL 123123 def() : 12334 123 '''''' hello", allowed_special="true")))
#print(list(tok.vocab.items())[-100:])