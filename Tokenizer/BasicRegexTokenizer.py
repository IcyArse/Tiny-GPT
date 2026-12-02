import time
import regex as re
from pathlib import Path
from Tokenizer.BaseTokenizer import BaseTok

class RegexTokenizer(BaseTok):
        def __init__(self):
                self.pattern = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
                super().__init__()

        def train(self, text, vocab_length=255, verbose=False, save=False, name: str=None):
                if self.name:
                        raise TypeError("Can not train a pre-trained model, to train initializa a name-less instance and name the tokenizer during training.")
                if save:
                        # Just a check before starting training, so time isn't wasted with a late save error.
                        folder = Path(self.folder + f"\\{name}")
                        if not name:
                                raise ValueError("No name specified for the save configration.")
                        else: 
                                Path(self.folder).mkdir(parents=True, exist_ok=True)
                                if folder.is_dir():
                                        raise ValueError("Tokenizer already exists, re-check the file/given name.")
                                
                start = time.perf_counter()
                pattern = re.compile(self.pattern)
                text = re.findall(pattern, text)
                
                if verbose:
                        checkpoint = time.perf_counter()
                        print(f"Implementing Regex Pattern: {checkpoint - start:.4f} seconds")
                        start = checkpoint

                for i in range(len(text)):
                        x = list(text[i].encode("utf-8"))
                        self.tokens.append(x)
                if verbose:
                        #print("Tokens: ", self.tokens)
                        print(len(self.tokens))
                        print(len({tuple(token) for token in self.tokens}))

                        checkpoint = time.perf_counter()
                        print(f"Mapping initial text into tokens: {checkpoint - start:.4f} seconds")
                        start = checkpoint
                        pass

                if vocab_length > 255:
                        bpe_iter = vocab_length - 256

                        for i in range(bpe_iter):
                                idx = 256 + i

                                couples = {}
                                for ids in self.tokens:
                                        couples = self._stats(ids, couples)
                                max_pair = self._max_id(couples)

                                if verbose:
                                        checkpoint = time.perf_counter()
                                        print(f"Time spent in mapping the couples: {checkpoint - start:.4f} seconds")
                                        start = checkpoint

                                self.tokens = [self._merge(idx, max_pair, x) for x in self.tokens]
                                self.merges[max_pair] = idx

                                if verbose:
                                        print(max_pair, couples[max_pair])
                                        print(f"Merging {max_pair} New id added: {idx}")
                                        checkpoint = time.perf_counter()
                                        print(f"Time spent Merging: {checkpoint - start:.4f} seconds")
                                        start = checkpoint

                        self.vocab = {idx: bytes([idx]) for idx in range(256)}
                        for (i, j), idx in self.merges.items():
                                self.vocab[idx] = self.vocab[i] + self.vocab[j]
                        if verbose:
                                checkpoint = time.perf_counter()
                                print(f"Vocab made at: {checkpoint - start:.4f} seconds")

                        if save:
                                folder.mkdir(parents=True)
                                self._save(name=name)

                        return self.tokens, self.merges, self.vocab
                else:
                        return self.tokens

        def encode(self, text):
                return super().encode(text)

        def decode(self, ids):
                return super().decode(ids)

#tokens, merges, vocab = rtokenizer.train(text, 4000, True)

# print('----------------------------------------------------------------------------')
# print("Number of tokens: ", len(tokens))
# print('----------------------------------------------------------------------------')
# print(rtokenizer.encode("HELLO WORL I MISS LA I WANNA TALK TO HER MORE 29384293484           def help() ME!!!!!!!! please. I'm AAAAAAA SHE'S"))
# print(rtokenizer.decode(rtokenizer.encode("HELLO WORL I MISS LA I WANNA TALK TO HER MORE 29384293484           def help() ME!!!!!!!! please. I'm AAAAAAA SHE'S")))

# with open(f"{text_file}\\merges.pkl", 'wb') as f:
#         pickle.dump(merges, f)
#         print("Merges Saved!")

# with open(f"{text_file}\\vocab.pkl", 'wb') as f:
#         pickle.dump(vocab, f)
#         print("Vocab Saved!")

"""
Merges & Vocab Comparison for two models
"""

# output_file =  open(f"output.txt", "w+")

# merges_list = []
# mergesadv_list = []
# for i, j in merges.items():
#         merges_list.append(f"Normal: {i} : {j}")
# for i, j in mergesadv.items():
#         mergesadv_list.append(f"Adv: {i} : {j}")

# vocab_list = []
# vocabadv_list = []
# for i, j in vocab.items():
#         vocab_list.append(f"Normal: {i} : {j}")
# for i, j in vocabadv.items():
#         vocabadv_list.append(f"Adv: {i} : {j}")

# for i in range(len(merges_list)):
#         te = f"{merges_list[i]}   {mergesadv_list[i]}\n"
#         print(te)
#         output_file.write(te)

# for i in range(len(vocab_list)):
#         te = f"{vocab_list[i]}   {vocabadv_list[i]}\n"
#         print(te)
#         output_file.write(te)