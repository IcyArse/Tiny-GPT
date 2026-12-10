import pickle
import json
import numpy as np
from pathlib import Path

class BaseTok():
        def __init__(self):
                self.tokens = []
                self.merges = {}
                self.vocab = {}

        def _stats(self, ids, couples=None):
                if couples is None:
                        couples = {}
                for pair in zip(ids, ids[1:]):
                        couples[pair] = couples.get(pair, 0) + 1
                return couples

        def _max_id(self, stats):
                max_id = max(stats, key=stats.get)
                return max_id

        def _merge(self, idx, pair, tokens):
                new_tokens = []
                i = 0

                while i < len(tokens):
                        if i < len(tokens) - 1 and tokens[i] == pair[0] and tokens[i+1] == pair[1]:
                                new_tokens.append(idx)
                                i += 2
                        else:
                                new_tokens.append(tokens[i])
                                i += 1
                                
                return new_tokens

        def _save(self, name):
                folder = self.folder + f"\\{name}"
                print(folder)
                
                with open(f"{folder}\\merges.pkl", 'wb') as f:
                        pickle.dump(self.merges, f)
                        print("Merges Saved!")

                with open(f"{folder}\\vocab.pkl", 'wb') as f:
                        pickle.dump(self.vocab, f)
                        print("Vocab Saved!")

                with open(f"{folder}\\payload.json", 'w') as f:
                        data = {"vocab_size": self.vocab_size, "special_tokens": self.special_tokens}
                        json.dump(data, f, indent=4)

        def tokenize(self, path: str, special: str='true', verbose: bool=False):
                i = 0
                enc = list()
                tokens_path = path.split('.')[0] + "_Tokens.npy"

                if not Path(tokens_path).is_file():
                        
                        with open(path, 'r', encoding="utf-8") as f: 
                                if verbose:
                                        print("Tokenization started...")
                                for line in f:
                                        if verbose:
                                                print("On line: ", i)
                                                i += 1
                                        enc.extend(self.encode(line, allowed_special=special))

                        if self.vocab_size > 32767:
                                np.save(tokens_path, np.array(enc, dtype=np.uint32))
                        else:
                                np.save(tokens_path, np.array(enc, dtype=np.uint16))

                return np.load(tokens_path).astype(np.int64)
