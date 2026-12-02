import time
from pathlib import Path
from Tokenizer.BaseTokenizer import BaseTok

class TokenizerBasic(BaseTok):
        def __init__(self):
                self.tokens = []
                self.merges = {}
                self.vocab = {}
        
        def train(self, text, vocab_length=256, verbose=False, save=False, name: str=None):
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
                self.tokens = text.encode("utf-8")
                self.tokens = list(map(int, self.tokens))

                if verbose:
                        checkpoint = time.perf_counter()
                        print(f"Mapping initial text into tokens: {checkpoint - start:.4f} seconds")

                if vocab_length > 256:
                        bpe_iter = vocab_length - 256
                        self.merges = {}

                        for i in range(bpe_iter):
                                idx = 256 + i
                                pair = self._max_id(self._stats(self.tokens))
                                self.tokens = self._merge(idx, pair, self.tokens)     

                                if verbose:
                                        print(f"Merging {pair} New id added: {idx}")
                                        checkpoint = time.perf_counter()
                                        print(f"Time elasped at merge: {checkpoint - start:.4f} seconds")

                                self.merges[pair] = idx # Most important variable, gives us information about what merges are made and in what order, so we can use that information while encoding a piece of text into this tokenizers format.

                        self.vocab = {idx: bytes([idx]) for idx in range(256)} # Base line for our vocab(SECOND MOST IMPORTANT VARIABLE), links upto 256 to their byte counterpart.
                        for (i, j), idx in self.merges.items():
                                self.vocab[idx] = self.vocab[i] + self.vocab[j] # Adds rest of the ids to vocab, from merges. Since merges goes in order of when merges were made, vocab[i] and vocab[j] will already be in vocab, so a new id is linked to a byte combination of them.
                        if verbose:
                                checkpoint = time.perf_counter()
                                print(f"Time elasped at making the vocab: {checkpoint - start:.4f} seconds")

                        if save:
                                folder.mkdir(parents=True)
                                self._save(name=name)
                        return self.tokens, self.merges, self.vocab
                else:
                        return self.tokens

        def encode(self, text):
                tokens = list(text.encode("utf-8"))
                enc_merges = self.merges
                while len(tokens) >= 2:
                        astats = self._stats(tokens)
                        pair = min(astats, key=lambda p: enc_merges.get(p, float('inf'))) # Because we want to start from the pair with the lowest new token id number, since that has lowest chances of new id referencing to another id referencing to a touple. We use float('inf'), so every couple in stats which isn't present in merges(i.e. can't be merged) will be automatically set to infinite and won't bother us. (Only fails if merges is empty and there's nothing to merge and so every pair will be taken as minimum at 'inf')   
                        if pair not in enc_merges:
                                break # nothing else can be merged
                        idx = enc_merges[pair]
                        tokens = self._merge(idx, pair, tokens) # tokens will keep getting updated until there is nothing left to merge
                return tokens

        def decode(self, ids):
                binary_tokens = b"".join(self.vocab[idx] for idx in ids) # joining tokens in order, in binary.
                text = binary_tokens.decode("utf-8", errors="replace") # replace for since pure binary doesn't supports all unicode charcters(ex: 64, 128 etc.)
                return text

# basic_tokenizer = TokenizerBasic()

# tokens, merges, vocab = basic_tokenizer.tokenize_extend(text, 500, verbose=True)

# print("Tokens: ", tokens)
# print("Merges: ", merges)
# print("Vocab: ", vocab)

# print(basic_tokenizer.decode(basic_tokenizer.encode("HEYYYYY HOW YOU DOING!?!?!? I'm ok? perhaps 1234")))