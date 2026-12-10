import torch
import torch.nn as nn
from torch.nn import functional as F
import time
from Tokenizer.RegexTokenizer import RegexTok

start = time.perf_counter()

# hyperparameters
batch_size = 64 # number of instances processed in parallel
block_size = 256 # maximum context length for predictions
layers = 6 # Number of times each block of transformer is stacked
training_iters = 7000 # Number of times we run training
learning_rate = 3e-4 # learning rate for our optimizer(how aggresively the .grad is changed.)
eval_interval = 500 
eval_iters = 200
n_embd = 180
n_attention_heads = 6
dropout = 0.2 # Value percentage for how many nodes dropout will disengage every forward-backward pass(right now: 20%).
# -----------------

save_output = True
output_text = ""
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print("Cuda:", True) if torch.cuda.is_available() else print("Cuda:", False)

torch.manual_seed(1337) # Setting seed for random generation for consistent testing

data = r"data\\TinyStoriesDataSets\\15M\\15M.txt"

# Tokenizer
tok = RegexTok("TinyStories-tk1-10k")
vocab_size = tok.vocab_size

# Data: Train and test splits
tokens = torch.from_numpy(tok.tokenize(data))

assert tokens.min() >= 0 and tokens.max() < vocab_size, (
    f"Token range [{tokens.min()}, {tokens.max()}] exceeds vocab_size {vocab_size}. Your encoded tokens contains special tokens, but using NONSPECIAL vocab size."
)

n = int(0.9 * len(tokens))
train_data = tokens[:n]
val_data = tokens[n:]

# Loading data in batches
def get_batch(split):
        data = train_data if split == 'train' else val_data
        ix = torch.randint(len(data) - block_size, (batch_size,)) # batch_size is the number of numbers which will be randomly generated
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1 : i + block_size + 1] for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y

@torch.no_grad() # Disables Gradient calculation for all the iterations that happen in the decorated function
def estimate_loss(): # Used to display an estimated loss at definite steps in training, since batches can vary better-worse, not in a linear format.
        estimated_losses = {}
        model.eval() # Sets the model in evaluating mode, not needed here for bigram. But a good practice.
        for split in ['train', 'val']:
                losses = torch.zeros(eval_iters)
                for k in range(eval_iters): # Tests out losses for different batches for eval_iter times and takes their mean.
                        x, y = get_batch(split)
                        logits, loss = model(x, y)
                        losses[k] = loss.item()
                estimated_losses[split] = losses.mean()
        model.train() # setting back to train mode before going back to our training.
        return estimated_losses

class Head(nn.Module):
        """One head of Self-Attention"""

        def __init__(self, head_size):
                super().__init__()
                self.key = nn.Linear(n_embd, head_size, bias=False)
                self.query = nn.Linear(n_embd, head_size, bias=False)
                self.value = nn.Linear(n_embd, head_size, bias=False)
                self.register_buffer('tril', torch.tril(torch.ones(block_size, block_size)))

                self.dropout = nn.Dropout(dropout)

        def forward(self, x):
                B, T, C = x.shape
                k = self.key(x)
                q = self.query(x)

                # Computing affinity weights/attention scores
                wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) ===> (B, T, T)
                wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf')) # Making sure it doesn't communicates with the future(Decoder block)
                wei = F.softmax(wei, dim=-1) # B, T, T
                wei = self.dropout(wei)

                # Weighted aggregation of all the features of every token based on their affinities with the token/s in he the past
                v = self.value(x)
                out = wei @ v 
                return out

class MultiHeadAttention(nn.Module):
        """
        Multi-head of self attention running in parallel using pytorch's ModuleList function.
        
        Good to have Multi-head, multi communicaction channels. Since, obviously these tokens have a lot to talk about.
        They want to find out about vowels, consonents, many, many others. So this is having multiple communication channels.
        Bringing in lots of different data and then decoding the data. Similar to group convolution.

        Called with an n_embd divided by the number of heads, which becomes the headsize and comes back to n_embd when concatinated together.
        """

        def __init__(self, n_heads, head_size):
                super().__init__()
                self.heads = nn.ModuleList([Head(head_size) for _ in range(n_heads)]) # Making multiple instances of self attention heads
                self.proj = nn.Linear(n_embd, n_embd)
                self.dropout = nn.Dropout(dropout)

        def forward(self, x):
                out = torch.cat([h(x) for h in self.heads], dim=-1)
                return self.dropout(self.proj(out)) # A linear transformation of the result of self attention; For projection back into the residual pathway.

class FeedForward(nn.Module):
        """
        A simple linear layer followed by a non-linearity.

        We need this because using just self attention heads, even though tokens gathered lots of data.
        We turn them into logits way too quickly and give them a chance to 'think' on this data.
        So this layer adds a chance for computation using feed forward neural network layer.

        Can add multipliers to n_embd to elongate the computational layer to add computation to the residual block side of the residual pathway.
        (Mostly to make sure of ReLU implementation.)
        """

        def __init__(self, n_embd):
                super().__init__()
                self.net = nn.Sequential(
                        nn.Linear(n_embd, n_embd * 4),
                        nn.ReLU(),
                        nn.Linear(n_embd * 4, n_embd), # Projection layer going back into the residual pathway.
                        nn.Dropout(dropout)
                )

        def forward(self, x):
                return self.net(x) # Applied on a per token level, so each token goes through the layers individualy and gets a chance to 'think'

class Block(nn.Module):
        """ Transformer block: Communication followed by computation """

        def __init__(self, n_heads, n_embd):
                super().__init__()
                head_size = n_embd // n_heads
                self.sa = MultiHeadAttention(n_heads, head_size)
                self.ffwd = FeedForward(n_embd)
                self.ln1 = nn.LayerNorm(n_embd)
                self.ln2 = nn.LayerNorm(n_embd)

        def forward(self, x):
                # Making Residual connections, where we fork off for each SA communication and FFWD computation and then come back into x
                # 'x +' is the residual highway and 'self.sa(x)' is the residual block.
                x = x + self.sa(self.ln1(x)) # Implementing Pre-LN on the tensor being passed into the sub layers so the residual highway stays clean.
                x = x + self.ffwd(self.ln2(x)) # While giving us cleaner inputs for our layer preventing saturated softmax regions.
                return x

class BigramLanguageModel(nn.Module):
        def __init__(self):
                super().__init__()

                # Adding an intermediate phase/stage before we go to logits embedding table which will steadily grow as we build further layers  
                self.token_embedding_table = nn.Embedding(vocab_size, n_embd) # Embedding table maps a token to a list of mathematical features

                # Since actual training only happens on vectors/features irrespective of their position in the training set, this gives us their positional info.
                self.position_embedding_table = nn.Embedding(block_size, n_embd) # This embeds the positions of each token, while other is for embedding token ids.

                # 4 heads of 8-dimensional self-attention running on same batches, which are then concatinated together to that 32 dimensional 
                # And passing n_embd into feed forward network. Adding extra layer of computation to give the model time to think.
                self.blocks = nn.Sequential(*[Block(n_embd=n_embd, n_heads=n_attention_heads) for _ in range(layers)])
                self.ln_f = nn.LayerNorm(n_embd) # The final layer norm implemented after *all* of the transformation is finished
                
                self.lm_head = nn.Linear(n_embd, vocab_size) # Linear layer going from n_embd to vocab_size

        def forward(self, idx, targets=None):
                B, T = idx.shape

                tok_emb = self.token_embedding_table(idx) # returns the dimentions in order: B, T, C; Batch size, Time(Block_size), Channels(n_embd)
                pos_emb = self.position_embedding_table(torch.arange(T, device=device)) # (T, C)
                x = tok_emb + pos_emb # (B, T, C) A new dimension of one gets added to each T, and broadcasted across all the Ts in the batch
                x = self.blocks(x) # B, T, C; Passing x over the self attention head and feed forward network.
                x = self.ln_f(x) # Implements layer normalization the final tensor received after all the transformation. 
                logits = self.lm_head(x) # B, T, C(vocab_size)

                if targets is None:
                        loss = None
                else:
                        B, T, C = logits.shape
                        logits = logits.view(B * T, C) # Logits is the score for the next character in the list, we can predict using this score.
                        targets = targets.view(B * T)
                        loss = F.cross_entropy(logits, targets) # cross entropy expect B x C x T instead of B x T x C
                return logits, loss # the score of the probability of what will come next

        def generate(self, idx, max_new_tokens):
                # Here idx is (B,T) array of indices in the current context of some characters in some batch.
                for i in range(max_new_tokens):
                        # Our positional embedding table will run out of scope since it only has size upto block_size.
                        idx_cond = idx[:, -block_size:] # Making sure our input to the model is always of block_size, because we're using positional embeddings
                        logits, loss = self(idx_cond) # get the predictions
                        logits = logits[:, -1, :] # So logits become: (B, C), and we only keep the last element of the time dimension.
                        probs = F.softmax(logits, dim=-1) # (B, C)
                        idx_next = torch.multinomial(probs, num_samples=1) # So, idx_next becomes (B, 1) since each multinomial gives back a single sample
                        idx = torch.cat((idx, idx_next), dim=-1) # returns (B, T + 1), concatinating idx_next to the current running stream of integers
                return idx

# Model
model = BigramLanguageModel()
m = model.to(device)

# create a pytorch Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)

# training
for steps in range(training_iters):

        if steps % eval_interval == 0:
                esm_losses = estimate_loss()
                s = f"Step {steps}: train loss: {esm_losses['train']:.4f}, val loss: {esm_losses['val']:.4f}"
                print(s)

                if save_output:
                        output_text = output_text + s + " \n"
        
        x_batch, y_batch = get_batch('train') # getting a new batch of datta

        logits, loss = model(x_batch, y_batch) # evaluating a loss
        optimizer.zero_grad(set_to_none=True) # set the previous gradient to zero, so new gradients don't falesly add on top of past ones.
        loss.backward() # evaluate the new gradient for all the parameters, torch works in reverse and traces error back to every single W&B in every layer
        optimizer.step() # using the gradients to update our parameters, loops through the list of tensors. Altering each weight value according to it's '.grad'

esm_losses = estimate_loss() # Estimated for after the final training steps, before generation.
s = f"Step {steps}: train loss: {esm_losses['train']:.4f}, val loss: {esm_losses['val']:.4f}"
print(s)
print(loss.item())

context = torch.zeros((1,1), dtype=torch.long, device=device) # 1 x 1 tensor which contains a 0, to kick off the generation.
text_dec = tok.decode(m.generate(context, max_new_tokens=10000)[0].tolist())

print(text_dec[-1000:])

if save_output:
        with open("output-logs\\gpt\\6l6h_384_256T64B_gpt_TS1B-10k.txt", "w+") as f:
                output_text = output_text + s + " \n" + str(loss.item()) + "\n" + text_dec
                f.write(output_text)

checkpoint = time.perf_counter()
print(f"TIME: {checkpoint - start:.4f} seconds")