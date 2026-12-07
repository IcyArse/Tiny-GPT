Hi, I started on this journey of making my own tokenizer -> GPT to try and teach myself these systems.

I have been successful in just that, you can find the log of me teaching myself these concepts in all the jupyter notebooks withing the repo.
They're very messy, but if you can make sense of it they might be of help. I don't think I bring anything new to this field, other than
maybe connecting my own inhouse tokenizer to the custom made GPT, in this branch/repo you'll find the simplest version of gpt. However, I'm coming back to this GPT to make it better and potentially add more modern architecture to it along the way. For starters, to-do list will be to improve learning-rate implementations, encoder-decoder architecture, ways to add limitations to the model, and I'm very interested in the newly proposed sleep framework(this will probably be in far future.)

Raw code download capable of generating not very sensible text, after being trained on the Shakespeare dataset(I have spelled Shakespeare wrong everywhere, just ignore it)
But very capable of learning and to be scalled with your machine and whatever data you give to it. It also contains a "tokenizer_calls.py" file
which contains examples for how you can also train your tokenizer on the specific dataset you're trying to use for maximum efficiency. I recommend
almost always using the "RegexTokenizer.py" It is far faster than the basic one, also implements regex keeping your tokens nice and clean,
and implements special tokens for you. For special tokens, you  can call register_special_tokens() function from the tokenizer, while training, you can also
look at the declared special tokens in the payload.json file for your specific tokenizer instance(If you choose to save it after the training. Saving just needs 'save' parameter to be true and a name to be provided which isn't already in use.)
RegexTokenizer also trains far quicker than the rest, using a seperate underlying training algorithm which diverges from the simple
looping over the text for each merge of two most occuring tokens, and for the calculations of the said most occuring tokens. It works on directly
calculating how many times a certain 'word' derived from regex occurs, and then if two characters/tokens are next to eachother within that word
we can very simply, add the occurences of the tokens in all the different words and then add the occurences of the word themselves to it.

I'll be updaring this very messy readme very soon(tm, hope so.)
