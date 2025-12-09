A lightweight, educational implementation of a GPT-style character-level language model, trained on the Tiny Shakespeare dataset.
This project reproduces key components of the GPT architecture from scratch using pure PyTorch, including token embeddings, positional embeddings, autoregressive generation, batching, and a full training loop.

Features:
- Character-level tokenization & vocabulary building
- Train/validation dataset split
- Custom batching/dataloader utilities
- Token & positional embedding layers
- Simple GPT-style language model head
- Autoregressive text generation (next-token sampling)
- Training loop with AdamW optimizer
- GPU support (CUDA auto-detection)

Project Structure:
.
├── model.py (embedded in notebook/script)
├── input.txt            # Tiny Shakespeare dataset (downloaded automatically)
├── README.md
└── mini_gpt.py          # Main script (your code)

How It Works:
This project follows the foundations introduced in the Karpathy makemore and GPT tutorials.

1. Tokenization
Characters are mapped to integers via:

stoi = { ch:i for i, ch in enumerate(chars) }
itos = { i:ch for i, ch in enumerate(chars) }

2. Embedding Layers
nn.Embedding(vocab_size, vocab_size) for token embeddings

nn.Embedding(block_size, n_embd) for positional embeddings

These are added together to give each token position information.

3. Language Modeling Head
A simple linear layer projects embeddings → logits, which predict the next character.

4. Training Objective
Cross-entropy loss over all next-character predictions.

5. Text Generation
Autoregressive loop:
- Feed the current sequence
- Sample the next character
- Append
- Repeat
Produces new Shakespeare-like text from scratch.

Installation
Clone the repo:
git clone https://github.com/your-username/mini-gpt
cd mini-gpt

Install dependencies:

pip install torch wget

Running the Model
Run the script:
python mini_gpt.py

The script:
- Downloads input.txt automatically
- Trains the model
- Prints generated text when complete

Example Output
And I, to see thee star of men and glory,
Let the red morn to my body still:

(Your output will vary depending on training time, seed, and sampling.)

What You’ll Learn
This project is a great intro to building GPT-like models from scratch:

- How token and positional embeddings work
- How autoregressive transformers generate text
- How batching and dataset indexing works in PyTorch
- How gradient descent optimizes sequence models
- How to use softmax sampling for generation

Perfect for students, researchers, and anyone learning modern NLP fundamentals.

Future Improvements
Some potential next steps:
- Add multi-head self-attention
- Switch from bigram → transformer block
- Add dropout & layer normalization
- Train on a larger dataset
- Save/load model checkpoints

Acknowledgments
Inspired by Andrej Karpathy’s Makemore, minGPT, and educational content on building transformers from scratch.
