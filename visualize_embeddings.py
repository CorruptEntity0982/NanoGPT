import numpy as np
import torch


class ModelConfigs:
    vocabulary: str = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
    sentence = str
    token_ids = []
    checkpoint = torch.hub.load_state_dict_from_url(
        "https://huggingface.co/n8cha/nanoGPT-shakespeare-char/resolve/"
        "e1ed3c361f21bb16f3cf9060c0606beeea41de2e/pytorch_model.bin",
        map_location="cpu",
        weights_only=True,
        file_name="shakespeare-nanogpt-e1ed3c3.bin",
    )

    def __init__(self,sentence):
        self.sentence = sentence
        self.token_ids = [self.vocabulary.index(character) for character in sentence]

    def get_token_ids(self):
        return self.token_ids

sentence = input("Enter sentence: ")
configs = ModelConfigs(sentence)

token_ids = configs.get_token_ids()
embedding_table = configs.checkpoint["transformer.wte.weight"]  # (65, 384)
sentence_embeddings = embedding_table[token_ids]       # (T, 384)

print("Token IDs:", token_ids)
print("Sentence embeddings:", sentence_embeddings.shape)
print("Embedding table shape:", embedding_table.shape)

# Add one position vector to each token vector.
T = len(token_ids)
position_vectors = configs.checkpoint["transformer.wpe.weight"][:T]
x = (sentence_embeddings + position_vectors).numpy()  # (T, 384)

# The first block normalizes each token before the attention projections.
centered = x - x.mean(axis=-1, keepdims=True)
variance = (centered ** 2).mean(axis=-1, keepdims=True)
scale = configs.checkpoint["transformer.h.0.ln_1.weight"].numpy()
x_norm = centered / np.sqrt(variance + 1e-5) * scale

# The checkpoint stacks the query, key, and value weights along the rows.
w_qkv = configs.checkpoint["transformer.h.0.attn.c_attn.weight"].numpy()  # (1152, 384)
w_query, w_key, w_value = np.split(w_qkv, 3, axis=0)  # (384, 384) each
size_query = w_query.shape[0]
size_key = w_key.shape[0]
size_value = w_value.shape[0]

print("Query matrix shape:", w_query.shape)
print("Key matrix shape:", w_key.shape)
print("Value matrix shape:", w_value.shape)

num_heads = 6
head_size = 64

# Project each token, then arrange the result as (head, token, coordinate).
Q = (x_norm @ w_query.T).reshape(T, num_heads, head_size).transpose(1, 0, 2)
K = (x_norm @ w_key.T).reshape(T, num_heads, head_size).transpose(1, 0, 2)
V = (x_norm @ w_value.T).reshape(T, num_heads, head_size).transpose(1, 0, 2)

print("Q shape:", Q.shape)
print("K shape:", K.shape)
print("V shape:", V.shape)


"""
Embedding Matrix - 65 X 384
Position Matrix - 256 X 384
Number of layers  - 6
Query Matrix - 64 X 384
Key Matrix - 64 X 384
Value Matrix - 64 X 384
"""