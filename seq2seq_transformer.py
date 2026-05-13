import math
import torch
from torch import nn


class LexicalEmbedding(nn.Module):

    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.emb = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, x):
        return self.emb(x.long())


class LearnedPositionalEmbedding(nn.Module):

    def __init__(self, max_len, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(max_len, embedding_dim)

    def forward(self, x):

        B, T, C = x.shape

        positions = torch.arange(T, device=x.device)

        pos_emb = self.embedding(positions)

        return x + pos_emb


class LayerNorm(nn.Module):

    def __init__(self, dim, eps=1e-5):
        super().__init__()

        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))

        self.eps = eps

    def forward(self, x):

        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True)

        x = (x - mean) / torch.sqrt(var + self.eps)

        return self.gamma * x + self.beta


class MLP(nn.Module):

    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim)
        )

    def forward(self, x):
        return self.net(x)


class MultiHeadAttention(nn.Module):

    def __init__(
        self,
        input_dim,
        n_heads,
        causal_masking=False
    ):
        super().__init__()

        self.input_dim = input_dim
        self.n_heads = n_heads
        self.head_dim = input_dim // n_heads

        self.causal_masking = causal_masking

        self.query_projection = nn.Linear(input_dim, input_dim)
        self.key_projection = nn.Linear(input_dim, input_dim)
        self.value_projection = nn.Linear(input_dim, input_dim)

        self.output_projection = nn.Linear(input_dim, input_dim)

    def split_heads(self, x):

        B, T, C = x.shape

        x = x.view(B, T, self.n_heads, self.head_dim)

        return x.transpose(1, 2)

    def combine_heads(self, x):

        B, H, T, D = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.view(B, T, H * D)

    def forward(self, query, key_value):

        Q = self.query_projection(query)
        K = self.key_projection(key_value)
        V = self.value_projection(key_value)

        Q = self.split_heads(Q)
        K = self.split_heads(K)
        V = self.split_heads(V)

        scores = Q @ K.transpose(-2, -1)

        scores /= math.sqrt(self.head_dim)

        # causal mask for decoder self-attention
        if self.causal_masking:

            Tq = scores.size(-2)
            Tk = scores.size(-1)

            mask = torch.triu(torch.ones(Tq, Tk, device=scores.device), diagonal=1).bool()

            scores = scores.masked_fill(mask, -1e9)

        attention_weights = torch.softmax(scores, dim=-1)

        output = attention_weights @ V

        output = self.combine_heads(output)

        return self.output_projection(output)


class EncoderLayer(nn.Module):

    def __init__(
        self,
        dim,
        n_heads,
        mlp_hidden_dim,
        dropout=0.1
    ):
        super().__init__()

        self.norm1 = LayerNorm(dim)

        self.self_attention = MultiHeadAttention(dim, n_heads, causal_masking=False)

        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = LayerNorm(dim)

        self.mlp = MLP(dim, mlp_hidden_dim, dropout)

        self.dropout2 = nn.Dropout(dropout)

    def forward(self, x):

        attn = self.self_attention(x, x)

        x = x + self.dropout1(attn)

        x = self.norm1(x)

        ff = self.mlp(x)

        x = x + self.dropout2(ff)

        x = self.norm2(x)

        return x


class DecoderLayer(nn.Module):

    def __init__(
        self,
        dim,
        n_heads,
        mlp_hidden_dim,
        dropout=0.1
    ):
        super().__init__()

        # masked self-attention
        self.norm1 = LayerNorm(dim)

        self.self_attention = MultiHeadAttention(dim, n_heads, causal_masking=True)

        self.dropout1 = nn.Dropout(dropout)

        # cross-attention
        self.norm2 = LayerNorm(dim)

        self.cross_attention = MultiHeadAttention(dim, n_heads, causal_masking=False)

        self.dropout2 = nn.Dropout(dropout)

        # MLP
        self.norm3 = LayerNorm(dim)

        self.mlp = MLP(dim, mlp_hidden_dim, dropout)

        self.dropout3 = nn.Dropout(dropout)

    def forward(self, x, encoder_outputs):

        self_attn = self.self_attention(x, x)

        x = x + self.dropout1(self_attn)

        x = self.norm1(x)

        cross_attn = self.cross_attention(x, encoder_outputs)

        x = x + self.dropout2(cross_attn)

        x = self.norm2(x)

        ff = self.mlp(x)

        x = x + self.dropout3(ff)

        x = self.norm3(x)

        return x


class Encoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        dim,
        n_layers,
        n_heads,
        mlp_hidden_dim,
        max_len
    ):
        super().__init__()

        self.lexical_embedding = LexicalEmbedding(vocab_size, dim)

        self.positional_embedding = LearnedPositionalEmbedding(max_len, dim)

        self.layers = nn.ModuleList([

            EncoderLayer(dim, n_heads, mlp_hidden_dim)

            for _ in range(n_layers)

        ])

    def forward(self, x):

        x = self.lexical_embedding(x)

        x = self.positional_embedding(x)

        for layer in self.layers:
            x = layer(x)

        return x



class Decoder(nn.Module):

    def __init__(
        self,
        vocab_size,
        dim,
        n_layers,
        n_heads,
        mlp_hidden_dim,
        max_len
    ):
        super().__init__()

        self.lexical_embedding = LexicalEmbedding(vocab_size, dim)

        self.positional_embedding = LearnedPositionalEmbedding(max_len, dim)

        self.layers = nn.ModuleList([

            DecoderLayer(dim, n_heads, mlp_hidden_dim)

            for _ in range(n_layers)

        ])

    def forward(self, x, encoder_outputs):

        x = self.lexical_embedding(x)

        x = self.positional_embedding(x)

        for layer in self.layers:
            x = layer(x, encoder_outputs)

        return x


class Seq2SeqTransformer(nn.Module):

    def __init__(
        self,
        vocab_size,
        dim=256,
        n_layers=4,
        n_heads=4,
        mlp_hidden_dim=1024,
        max_len=128
    ):
        super().__init__()

        self.encoder = Encoder(vocab_size, dim, n_layers, n_heads, mlp_hidden_dim, max_len)

        self.decoder = Decoder(vocab_size, dim, n_layers, n_heads, mlp_hidden_dim, max_len)

        self.lm_head = nn.Linear(dim,vocab_size)

    def forward(self, src, tgt):

        encoder_outputs = self.encoder(src)

        decoder_outputs = self.decoder(tgt, encoder_outputs)

        logits = self.lm_head(decoder_outputs)

        return logits