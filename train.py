import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
from collections import Counter

from dataset import *
from seq2seq_transformer import *
from evaluate import evaluate

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# read data path and file
def load_data(path):
    examples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            lemma, feat, target = line.strip().split("\t")
            examples.append((lemma, feat, target))
    return examples

train_examples = load_data("data/fin.trn")
dev_examples   = load_data("data/fin.dev")
test_examples  = load_data("data/fin.tst")



special_tokens = ["<pad>", "<bos>", "<eos>", "<unk>", "<lemma>", "<feat>"]

counter = Counter()

for lemma, feat, target in train_examples:
    counter.update(list(lemma))
    counter.update(list(feat))
    counter.update(list(target))

vocab = special_tokens + sorted(counter.keys())

stoi = {s: i for i, s in enumerate(vocab)}
itos = {i: s for s, i in stoi.items()}

#get pad token id
PAD = stoi["<pad>"]

print(f"Vocab size: {len(vocab)}")

# padding the length
def collate_fn(batch):
    srcs, tgt_inputs, tgt_outputs = zip(*batch)

    srcs = torch.nn.utils.rnn.pad_sequence(
        srcs, batch_first=True, padding_value=PAD
    )

    tgt_inputs = torch.nn.utils.rnn.pad_sequence(
        tgt_inputs, batch_first=True, padding_value=PAD
    )

    tgt_outputs = torch.nn.utils.rnn.pad_sequence(
        tgt_outputs, batch_first=True, padding_value=PAD
    )

    return srcs, tgt_inputs, tgt_outputs


train_dataset = MorphDataset(train_examples, stoi)
dev_dataset   = MorphDataset(dev_examples, stoi)
test_dataset  = MorphDataset(test_examples, stoi)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, collate_fn=collate_fn)


model = Seq2SeqTransformer(
    vocab_size=len(vocab),# vocabulary size
    dim=256,              # embedding dimension
    n_layers=4,           # Transformer layers
    n_heads=4,            # attention heads
    mlp_hidden_dim=1024,  # FFN hidden dimension
    max_len=128           # max_length
).to(DEVICE)

criterion = nn.CrossEntropyLoss(ignore_index=PAD)

optimizer = AdamW(model.parameters(), lr=3e-4)


EPOCHS = 40

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0

    for src, tgt_in, tgt_out in train_loader:

        src = src.to(DEVICE)
        tgt_in = tgt_in.to(DEVICE)
        tgt_out = tgt_out.to(DEVICE)

        optimizer.zero_grad()

        logits = model(src, tgt_in)

        B, T, V = logits.shape

        loss = criterion(
            logits.view(B * T, V),
            tgt_out.view(B * T)
        )

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch}: Loss = {total_loss:.4f}")

    print("Dev Evaluation:")
    evaluate(model, dev_dataset, stoi, itos)

print("\nFinal Test Evaluation:")
evaluate(model, test_dataset, stoi, itos)