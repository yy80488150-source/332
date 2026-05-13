import torch

from generate import greedy_decode


def evaluate(model, dataset, stoi, itos):

    # change to evaluation model, keep them in the same GPU or CPU
    model.eval()
    model.to(next(model.parameters()).device)  

    correct = 0
    total = 0

    # for each src, tgt_input, tgt_output, but regardless tgt_input
    for src, _, tgt_out in dataset:

        #generate prediction
        prediction = greedy_decode(model,src.tolist(),stoi,itos)

        #generate the correct answer
        gold = "".join([
            itos[i.item()]
            for i in tgt_out
            if i.item() > 3
        ])

        # evaluate correct or not
        if prediction == gold:
            correct += 1

        total += 1

    accuracy = correct / total

    print("Accuracy:", accuracy)