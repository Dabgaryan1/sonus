
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader


SPECIAL_IDS = (0, 1, 2)

OUTPUT_FIELDS = [
    "song_id",
    "target_position",
    "model_name",
    "context_length",
    "context_ids",
    "target_id",
    "top_1_id",
    "top_2_id",
    "top_3_id",
    "top_1_probability",
    "top_2_probability",
    "top_3_probability",
    "entropy",
    "top_1_correct",
    "top_3_correct",
]


def evaluate_context_model(
    model,
    dataset,
    context_length,
    model_name,
    device,
    output_path,
    batch_size=128,
):
    """
    Evaluate a trained LSTM on shared research windows
    and export individual prediction records.
    """

    if not 1 <= context_length <= dataset.context_length:
        raise ValueError("Invalid model context length")

    if len(dataset) == 0:
        raise ValueError("Evaluation dataset is empty")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
    )

    model = model.to(device)
    model.eval()

    total = 0
    top_1_correct = 0
    top_3_correct = 0
    total_entropy = 0.0

    with open(
        output_path, "w", newline="", encoding="utf-8"
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=OUTPUT_FIELDS,
        )
        writer.writeheader()

        with torch.no_grad():
            for batch in loader:

                # Give each model its required context suffix.
                contexts = batch["context"][:, -context_length:]
                targets = batch["target"]

                logits = model(contexts.to(device))

                # Exclude special tokens from predictions.
                logits[:, list(SPECIAL_IDS)] = -float("inf")

                probabilities = torch.softmax(logits, dim=1)

                top_probs, top_ids = torch.topk(
                    probabilities,
                    k=3,
                    dim=1,
                )

                # Shannon entropy across the full distribution.
                entropy = -torch.special.xlogy(
                    probabilities,
                    probabilities,
                ).sum(dim=1)

                top_ids = top_ids.cpu()
                top_probs = top_probs.cpu()
                entropy = entropy.cpu()

                correct_1 = top_ids[:, 0] == targets

                correct_3 = (
                    top_ids == targets.unsqueeze(1)
                ).any(dim=1)

                total += len(targets)
                top_1_correct += correct_1.sum().item()
                top_3_correct += correct_3.sum().item()
                total_entropy += entropy.sum().item()

                rows = []

                for i in range(len(targets)):
                    rows.append({
                        "song_id": batch["song_id"][i],
                        "target_position":
                            batch["target_position"][i].item(),
                        "model_name": model_name,
                        "context_length": context_length,
                        "context_ids": json.dumps(
                            contexts[i].tolist()
                        ),
                        "target_id": targets[i].item(),
                        "top_1_id": top_ids[i, 0].item(),
                        "top_2_id": top_ids[i, 1].item(),
                        "top_3_id": top_ids[i, 2].item(),
                        "top_1_probability":
                            top_probs[i, 0].item(),
                        "top_2_probability":
                            top_probs[i, 1].item(),
                        "top_3_probability":
                            top_probs[i, 2].item(),
                        "entropy": entropy[i].item(),
                        "top_1_correct":
                            int(correct_1[i].item()),
                        "top_3_correct":
                            int(correct_3[i].item()),
                    })

                writer.writerows(rows)

    return {
        "model_name": model_name,
        "context_length": context_length,
        "total_evaluations": total,
        "top_1_accuracy": top_1_correct / total,
        "top_3_accuracy": top_3_correct / total,
        "mean_entropy": total_entropy / total,
        "output_path": str(output_path),
    }
