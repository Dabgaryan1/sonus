from model.lstm_inference import predict_next_chords
from backend.explanations import generate_explanations

progression = ["C:maj", "A:min", "F:maj", "G:maj", "E:min", "A:min"]

predictions = predict_next_chords(progression)

recommendedChords = [prediction["chord"] for prediction in predictions]

explanations = generate_explanations(progression, recommendedChords)

results = []

for prediction, explanation in zip(predictions, explanations):
    results.append({
        "chord": prediction["chord"],
        "probability": prediction["probability"],
        "explanation": explanation
    })

print("\n------- Prediction Results: -------")
for result in results:
    print(result)
    print("\n")