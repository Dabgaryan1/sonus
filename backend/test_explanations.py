from backend.explanations import generate_explanations

###hardcoded progression and recommendations for testing
progression = ["A:min", "D:min", "C:maj"]
recommendations = ["C:sus2", "C:sus4", "B:min7b5"]

explanations = generate_explanations(progression, recommendations)

for chord, explanation in zip(recommendations, explanations):
    print(f"{chord}: {explanation}")
    print()