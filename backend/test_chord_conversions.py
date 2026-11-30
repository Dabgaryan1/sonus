from model.chord_vocab import ROOTS, QUALITIES
from backend.template_explanations import get_chord_notes

passed = 0
failed = 0

# Test every possible root and chord quality combination
for root in ROOTS:
    for quality in QUALITIES:
        chord = f"{root}:{quality}"

        try:
            notes = get_chord_notes(chord)

            if not notes:
                raise ValueError("No notes returned")

            print(f"PASS: {chord} -> {notes}")
            passed += 1

        except Exception as e:
            print(f"FAIL: {chord} -> {e}")
            failed += 1

# Print final test results
print("\n--- Test Results ---")
print(f"Total: {passed + failed}")
print(f"Passed: {passed}")
print(f"Failed: {failed}")