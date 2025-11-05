import os
import json
import pickle
from model import CustomHMM

# Paths
model_path = os.path.join("data", "trained_hmm.pkl")
test_data_path = os.path.join("data", "sample_input.json")
output_path = os.path.join("data", "output_predictions.json")

# Load trained model
print("Loading trained HMM model...")
with open(model_path, "rb") as f:
    model = pickle.load(f)

# Load test data
print("Loading test data...")
with open(test_data_path, "r") as f:
    test_data = json.load(f)

# Run predictions
print("Running predictions...")
results = []
for seq in test_data["sequences"]:
    pred_state = model.predict(seq)
    results.append({
        "sequence": seq,
        "predicted_state": pred_state
    })

# Save predictions
with open(output_path, "w") as f:
    json.dump(results, f, indent=4)

print(f"\n✅ Predictions saved to: {output_path}")
print("Sample output:")
print(json.dumps(results[:3], indent=4))