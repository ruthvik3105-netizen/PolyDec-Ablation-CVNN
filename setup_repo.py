
from pathlib import Path

files = {
    # Member 1: Architecture
    "src/model.py": "# Member 1: Complex-valued autoencoder\n",
    "src/sampling.py": "# Member 1: Polyphase sampling\n",
    "tests/test_sampling.py": "# Member 1: Sampling tests\n",
    "docs/architecture.md": "# Architecture - Member 1\n",

    # Member 2: Projection
    "src/projection.py": "# Member 2: Norm and PolyDec\n",
    "tests/test_projection.py": "# Member 2: Projection tests\n",
    "docs/polydec_notes.md": "# PolyDec - Member 2\n",

    # Member 3: Experiments
    "src/dataset.py": "# Member 3: Dataset preparation\n",
    "src/metrics.py": "# Member 3: Evaluation metrics\n",
    "tests/test_metrics.py": "# Member 3: Metric tests\n",
    "docs/experiment_plan.md": "# Experiments - Member 3\n",
    "train.py": "# Member 3: Training pipeline\n",
    "evaluate.py": "# Member 3: Evaluation pipeline\n",

    # Common files
    "src/__init__.py": "",
    "data/.gitkeep": "",
    "results/.gitkeep": "",
    "presentation/.gitkeep": "",
    "requirements.txt": "torch\nnumpy\nmatplotlib\npytest\n",
}

for filename, content in files.items():
    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)

    # Avoid overwriting existing implementations
    if not path.exists():
        path.write_text(content, encoding="utf-8")
        print(f"Created: {filename}")
    else:
        print(f"Skipped: {filename}")

print("\nRepository structure created successfully.")
