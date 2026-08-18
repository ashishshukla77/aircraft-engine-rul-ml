from pathlib import Path

def test_project_structure():
    required=[
        "README.md","requirements.txt",
        "src/data.py","src/features.py","src/models.py","src/metrics.py",
        "scripts/download_data.py","scripts/prepare_data.py",
        "scripts/train.py","scripts/evaluate.py","scripts/explain.py",
        "reports/verified_reference_results.csv"
    ]
    for f in required:
        assert Path(f).exists(), f
