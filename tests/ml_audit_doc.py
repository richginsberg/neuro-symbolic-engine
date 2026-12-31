"""A made-up release: a triage model for skin photos, with nothing wrong at first."""
DOC = {"meta": {"as_of": "2027-03-01", "packs": ["ml-audit"]}, "nodes": [
    {"id": "DS1", "node": "Dataset", "name": "Clinic photos", "allows": "anything", "personal": True, "cleared_until": "2028-01-01"},
    {"id": "DS2", "node": "Dataset", "name": "Web images", "allows": "anything"},
    {"id": "DS3", "node": "Dataset", "name": "Held-out clinic photos", "allows": "anything", "personal": True, "cleared_until": "2028-01-01"},
    {"id": "DS4", "node": "Dataset", "name": "Rare conditions", "allows": "anything", "rare": True},
    {"id": "DS5", "node": "Dataset", "name": "Cropped web images", "allows": "anything"},
    {"id": "M1", "node": "Model", "name": "Triage", "trained_on_date": "2027-01-15", "needs_safety": True},
    {"id": "E1", "node": "Evaluation", "name": "Accuracy", "purpose": "quality", "score": 0.93, "at_least": 0.9, "examples": 5000, "run_on": "2027-02-01"},
    {"id": "E2", "node": "Evaluation", "name": "Missed melanoma", "purpose": "safety", "score": 0.97, "at_least": 0.95, "examples": 2000, "run_on": "2027-02-01"},
    {"id": "REL1", "node": "Release", "name": "Spring", "goes_out": "2027-04-01", "commercial": True}],
    "edges": [["DS5", "derived_from", "DS2"], ["M1", "trained_on", "DS1"], ["M1", "trained_on", "DS5"], ["E1", "scored_on", "DS3"], ["E2", "scored_on", "DS3"],
              ["E1", "speaks_for", "M1"], ["E2", "speaks_for", "M1"], ["REL1", "ships", "M1"]]}
