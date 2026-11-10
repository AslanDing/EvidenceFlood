"""Names of the four forecasters (importable without torch).  floodxai.models.MODEL_SPECS defines them."""
MODEL_NAMES = ("scenario_gnn", "hybrid", "physics_residual", "physics_only")
PAPER_NAMES = {"scenario_gnn": "Scenario GNN", "hybrid": "Hybrid forecaster",
               "physics_residual": "Physics + state residual", "physics_only": "Physics-only"}
