"""floodxai: scenario forecasters for compound flooding, their explanations and the evidence that grades them.

Modules
    config     paths (environment variables), units, SF2Bench time splits
    data       SF2Bench stations, hourly series in physical units, forecast windows
    graph      the flux graph (canal adjacency, structures, wells, tide boundary, rain mix)
    models     Scenario GNN, Hybrid forecaster, Physics + state residual, Physics-only, persistence
    scenario   driver scenarios fed to a trained model (issue-time q0, held / realized / shuffled drivers, additions)
    training   loss, optimiser, training loop and evaluation shared by every model
    metrics    NSE, KGE, MAE and event scores in cm
    runs       training arguments, information sets, reading a finished run back
"""
