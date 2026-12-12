from optuna.trial import TrialState

from training.tune_hyperparameters import open_study


def test_interrupted_trial_is_repeated_not_counted(tmp_path):
    study, done = open_study("lstm", tmp_path)
    assert done == 0
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=3)
    study.ask()

    study, done = open_study("lstm", tmp_path)
    assert done == 3
    study.optimize(lambda t: t.suggest_float("x", 0, 1), n_trials=5 - done)
    states = [t.state for t in study.trials]
    assert states.count(TrialState.COMPLETE) == 5 and states.count(TrialState.FAIL) == 1
    assert len({t.params["x"] for t in study.trials if t.params}) == 5
