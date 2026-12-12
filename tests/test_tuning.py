from optuna.trial import TrialState

from training import tune_hyperparameters as tuning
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


def test_choice_follows_the_new_seeds_not_the_first_score(tmp_path, monkeypatch):
    """Percobaan terbaik di seed pertama hanya beruntung; kandidat yang stabil harus terpilih."""
    monkeypatch.setattr(tuning, "CONFIG", {"tuning": {"finalists": 2, "finalist_seeds": [101, 102]}})
    asked = []

    def evaluate(name, labels, chosen, seed):
        asked.append((chosen["x"], seed))
        return {f"{fold}_macro_f1": 0.3 if chosen["x"] == 1 else 0.4 for fold in tuning.INNER_FOLDS}

    monkeypatch.setattr(tuning, "evaluate", evaluate)
    study, _ = open_study("lstm", tmp_path)
    for x in (1, 2, 3):
        study.enqueue_trial({"x": x})
    study.optimize(lambda t: {1: 0.5, 2: 0.45, 3: 0.1}[t.suggest_int("x", 1, 3)], n_trials=3)
    table = tuning.run_finalists(study, "lstm", "raw")
    assert sorted(asked) == [(1, 101), (1, 102), (2, 101), (2, 102)]
    assert study.trials[int(table.groupby("trial").score.mean().idxmax())].params == {"x": 2}
