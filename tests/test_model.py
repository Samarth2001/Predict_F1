import numpy as np

from gpforecast.model import Ranking, ReversePlackettLuce


def test_fit_recovers_the_coefficients_that_generated_the_rankings() -> None:
    truth = np.array([-1.5, 0.8])
    generator = ReversePlackettLuce(truth)
    rng = np.random.default_rng(7)
    rankings = []
    for seed in range(400):
        features = rng.normal(size=(12, 2))
        positions = generator.sample(generator.utilities(features), np.zeros(12), draws=1, seed=seed)[0]
        rankings.append(Ranking(features, np.argsort(positions)))

    fitted = ReversePlackettLuce.fit(rankings).coefficients

    assert np.allclose(fitted, truth, atol=0.15)
