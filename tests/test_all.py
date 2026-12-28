import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from foe.data import N_SIGNALS, events, to_grid  # noqa: E402
from foe.detect import (Detector, LinearVirtual, NeuralVirtual, OwnHistory, P, causal_mean,  # noqa: E402
                        lagged, runs, timing_alarm)
from foe.faults import PHYS, SET_A, SET_B, grid, inject, schedule, split_ids  # noqa: E402
from foe.toy import traffic  # noqa: E402
from foe.triage import contradicts, first_alert, replayed  # noqa: E402

N = 12_000


@pytest.fixture(scope="module")
def rec():
    return split_ids(traffic(n=N))


def test_grid_matches_message_level(rec):
    x, c, _ = to_grid(traffic(n=N))
    x2, c2 = grid(rec, len(x))
    assert np.allclose(x, x2) and (c == c2).all()


def test_events():
    assert events(np.array([0, 1, 1, 0, 1])).tolist() == [[1, 3], [4, 5]]


def test_causal_mean_ignores_the_future():
    a = np.random.default_rng(0).random((100, 2))
    b = a.copy()
    b[60:] = 9
    assert np.allclose(causal_mean(a)[:60], causal_mean(b)[:60])


def test_lagged_is_causal():
    x = np.random.default_rng(0).random((200, 20), dtype=np.float32)
    y = x.copy()
    y[150:] = 0
    assert (lagged(x)[:150] == lagged(y)[:150]).all()


@pytest.mark.parametrize("model", [LinearVirtual(), NeuralVirtual(steps=5, width=16)])
def test_virtual_sensor_never_sees_its_own_signal(model, rec):
    x, _ = grid(rec, N)
    model.fit([x])
    y = x.copy()
    y[:, PHYS[4]] = 0.123
    assert np.allclose(model.predict(x)[:, 4], model.predict(y)[:, 4], atol=1e-6)


def test_events_do_not_overlap():
    s = schedule(N, 20, np.random.default_rng(0))
    assert (s[1:, 0] > s[:-1, 1]).all() and s[-1, 1] < N


@pytest.mark.parametrize("kind", SET_A + SET_B + ["replay"])
def test_faults_only_touch_their_window_and_id(kind, rec):
    x, c = grid(rec, N)
    bad, log = inject(rec, N, [kind], 5, 3)
    y, d = grid(bad, N)
    quiet = np.ones(N, bool)
    for a, b, _, _ in log:
        quiet[a - 1:b + 4] = False
    assert np.allclose(x[quiet], y[quiet]) and (c[quiet] == d[quiet]).all()
    assert not np.allclose(x, y) or (c != d).any()


def test_inject_leaves_the_original_alone(rec):
    before = rec[0][1].copy()
    inject(rec, N, ["offset"], 10, 0)
    assert (rec[0][1] == before).all()


def test_replay_found_and_noise_hides_it(rec):
    # a replay can miss its original when another event has overwritten it, so not 100%
    for noise, lo, hi in ((0, 0.8, 1), (0.01, 0, 0)):
        bad, log = inject(rec, N, ["replay"], 6, 4, noise)
        assert lo <= np.mean([replayed(bad, s, b - 2) for _, b, _, s in log]) <= hi
    assert not any(replayed(rec, s, 8000) for s in PHYS)


def test_babbling_node_does_not_contradict_itself(rec):
    bad, log = inject(rec, N, ["babbling"], 6, 5)
    assert not any(contradicts(bad, np.repeat(np.arange(10), N_SIGNALS)[s], a) for a, _, _, s in log)


def test_injected_values_do_contradict(rec):
    t, v = rec[4]
    m = (t > 5000 * 45) & (t < 5100 * 45)
    t2 = np.r_[t, t[m] + 7]
    v2 = np.r_[v, np.full((m.sum(), 2), 0.95, np.float32)]
    o = np.argsort(t2)
    bad = list(rec)
    bad[4] = (t2[o], v2[o])
    assert contradicts(bad, 4, 5010)


def test_timing_alarm(rec):
    _, c = grid(rec, N)
    assert not timing_alarm(c)[0][50:-50].any()
    c = c.copy()
    c[3000:3100, 2] = 0
    assert timing_alarm(c)[0][3050, 2]


def test_detector_finds_an_offset(rec):
    x, _ = grid(rec, N)
    d = Detector(LinearVirtual().fit([x])).calibrate(x)
    y = x.copy()
    y[6000:6100, PHYS[3]] += 0.3
    assert d.score(y)[6050:6100, 3].max() > 1
    assert P == 15 and OwnHistory().fit([x]).residual(x).shape == (N, 15)


def test_runs_and_first_alert():
    on = np.zeros(500, bool)
    on[[10, 20, 300]] = True
    assert runs(on).tolist() == [[10, 21], [300, 301]]
    assert first_alert(on, 5, 15) == 10 and first_alert(on, 100, 200) is None
