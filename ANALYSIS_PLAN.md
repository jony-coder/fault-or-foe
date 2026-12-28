# Analysis plan

Written 28 Dec 2026, before any model was run on the test data. Exploration used
only the first half of each attack file (plots, message timing, replayed stretches).

## Question
A vehicle signal looks wrong. Is it an attack or a broken sensor, and how much of
that can the signals themselves tell us?

## Data
SynCAN (ETAS/Bosch): 20 signals from 10 CAN IDs, synthetic traffic, simulated attacks.
- train_1, train_2: fit the detectors (clean)
- train_3: set alarm thresholds; faults injected here train the classifier
- Attack files, first half: train the classifier. Second half: test
- train_4 and test_normal: false alarms on clean traffic; train_4 also carries the test faults
SynCAN has no faults, so I inject them. Set A is textbook: frozen at the last value,
slow drift, noise, silent ID. Set B is messier: stuck at another value, sudden offset,
ramp then hold, partial message loss, babbling node repeating its own value.
Five signals are counters and are left out of the content checks.

## Part 1: detection
Compare own-history check, Isolation Forest, linear virtual sensors and neural virtual
sensors (3 seeds). A virtual sensor predicts one signal from all the others. A timing
rule on message counts runs beside each. Every threshold is set to 1 alert per hour on
train_3. Report detection rate, delay, and false alerts per hour on unseen clean data.

## Part 2: attack or fault
- Black-box: gradient boosting on features of the first 3 s of each alert, trained on
  first-half attacks and set A faults. Test on second-half attacks with set A, then set B.
- Leave one fault type out: train on every type but one, test on that one.
- Evidence rules: say "attack evidence" only for (1) extra messages whose values
  contradict the sender, or (2) an exact replay of an earlier stretch. Otherwise "unclear".
- Placebo: the same classifier on clean windows from the two sources. Above chance
  would mean it recognises the recording, not the attack.
- Adaptive attacker: replay with small added noise.

## Expectations
1. Virtual sensors beat the own-history check and Isolation Forest on content attacks.
2. The black-box looks strong on set A and calls many set B faults attacks.
3. The rules accuse few faults, but catch only flooding and replay.
4. Small noise defeats the replay check.
