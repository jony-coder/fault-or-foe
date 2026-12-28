# fault-or-foe

**A vehicle signal looks wrong. Is it an attack or a broken sensor?**

Anomaly detectors for vehicle networks are usually judged on whether they spot attacks.
An engineer needs the next answer too: call security, or call service? This project tests
how much of that answer the signals themselves can give.

![Share of alerts called an attack](results/full/attack_or_fault.png)

## What I found

1. **A classifier that looks good can be useless.** Trained to tell attacks from faults, a
   gradient boosting model reached a ROC AUC of 0.85. When the faults behaved a little
   differently, it fell to 0.48, no better than a coin flip, and it called 72% of those faults attacks.
2. **Asking for evidence works better.** Two rules say "attack" only for something a fault should
   not leave behind: an exact replay of old values, or extra messages that contradict the real
   sender. They wrongly accused about 1% of faults, and found evidence for 89% of the replay
   alerts and 76% of the flooding alerts.
3. **Three of the five attack types leave no such evidence.** An attacker who sets a signal to a
   constant, drifts it slowly or silences a node looks like a broken part. The rules answer
   "unclear", which is honest, but other sources such as message authentication or gateway
   logs would be needed.
4. **The replay rule is easy to dodge.** Noise of 0.05% of the signal range is enough.
5. **The simple detector was the better one.** Predicting each signal from all the others found
   88% of content attacks with ridge regression and 89% with a neural network. Ridge raised fewer
   false alerts and named the right signal more often (76% against 55%).

The results come from simulated traffic, not from a real vehicle. See [Limits](#limits).

## Demo

![Demo app: a replayed signal is flagged with evidence](app/screenshot.png)

Pick an attack or a fault and see what the tool says. The grey line is what the other signals say the
value should be, the blue line is what was received. The demo uses made-up traffic.

## The attacks and faults

| | Name | What happens |
|---|---|---|
| Attack | plateau | a signal is set to a constant value |
| Attack | continuous | a signal is moved slowly away from its true value |
| Attack | playback | old values of the signal are sent again |
| Attack | suppress | a node's messages are blocked |
| Attack | flooding | extra messages are sent under a real node's ID |
| Fault, set A | frozen | the sensor stops at its last value |
| Fault, set A | drift | the sensor slowly moves off |
| Fault, set A | noise | the reading becomes noisy |
| Fault, set A | silent | the node stops sending |
| Fault, set B | stuck elsewhere | the sensor sticks at a different value |
| Fault, set B | offset | the reading jumps by a fixed amount |
| Fault, set B | ramp hold | the reading ramps to a wrong value and stays there |
| Fault, set B | partial loss | 50 to 90% of the messages go missing |
| Fault, set B | babbling | the node repeats its own value far too often |

The attacks come with the dataset. I added the faults, because the dataset has none. The classifier is
trained on set A and then tested on both sets.

## Detection results

Content attacks are plateau, continuous and playback. A timing rule finds all suppress and flooding attacks.

| Method | Content attacks found (95% interval) | False alerts per hour |
|---|---|---|
| Own history only | 30% [23, 37] | 1.8 |
| Isolation Forest | 0% | 1.1 |
| Linear virtual sensors | 88% [82, 92] | 2.3 |
| Neural virtual sensors (3 seeds) | 89% [84, 94] | 3.1 to 6.3 |

155 test attacks; false alerts counted on 5.6 h of clean traffic. Every threshold was set to
1 alert per hour on other clean data, so all methods raised more than planned on new data.

## How it works

- **Virtual sensors.** Many vehicle signals back each other up. Each signal is predicted from the
  other 14 and their recent past, and an alert starts when the gap stays unusually large for about 1 s.
- **Timing rule.** An alert starts when an ID sends under 60% or over 140% of its usual messages.
- **Evidence rules.** Raw messages are searched for exact replays and contradicting senders.

The [analysis plan](ANALYSIS_PLAN.md) was written before any test data was scored. It did not fix which
detector Part 2 would use. I first ran it on the neural one, then on both when I saw that it
often named the wrong signal. The numbers above use the linear one; [summary.txt](results/full/summary.txt) has both,
and the conclusions are the same.

## Limits

- SynCAN is synthetic traffic with simulated attacks, and the faults are my own simulation. Nothing
  here has been tested on a real vehicle or construction machine.
- A real fault could look like a replay, for example a gateway that resends an old buffer.
- Evidence rates are shares of detected events, not of all events.
- Five counter signals are left out of the content checks.
- 2.3 false alerts per hour is far too many for a real fleet.

## Run it

```bash
git clone https://github.com/jony-coder/fault-or-foe.git && cd fault-or-foe
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                      # 24 tests, no download needed
streamlit run app/streamlit_app.py       # demo on made-up traffic

python scripts/00_get_data.py            # downloads SynCAN, about 400 MB
python scripts/01_run.py                 # about 30 minutes on 2 CPU cores
python scripts/02_report.py              # tables and figures
```

Retraining can shift the classifier numbers by a point or two between scikit-learn versions.

## What is where

| Path | Content |
|---|---|
| `foe/` | data loading, fault injection, detectors, evidence rules |
| `scripts/` | download, full run, report |
| `app/` | Streamlit demo |
| `results/full/` | tables and figures from the full run |
| `ANALYSIS_PLAN.md` | the plan and expectations, written before the test |

## Data and licence

The data is the [SynCAN dataset](https://github.com/etas/SynCAN) by ETAS and Bosch: M. Hanselmann, T. Strauss,
K. Dormann and H. Ulmer, "CANet: An Unsupervised Intrusion Detection System for High Dimensional CAN Bus
Data", IEEE Access 8, 2020. It is free for non-commercial research and personal experiments and may not be
redistributed, so it is not included here. The code is under the MIT licence.

## Author

Jahid Hasan Jony, [github.com/jony-coder](https://github.com/jony-coder)
