# EvSeal: encryption of event camera streams with a hidden event rate

Code for the paper *Encrypted but Not Hidden: Event Rates Reveal Human Gestures in Event Camera Streams* (Furqan Ahmad).

An event camera sends more data when more moves. Encrypting each event does not hide this. EvSeal hides the content and the number of the events. True events, repeated events and dummy events are mapped by one keyed permutation to encrypted windows that all have the same number of valid events.

* The decrypted stream is exactly the original stream, with every time stamp and every repeated event
* The encrypted data are again events of the same sensor and can be stored in the usual event formats
* Lost packets do not disturb the other packets; changed packets are found
* Built from AES-256, AES-256-GCM and HKDF-SHA256

## Quick use

```python
import os, numpy as np, evseal as V

n = 5000; rng = np.random.default_rng(1)
E = np.zeros(n, V.EV)                                # fields t (microseconds), x, y, p
E['t'] = np.sort(rng.integers(0, 1_000_000, n)); E['x'] = rng.integers(0, 128, n); E['y'] = rng.integers(0, 128, n); E['p'] = rng.integers(0, 2, n)

key = os.urandom(32)
P = V.Params(W=128, H=128, C=200)                    # sensor size and events per encrypted window
Z = V.seal(key, E, P)                                # Z.E: encrypted events, Z.rec: packet records, Z.N: nonce
Y, verified, report = V.open_(key, Z)                # strict=True returns verified events only
assert (Y == V.canonical(E, P)).all() and verified.all()
```

Choose `C` from recordings of a similar scene, for example as the 99% quantile of the events per 10 ms. A small `C` never loses events, but they wait longer. Use a new nonce for every stream, which is the default.

## Requirements and running

Python 3.10 or newer, then `pip install -r requirements.txt`.

`./run_all.sh` runs everything. The first script downloads the recordings (3.2 GB) and unpacks them to `data/` (about 16 GB). Set `EVSEAL_DATA` to use another folder. The measured values of the paper are in `results/`, so `12_tables.py` can be run without the recordings. The key in `common.py` is for tests only.

## Files

| File | Purpose |
|---|---|
| `evseal.py` | The method: keys, segments, permutation, encryption, decryption |
| `old_methods.py` | Our versions of the methods of Du et al. (2021) and Zhang et al. (2024), written from the papers. Details that the papers leave open are marked in the code |
| `rate.py` | The attack that sees only event counts |
| `data.py` | Readers for the recordings |
| `formats.py` | Writer for EVT 2.0 files |
| `common.py` | Test key and helper functions |

## Scripts, figures and tables

| Script | Produces |
|---|---|
| `00_download_recordings.sh` | Gesture and drone recordings |
| `00_asl_counts.py` | Event counts of the sign language letters |
| `01_event_counts.py` | Event counts of the gesture recordings |
| `02_rate_attack.py` | Table 1 and Fig. 2(b) (what the event rate reveals) |
| `03_cost_of_hiding.py` | Table 4 and Fig. 7 (cost of hiding the rate) |
| `04_rate_attack_letters.py` | Section 4.2, test with sign language letters |
| `05_exact_recovery.py` | Section 6.2, Table 3 and Fig. 6 (losses), Table 5 (tampering), drone recording |
| `06_content_attack.py` | Tables 9 and 10, Fig. 10 (recognition, known plaintext) |
| `07_rate_old_methods.py` | Table 1, row of Zhang et al. |
| `08_statistics.py` | Tables 7 and 8, Fig. 9 |
| `09_speed_and_size.py` | Table 11 |
| `10_drone_steps.py` | Section 6.5 |
| `11_figures.py` | Figs. 1, 2 and 4 to 10 |
| `12_tables.py` | LaTeX files of the measured tables, written to `paper/` |

Figure 3 is drawn in LaTeX. Tables 2, 6 and 12 contain no measurements. Every encryption uses a random nonce, so results of attacks on EvSeal vary around guessing from run to run (6% to 13% in ten runs, Table 9).

## Recordings

The recordings are not included. Please follow the licences of their owners.

* Gestures: IBM DVS Gesture data, <https://doi.org/10.5281/zenodo.8060604>
* Drone: recording 2022_12_12_144923 of EV-UAV, <https://doi.org/10.5281/zenodo.10281437>
* Letters: ASL-DVS, copy at <https://huggingface.co/datasets/papo1011/ASL-DVS>

## Limits

A standard cipher on windows filled with zeros is faster and smaller. Use EvSeal when the encrypted data must remain events. The length of a stream is visible, so fill short clips up to a common length.

## License

MIT, see `LICENSE`.
