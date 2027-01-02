# Logarithmic Gain in Quantum Memory Noise Tolerance at Fixed Readout Width

Vicenzo Scavino Alfaro · [Letter](prl_main.pdf) · [Supplemental Material](prl_supplement.pdf) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25889408) · [GitHub release](https://github.com/vicenzoscavino1999/equal-distance-quantum-memories/releases/tag/PRL-v2)

How much noise can a quantum memory tolerate if only the earlier reports change? Figure 1 introduces the three readouts. **P** reports whole layers, **Q** reports smaller groups in a strip, and **M** uses Q until the last reading, then switches to P.

## Reproduce the paper

Extract the ZIP into a new folder. Open a terminal in the folder containing `reproduce.py`. The package includes the simulation counts, seeds, analysis code, figures and document sources. Once the dependencies are installed, the analysis runs offline.

With 64-bit Python 3.12, create an isolated environment. On Windows use Command Prompt.

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

On macOS or Linux use `python3.12 -m venv .venv` followed by `source .venv/bin/activate`.

Then run

```sh
python -m pip install -r requirements.txt
python -B reproduce.py
```

The default run uses the archived counts. It evaluates the numerical steps in the proofs, recomputes the bounds and table entries, and redraws the four figures in temporary folders. It prints the main comparisons and ends with `Reproduction complete.` The original files stay unchanged. The reference environment uses Windows x64 and Python 3.12.10.

## Find a result

To run only the finite comparisons in Section S5, use

```sh
python -B reproduce.py --only curve six layouts
```

| Question | Paper | Calculation | Input |
| --- | --- | --- | --- |
| How much noise is tolerable at 10% logical error? | Fig. 2, Table S2 | `curve` | [Selection and test counts](analysis/six/grid.json) |
| How many shots can each readout retain at a common noise level? | Fig. 3, Table S3 | `six` | [Whole layers and strip](analysis/six/panel.json), [switch](analysis/six/switch.json) |
| Which patch does matching favor at 24 bits per round? | Table S4 | `layouts` | [Circuit trials](analysis/link.json) |

In Figure 2, the matching estimate and the bound for optimal decoding answer different questions. At distance 241 the estimated M/P tolerance ratio is 2.80 for matching. Independent tests put the optimal ratio above 1.70 at 99.9% joint confidence. The [numerical values](analysis/six/tolerance.json) include both.

The same `--only` option selects individual parts of the argument. Use `rigidity` and `temporal` for the last message (S1), `tolerance` for the row votes (S2), `stability` for a wider link (S3), and `scaling`, `fixedgroups` and `temporal` for the path and erasure bounds (S4). See `python -B reproduce.py --help` for all options.

## Optional runs

**Rebuild both PDFs.** With pdfLaTeX, BibTeX, REVTeX 4.2 and the required fonts installed, run `python -B reproduce.py --latex`. This adds two clean builds of each document and compares the files byte for byte with the supplied PDFs. The reference build uses MiKTeX 25.12. Different TeX packages or fonts can change the PDF bytes.

**Repeat the seeded simulations.** Run `python -B reproduce.py --resample` to repeat the simulations as part of the full analysis. To repeat just one, use for example `python -B reproduce.py --only six --resample`. The three calculations cover 237,042 trials for Figure 2, 600,000 for Figure 3 and 6,000,000 for Table S4. Exact seeded replay can depend on the Stim build and CPU instruction set.

## Reuse

The [license](LICENSE) covers the software under MIT and the author's text, figures and data under CC BY 4.0. The [SHA-256 manifest](SHA256SUMS) lists the distributed inputs and outputs.
