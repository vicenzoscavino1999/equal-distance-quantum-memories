# Equal Effective Distance, Exponentially Different Logical Error Rates in Quantum Memories

[Letter](prl_main.pdf) · [Supplemental Material](prl_supplement.pdf) · [Download the package](https://github.com/vicenzoscavino1999/equal-distance-quantum-memories/releases/download/PRL/PRL_review.zip) · [Zenodo DOI](https://doi.org/10.5281/zenodo.25816250)

## Reproduce the results

Use the included simulation samples and Kunlun records to recompute the bounds and tables, repeat the hardware comparisons and redraw all five figures. The analysis takes about six minutes on the reference machine. After installation it runs offline with Python alone.

1. Extract `PRL_review.zip` into a new folder.
2. Open **Windows Command Prompt** in the folder containing [reproduce.py](reproduce.py). Use 64-bit Python 3.12 (tested with 3.12.10).
3. Run the following commands. They create a Python environment beside the extracted folder, install the [dependencies](requirements.txt) and run the analysis.

~~~bat
py -3.12 -m venv ..\prl-env
call ..\prl-env\Scripts\activate.bat
python -m pip install -r requirements.txt
python -B reproduce.py
~~~

**What to expect.** Each of the 17 modules prints `OK` when it finishes. The last line reads `All requested checks passed.` The program compares the results with the included [tables](tables/) and [figures](figures/) and leaves the originals intact.

If you reopen Command Prompt, return to the same folder and run the activation line again. If a file differs from its entry in [SHA256SUMS](SHA256SUMS), extract a fresh copy.

## Find a result in the paper

Figure 1 shows the three readouts. **P** reports a single parity for each layer. **Q** reports smaller groups in a strip. **M** uses Q until the final reading, then switches to P. Comparing P with M isolates what the earlier readings contribute at the same effective distance, bit budget and final message.

To reproduce a single result, use `--only` followed by one or more module names. For example, to obtain the bounds behind Figure 2, run

~~~bat
python -B reproduce.py --only six
~~~

At distance 121, the bounds imply that P needs at least 97 attempts per retained shot to match the error of M at full retention. The bounds hold jointly across all ten sizes with 99.8% confidence.

Section S1 derives the relation between error and retention. The remaining sections use the following calculations.

| Location | Module | What it computes |
| --- | --- | --- |
| Fig. 1, End Matter, S2 | `rigidity` | [Constraints on the final message](analysis/rigidity.py) when the readout preserves distance. |
| S2, Table S1 | `entropy` | [Information in the full detector record](analysis/entropy/) relative to the bit budget. |
| S3, Theorem S2, Fig. S1 | `scaling` | [Path counts](analysis/path_certificate.py) and [percolation bounds](analysis/scaling.py) for grouped readings. |
| Theorem S3, Sec. S4, Fig. 3(a) | `temporal` | [Changing the readout between rounds](analysis/temporal.py) and the 25-round comparison. |
| S3, Fig. 2 | `six` | [Finite bounds](analysis/six/proof.py) and the ten-size comparison of [P and Q](analysis/six/panel.json) with [M](analysis/six/switch.json). |
| S3, Corollary S1 | `retention` | [Zero versus full retention](analysis/strip24/) at a 1% error target. |
| Letter Eqs. (6)–(7), S4, Fig. S2 | `rounds` | [Optimal error and minimum discard](analysis/rounds/estimates/) at 0.2% noise and 24 bits per round. |
| S4, Corollary S2 | `robustness` | [Binomial bounds](analysis/robustness.py) at nearby noise rates. |
| S4, Table S2, Fig. 3(a) | `crossover` | [Four noise rates](analysis/crossover/) that bracket a crossing of optimal errors. |
| S4–S5, Tables S3–S4 | `layouts` | Matching across [layouts](analysis/surface_mc.npz) and [patch sizes](analysis/link.json). |
| S4, 48 bits per round | `width48` | [Bounds on optimal error](analysis/width48/README.md) from two independent samples. |
| S5, Lemma S1 | `inclusion` | [Patch inclusion](analysis/inclusion.py) and retention at equal width. |
| S6, Fig. 3(b), Table S5 | `hardware` | [Kunlun](analysis/finite/) predictions, word errors and paired block intervals. |
| S7, Table S6 | `messages` | [BB144](analysis/parities/) pair selection, single-fault conflicts and word-error bounds. |
| Figs. 1–3, S1–S2 | `figures` | All five [vector figures](figures/). |
| Reported values | `tables` | [Printed numbers](analysis/printed.py) and their source data. |
| Bibliography | `references` | [References](prl_refs.bib) cited in the Letter and supplement. |

### Which shots enter each comparison?

- **Temporal readouts.** The [seven preliminary layouts](analysis/temporal.py) each use 4,000 shots (seeds 37150–37156). In seed order, layouts 1 and 4 are the regular three-group strip and a mixed control. They ranked fourth and second by preliminary error count. Only the independent samples of 200,000 shots per selected layout enter the matching bounds.
- **48 bits per round.** The matching comparison in Table S3 uses 50,000 shared shots. The optimal-error bounds in S4 use 131,072 independent shots per layout.
- **Kunlun.** Figure 3(b) uses all shots. Table S5 retains 90% separately for each rule. Its shared-shot comparison uses the intersection of the two retained sets.

## Optional runs

### Regenerate the simulation samples

The standard run already repeats the seven preliminary layouts and one 4,096-shot BB144 batch per noise rate. Add `--resample` to repeat the larger simulations from their original seeds. The two examples below require only Python and the installed packages.

~~~bat
python -B reproduce.py --only six --resample
python -B reproduce.py --only temporal --resample
~~~

The first command regenerates the 600,000 trials for Figure 2. The second regenerates both independent temporal samples. Exact replay can depend on the Stim build and CPU instruction set.

For **all simulations and the five-step path graph**, allow several hours. Open an **x64 Native Tools Command Prompt for VS 2022** in the extracted folder with MSVC C++20, OpenMP and an AVX2-capable CPU. For a nonstandard Build Tools installation, set `VCVARS64` to the path of `vcvars64.bat`.

~~~bat
call ..\prl-env\Scripts\activate.bat
python -B reproduce.py --resample --rebuild-paths
~~~

### Rebuild the two PDFs

With pdfLaTeX, BibTeX and REVTeX 4.2 installed, run

~~~bat
python -B reproduce.py --only references --latex
~~~

This checks the bibliography and builds each PDF twice in temporary folders. Both builds must match the included PDFs byte for byte. The reference build used MiKTeX 25.12. Package and font versions can affect the PDF bytes.

### Reconstruct the Kunlun records from the source files

The included [X](analysis/finite/X.bin) and [Z](analysis/finite/Z.bin) records contain 84,525 and 77,397 shots in acquisition order from the one-cycle, leakage-filtered `[[18,6,3]]` experiment. The data come from [ZhideLu, Exp_BivariateBicycleCode v1.1.3](https://doi.org/10.5281/zenodo.17706106), released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) with [Wang et al., Nature Physics 22, 308–314 (2026)](https://doi.org/10.1038/s41567-025-03157-4).

1. Create a folder named `raw` beside the extracted folder.
2. From the [original repository](https://github.com/ZhideLu/Exp_BivariateBicycleCode/tree/09cc674091116ee898f8c8bbb2c9c57817e36f1c), copy the five files listed under `source_hashes` for X and Z in [sources.json](analysis/finite/sources.json). Preserve their paths under `raw\18_6_3`. Both bases use the same parameter file.
3. From the folder containing `reproduce.py`, run

~~~bat
python -B reproduce.py --only hardware --raw ..\raw
~~~

The importer compares the detector arrays with the published MATLAB files, reconstructs the logical words and matches the packed records byte for byte.

## Citation and licenses

Vicenzo Scavino Alfaro (2026). *Reproduction package for "Equal Effective Distance, Exponentially Different Logical Error Rates in Quantum Memories"*. Zenodo. [10.5281/zenodo.25816250](https://doi.org/10.5281/zenodo.25816250)

The [license](LICENSE) covers the original software under MIT and the author’s text, figures and data under CC BY 4.0. The Kunlun records retain their original CC BY 4.0 attribution.
