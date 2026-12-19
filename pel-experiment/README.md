# Crossover Diagnostics reproduction code

This directory contains the implementation accompanying the paper:

**Crossover Diagnostics for Frozen and Fine-Tuned Transfer Recognition**

The complete project overview, paper link, mathematical notes, figures, and reproduction guide are in the [repository README](../README.md).

Run all commands in this directory. The canonical experiment entry points are:

~~~bash
python scripts/run_experiment_cell.py --modality audio --dataset fsdkaggle2018 --method finetune --fraction 0.01 --seed 42
python scripts/run_experiment_matrix.py
~~~

The paper benchmark uses six datasets across vision, audio, and text. The audio datasets are SpeechCommands and FSDKaggle2018.
