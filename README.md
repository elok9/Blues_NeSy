# Blues_NeSy

Neuro-symbolic AI for blues call-and-response generation (final project).

The datasets, generated MIDI and `venv` are not stored here. They stay on your computer.

| Script | What it does |
| --- | --- |
| `blues.py` | Picks MIDI files by artists tagged as blues |
| `hardcore.py` | Narrows them to specific blues subgenres, one file per song |
| `extract_call_response_pairs.py` | Cuts every song into 4-bar blocks with all instruments (first version) |
| `twelve_bar.py` | Finds 12-bar blues choruses in a song (used by the next script) |
| `extract_melody_pairs.py` | Keeps 12-bar songs, finds the melody and cuts call and response pairs from it |
| `melody_data.py` | Turns pairs into tokens, moves them to all 12 keys and splits them by song |
| `lstm_model.py` | The neural network, and how it writes a response |
| `train_baseline.py` | Trains the neural-only baseline and measures it |
| `blues_rules.py` | The symbolic rules (chord, scale, leap, echo) and the strength dial |
| `compare_strengths.py` | Answers the test calls at several strengths and measures what changes |

To make the training pairs:

    venv\Scripts\python extract_melody_pairs.py --input_dir blues_files --output_dir melody_pairs_large

To train the neural-only baseline:

    venv\Scripts\python train_baseline.py --pairs_dir melody_pairs_large --output_dir baseline

To compare the neural-only baseline (strength 0) with the rules at several strengths:

    venv\Scripts\python compare_strengths.py --pairs_dir melody_pairs_large --model_dir baseline --output_dir strengths

## The two branches

- **staging**: where you try changes. It is fine if something here is unfinished.
- **production**: only versions that work.

## Everyday steps

1. Get the latest version: `git switch staging` then `git pull`
2. Change the files and try them.
3. Save and upload:

       git add .
       git commit -m "Say what you changed"
       git push

4. When staging works, open a pull request on GitHub from `staging` into
   `production`, wait for the green tick, and choose **Create a merge commit**.
   Do not delete `staging` afterwards.

The tick only means the scripts start. It does not check the music.

## First-time setup in the existing folder

Open a terminal in `C:\Users\ikenn\Blues_NeSy` and run these once:

    git init -b staging
    git remote add origin https://github.com/elok9/Blues_NeSy.git
    git fetch origin
    git reset origin/staging
    git restore .gitignore .github README.md requirements.txt
    git branch -u origin/staging

These leave your scripts and datasets as they are.
