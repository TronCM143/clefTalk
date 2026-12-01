# ClefTalk V2 experimental training
Extract into project root. Existing cleftalk.py, main.py and model remain unchanged.
Run from project root in PowerShell:

    python training/prepare_dataset.py

If needed use --cleft with actual core folder. Review training/work/review.csv in a CSV editor. Prompt is a task, not guaranteed transcription. Listen and verify the intended single word/phrase, edit label to match original vocabulary, and set approved to 1. Leave ambiguous, multiple-utterance, clinician speech or missing files unapproved. Save CSV as UTF-8. Original speaker is assumed one person; correct speaker IDs if necessary. Add matching local or English audio with the same CSV columns and verified speaker IDs; use globally consistent IDs for the same person. Do not rerun prepare after reviewing without backing up your CSV.

    python training/train_v2.py --manifest training/work/original.csv training/work/review.csv --kind mfcc
    python -m pip install -r requirements-v2.txt
    python training/train_v2.py --manifest training/work/original.csv training/work/review.csv --kind wav2vec

Both methods use identical deterministic speaker-disjoint splits and require at least two labels with three speakers each and coverage across partitions. If no split works, collect more matched recordings. The encoder is frozen and downloaded on first use. Feature cache can be deleted when preprocessing changes. This is a research pipeline, not yet compatible with the production main.py. Unknown rejection, augmentation, ONNX and deployment are subsequent stages. Do not use test metrics to tune the model. Do not upload corpus/audio or manifest containing private file paths to public GitHub.
