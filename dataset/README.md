# Data Directory

Processed benchmark datasets are distributed separately because of file size.

Download the datasets from Google Drive:

```text
https://drive.google.com/drive/folders/12irUgN0a1VDTP9WZkTh4KnoxbKw2UutZ?usp=drive_link
```

After downloading, place the dataset folder at the repository root:

```text
scTrans-SVD/
  dataset/
    baron/
      baron_data.csv
      labels.csv
```

Then run experiments with `--data-root dataset`.
