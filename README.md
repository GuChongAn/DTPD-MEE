# DTPD-MEE
The official implementation of "DTPD-MEE: A Dual-path Teacher and Pseudo-label Distillation Framework for Multimodal Event Extraction"

## File Structure

- `datasetset/`: The directory for storing the dataset.
- `src/`: The directory for storing the source code.
- `model/`: The directory for storing the pre-trained models.

## Dataset

- M2E2: Multimedia event extraction data for testing can be downloaded at [M2E2](https://github.com/limanling/m2e2).

- ACE2005: Textual event extraction data for training can be downloaded at [ACE2005](https://catalog.ldc.upenn.edu/LDC2006T06).

- SWiG: Visual event extraction data for training can be downloaded at [SWiG](https://github.com/allenai/swig).

## Quickstart

After downloading the environment, model and dataset, execute the test command：
```
python test_multimodal.py
```


