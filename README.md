# EADMS: Emotion-Affective Domain Mapping System

Proof of concept for the paper:

> Ansari, E. Z., Sajith, A. M., & Stevens, J. D. (2021). EADMS: A systemic
> approach to map emotions with Bloom's Affective Domain. IJIEST, 3(1), 21–32.
> https://doi.org/10.48293/IJIEST-62

**Note:** This is a reconstruction from the paper, not the original 2021 code.
The paper used the Azure Face API, whose emotion feature has been retired.
This version uses the open FER+ model, so scores will differ from the paper.

## Run

```
pip install opencv-python matplotlib numpy
python eadms.py class_recording.mp4
python eadms.py --verify
```

The paper is licensed under CC BY 3.0.
