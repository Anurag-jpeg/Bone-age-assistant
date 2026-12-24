# Bone Age Estimation Assistant

Estimates bone age (in months) from a left-hand X-ray of a child or teenager.
**Educational project only. Not for medical use.**

## How it works

1. A colour check rejects colour photos.
2. A ResNet-18 classifier rejects images that are not hand X-rays.
3. A local LLM (Ollama, `qwen3.5:4b`) coordinates the workflow and explains the result.
4. A ResNet-50 with sex as an extra input predicts bone age.
5. Predictions are averaged over three rotations. Unstable ones are flagged for review.
6. A Grad-CAM heatmap shows which regions influenced the prediction.

## Results (RSNA Bone Age dataset, 70/15/15 split)

| Experiment | Validation MAE (months) |
|---|---|
| ResNet-50, 384 px, batch 16 | 7.65 |
| ResNet-50, 512 px, batch 8 | 7.08 |
| 512 px with test-time augmentation | 6.93 |

- **Test MAE: 7.01 months.**
- Flagged test cases (195): MAE 9.76. Unflagged: 6.70.
- Hand X-ray classifier, test split: 0/418 hand X-rays rejected, 0/482 other images accepted.

The classifier's two classes come from different sources, so its test score is
probably optimistic.

## Setup

Install [Ollama](https://ollama.com), then:

```bash
ollama pull qwen3.5:4b
pip install torch torchvision timm ollama gradio opencv-python matplotlib pillow
python bone-agent.py
```

Place `best_512.pt` and `gate.pt` next to `bone-agent.py`. They are not stored
in the repository. `train_gate.py` trains the classifier on Kaggle.

## Challenges faced

| Challenge | What I did |
|---|---|
| Many X-rays were faint or unevenly exposed | Applied CLAHE contrast enhancement |
| Validation MAE levelled off near 7.7 months | Raised resolution from 384 to 512 px and added test-time augmentation |
| Very young and oldest age groups had few images and higher error | Reported error by age group; still a limitation |
| The LLM invented details in its explanation | Gave it only the computed facts, without the image; key numbers are written by code |
| A photo of a real hand was given a bone age of -276.6 months | Added a colour check and a plausible-age range check |
| A foot X-ray and a black and white hand photo were still accepted | Trained a ResNet-18 hand X-ray classifier |
| Hidden macOS files in a dataset crashed classifier training | Skipped `__MACOSX` and `._` files |
| Severely abnormal anatomy gave a large, unflagged error | Not solved; documented as a limitation |

## Limitations

- The model was trained on children and teenagers and is unreliable for mature hands.
- Unusual anatomy can cause large errors. One validation image with severely
  abnormal fingers was underestimated by about 47 months and was not flagged.
- A stable prediction can still be wrong.
- Input screening can fail on kinds of images it has not seen.
- The LLM's explanation can contain mistakes.
- Not validated on other hospitals or populations.

## Future work

Hand cropping, model ensembling, a better check for unusual anatomy, and
validation on local data.
