# Real vs. Fake Face Detection with Error Level Analysis

Can a model tell a real face photo from a manually edited one? This project tests whether **Error Level Analysis (ELA)**, a classic image-forensics trick, gives deep models a better signal than raw pixels, and whether an ensemble of very different models beats any one of them.

Short answer: ELA plus a fine-tuned EfficientNetV2 reached **64% accuracy** on held-out images, against a 53% baseline. The three-model ensemble did *not* help. Details and what I'd change are below.

## Data

[Real and Fake Face Detection](https://www.kaggle.com/datasets/ciplab/real-and-fake-face-detection) (CIPLAB, Yonsei University): 2,041 face images, 1,081 real and 960 fake. The fakes were edited by hand in Photoshop (swapped eyes, noses, mouths or whole faces), so there are no GAN fingerprints to latch onto. That makes it a hard dataset.

Split, stratified with a fixed seed: 1,427 train, 307 validation, 307 test.

## Approach

1. **Error Level Analysis.** Each image is re-saved as a JPEG at quality 90 and subtracted from the original. Regions edited after the last save recompress differently and light up. The difference image is brightness-scaled to its own maximum, then resized to 224 x 224.
2. **Three different learners on the ELA images:**
   - **EfficientNetV2-B0** (Keras, ImageNet weights) fine-tuned with augmentation, early stopping and learning-rate decay.
   - **ViT-B/16** (PyTorch, ImageNet weights) with a new two-layer classification head.
   - **KNN** (k = 5) on standardized pixels reduced to 200 PCA components, as a non-deep baseline.
3. **Ensemble** by majority vote of the three.

## Results

Test set, 307 images (163 real, 144 fake):

| Model | Accuracy | Fake precision | Fake recall | Fake F1 |
|---|---|---|---|---|
| Always guess "real" | 0.53 | n/a | 0.00 | 0.00 |
| EfficientNetV2-B0 on ELA (best checkpoint) | **0.64** | 0.64 | **0.56** | **0.59** |
| Majority-vote ensemble | 0.63 | 0.72 | 0.34 | 0.46 |

Confusion matrix for EfficientNetV2-B0 (rows are actual, columns predicted):

| | Predicted real | Predicted fake |
|---|---|---|
| **Real** | 118 | 45 |
| **Fake** | 64 | 80 |

## What I learned

- **ELA carries real signal, but not much.** The model clearly beats the baseline, yet hand-edited fakes that were saved once at high quality leave weak compression traces.
- **The ensemble hurt recall.** Fake recall fell from 0.56 for EfficientNet alone to 0.34 for the vote. With a 2-of-3 vote, an image is flagged only when two models agree, so the weaker ViT and KNN pulled recall down. Voting helps when members are similarly strong and make *different* mistakes, which wasn't the case here.
- **Metrics have to match the use.** For a fake detector, missing a fake usually costs more than a false alarm, so recall on the fake class matters more than accuracy.

## What I'd try next

- Average the models' probabilities instead of their votes, and tune the threshold for fake recall on the validation set.
- Feed the network ELA at several JPEG qualities, stacked as channels, alongside the raw RGB image.
- Use face-region crops so the model focuses on the edited features rather than the background.
- Add a small Gradio demo that shows the ELA map next to the prediction.

## Repository

| Path | What it is |
|---|---|
| `deep_fake_detection.ipynb` | Final notebook: ELA, training, ensemble, evaluation (written for Google Colab) |
| `deep_fake_detection.py` | Script export of the final notebook |
| `experiments/earlier_iteration.ipynb` | An earlier version of the pipeline |
| `experiments/efficientnet_b0_cifar100.ipynb` | Warm-up: EfficientNet-B0 on CIFAR-100 |
| `docs/` | Proposal, and initial and final presentation slides |

## Running it

The notebook expects the Kaggle dataset under Google Drive at `CS570_Deep_Learning/real_and_fake_face/` with `training_real/` and `training_fake/` folders. Change `real_images_path` and `fake_images_path` to run it elsewhere.

```bash
pip install -r requirements.txt
```

A GPU is strongly recommended for the EfficientNet and ViT training cells.

---

Kranthi Chaithanya Thota · [LinkedIn](https://www.linkedin.com/in/kranthi-chaithanya-thota/) · [kc-3000.com](https://kc-3000.com)
