## Summary

Both labels can be learned from the images alone, but a classifier trained naively on this collection would be misled in three places: captions, an encoder that may have seen these figures, and the body-region label's scope. Imaging modality is the most reliable and learnable label. From frozen image embeddings on the official test split, a logistic probe reaches macro-averaged F1 (macro-F1) 0.9321 with the biomedical encoder BiomedCLIP (bootstrap SD 0.0218) and 0.9195 with the general-domain encoder DINOv2 (SD 0.0151). The random baseline is 0.1658 and the majority-class baseline 0.0917. The two encoders show no clear difference, so pretraining overlap does not drive this result. Body region is learnable only within plain X-ray and for 7 of its 8 classes (breast, 13 images, was too small to score). Image macro-F1 is 0.7984 with BiomedCLIP and 0.7638 with DINOv2, against a random baseline of 0.141. With the k-nearest-neighbour (kNN) classifier the encoders separate (0.8113 vs 0.7172), so part of the body-region score may reflect pretraining on these PubMed Central figures. The main sources of image variation are the two labels (variance explained, R², 0.1634 for modality and 0.2171 for body region in BiomedCLIP; 0.3497 and 0.2249 in DINOv2). The official train/test split explains a negligible 0.0012. The biggest trap is the captions: a caption-only probe already reaches macro-F1 0.9376 for modality, on labels partly extracted from those captions.

## Challenges found

The challenges that matter most here are caption leakage and the structure of the labels. 0.4516 of captions name their own modality and 0.3295 their own body region, and the codes were partly extracted from captions. Body region is missing for 0.7279 of images, and missingness is set by modality (spread 0.975): it exists only for X-ray. Class imbalance is severe (ratio 70.25 for modality, 79.31 for body region), so macro-F1 rather than accuracy is the headline. The pretraining-overlap caveat is why a second, non-biomedical image encoder was added. One rule did not fire and is good news: the train/test split shows no meaningful shift.

## Analysis plan and decisions

- **Two image encoders, not one.** Step enc_image_biomedclip (frozen BiomedCLIP image embedding) shares a space with the captions, so agreement between images and captions can be measured. Step enc_image_dinov2 (frozen DINOv2, self-supervised and trained without captions) was added because the data description warns that biomedical image-text models were trained on PubMed Central figure-caption pairs. Using BiomedCLIP alone would have left that caveat untested.
- **Caption probed separately, never fused.** Step enc_caption_biomedclip embeds captions. The probes score each input on its own, with no concatenation, so the caption score is visible as a leakage measure. A fused image+caption model would hide it.
- **Probes on the official split with macro-F1.** Steps probe_modality and probe_body_region fit logistic and kNN classifiers on the frozen embeddings, train on the official training split and score on the official test split. Macro-F1 is the headline because of the imbalance. Rows without a label are excluded rather than treated as a class, because a "missing body region" class would just be a modality detector. Classes with fewer than 10 training images are not scored (this excluded breast).
- **Variation with the split as a negative reference.** Steps variation_image and variation_image_dinov2 compute R² and kNN enrichment for each label and for the split against 20 label permutations. Both encoders were used so the answer to the variation question does not rest on one encoder.
- **Cross-modal retrieval.** Step crossmodal_image_caption measures whether each image retrieves its own caption (recall@k, the fraction found among the top k) in the shared BiomedCLIP space.
- **Rejected:** a separate PCA step, because the probes and variation run directly on the 512-dimension embeddings. k-means clustering, because label-structure agreement is already measured by kNN enrichment and the probes. Preprocessing and the expression-specific tools, because there is no count matrix or condition design. The whole plan ran in under a minute of the 30-minute budget.

## Results

**Sources of variation (q1).** In both image encoders, modality and body region are far above their permutation baselines. BiomedCLIP gives R² 0.1634 for modality (baseline 0.0008) and 0.2171 for body region (baseline 0.0039). DINOv2 gives 0.3497 and 0.2249. kNN enrichment (how much more often a sample's neighbours share its label than by chance) is 3.6694 and 4.0068 in BiomedCLIP. The two R² values are not directly comparable, because body region is measured only on 2172 X-ray rows and modality on 7934 rows. The encoders also disagree on which is larger, so the report does not rank them. The official split explains R² 0.0012 (baseline 0.0002) with kNN enrichment 1.0201. That is detectable but negligible next to the labels, so there is no meaningful train/test shift.

**Label reliability (q2).** Modality is missing for only 0.0083 of images and agrees with the image structure in both encoders. Its weakest class is angiography (per-class F1 0.8 BiomedCLIP logistic, 0.7556 DINOv2 logistic), plausibly because angiograms are X-ray based and sit next to X-ray in the embedding. Body region is reliable only as an X-ray label: it is absent for every other modality. Within X-ray, spine (0.5714 BiomedCLIP logistic, 0.619 DINOv2 logistic) and pelvis (0.7164, 0.6111) are the weakest classes, and breast (13 images) cannot be evaluated. Image-caption label agreement (0.9264 for modality vs chance 0.2631) is high but is not independent evidence, because the labels were partly extracted from the captions.

**Learnability from images (q3, primary).** Modality: image macro-F1 is 0.9321 / 0.9593 (BiomedCLIP logistic / kNN) and 0.9195 / 0.9128 (DINOv2), against random 0.1658 and majority 0.0917. Balanced accuracy is 0.9733 (BiomedCLIP logistic), against chance 0.1667. PET reaches per-class F1 0.9091 to 1.0, but on very few test images. Body region (X-ray, 7 classes): 0.7984 / 0.8113 (BiomedCLIP) and 0.7638 / 0.7172 (DINOv2), against random 0.141 and majority 0.0799. With logistic probes the encoders show no clear difference. With kNN, DINOv2 is lower by more than the spread (SD 0.024 and 0.0288). The conservative image-only body-region estimate is therefore the DINOv2 value.

**Where a naive model is misled (q4).** (1) Captions. A caption-only probe reaches macro-F1 0.9376 (kNN) for modality and 0.8135 for body region, about as high as the images. Caption-minus-image gaps (-0.0206, -0.0217 for modality) are within the spread, but that does not mean captions are safe. It means text alone nearly solves the task on labels partly derived from it, and a frozen text embedding is only a lower bound on what keyword reading would achieve. Image and caption are tightly coupled: an image retrieves its own caption first in 0.5202 of cases among 1655 candidates (recall@10 0.8858, chance 0.006). (2) Imbalance. For body region, accuracy (0.8546) exceeds balanced accuracy (0.8282), so accuracy flatters the result. For modality the opposite holds (0.9615 vs 0.9733), so imbalance is not inflating the modality accuracy here, though small classes such as PET carry little test support. (3) Missing-by-design labels. A body-region model trained on these labels is valid only for X-ray input. (4) Split. There is no meaningful split shift (R² 0.0012).

FIGURE: figures/probe_modality__per_class_f1.png | Modality is learned from both image encoders at per-class F1 near or above 0.9 except angiography, and the caption-only probe is just as good, which is the leakage risk.
FIGURE: figures/probe_body_region__per_class_f1.png | Within X-ray, chest and skull/jaw are easy while spine and pelvis are the weakest, and BiomedCLIP leads DINOv2 on several classes.
FIGURE: figures/variation_image__variation.png | Both labels explain far more image variance than their permutation baselines, while the train/test split explains almost none (R² 0.0012); the label bars use different row sets.
FIGURE: figures/umap_image__umap.png | Picture only (trustworthiness 0.9756 vs 0.7926 for two principal components): modalities form separate islands, body region is defined only inside the X-ray island, and train and test overlap throughout.

## Critic

- **High — leakage measure gives no usable answer.** The critic is right that the caption-minus-image gap was the wrong leakage measure: it is near zero and changes sign. The Results now report the caption-only score (0.9376) as the absolute leakage figure and state that it is a lower bound. A keyword-match caption baseline would be the right test, but no available tool computes it, so this is listed as a limitation and recommendation rather than re-run.
- **Circular reliability evidence.** Accepted. Image-caption agreement is no longer used to support label reliability; the q2 verdict rests on the image-only probes and enrichment in both encoders.
- **Variation ranking invalid.** Accepted. The two label R² values use different rows and the encoders disagree, so the report does not rank them.
- **Body region depends on BiomedCLIP.** Accepted. DINOv2 is given as the conservative estimate, and possible pretraining inflation is stated as a limitation.
- **Color-mode shortcut not measured.** Correct. No step tested whether color mode or image size predicts modality, so this remains an open shortcut risk (limitation and recommendation).
- **Related panels across the split.** Possible and not tested. There is no article identifier, so probe scores may be inflated by sibling panels; stated as a limitation.
- **Missing gap metrics.** The gaps are described from the critique's figures rather than emitted as metrics; the accuracy vs balanced-accuracy reversal for modality is now reported.
- **Small classes.** Accepted. Breast is excluded from body-region scoring, and PET per-class F1 rests on few test images; both are stated.
- **Split shift negligible.** Agreed and reported that way. The probe spread reflects test-set resampling only.

## Limitations

- Labels were partly extracted from captions, and captions often name the modality, so any caption-using score overstates what images support.
- BiomedCLIP was trained on PubMed Central figure-caption pairs and may have seen these images. Results that only BiomedCLIP supports (the body-region kNN advantage, the retrieval numbers) may be inflated.
- There is no article-level grouping. Panels from the same figure may fall on both sides of the split and inflate kNN scores.
- Body region exists only for X-ray, and breast (13 images) could not be scored. PET (52 images) has very few test images.
- The color-mode shortcut (0.617 RGB vs 0.383 grayscale) was not tested.
- Probes use frozen embeddings and one official split. The spread covers test resampling only, not training variation.
- The labels hold no finding or disease concepts, so nothing here speaks to diagnostic classification.

## Recommendations

- Train the modality classifier on images only, and keep captions out of the model inputs and the evaluation. Image-only macro-F1 is 0.9195 to 0.9593 across encoders.
- Treat body region as an X-ray-only label. Merge or drop breast, and expect spine and pelvis to be the weak classes. Use the DINOv2 estimate (0.7638 logistic) as the expected image-only level.
- Before training, check how far color mode, image size and aspect ratio predict modality, and convert all images to grayscale if they do.
- Group splits by source article if article identifiers can be recovered, and look for near-duplicate panels between train and test.
- Report macro-F1 and per-class F1 with test support; give angiography and PET specific attention.
