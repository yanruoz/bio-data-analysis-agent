## Summary
The collection is usable for an image classifier of imaging modality, with care. From frozen image embeddings alone, a nearest-neighbour probe reaches macro-F1 0.9593 for modality (bootstrap SD 0.0135) against 0.1658 for frequency-matched guessing. Body region is learnable only for X-ray images, where it reaches macro-F1 0.8113 (SD 0.024); it is missing for 0.7279 of images, and its rarest class (breast) is too small to evaluate. The train and test shards do not differ: the split explains 0.0016 of image variance.

## Challenges found
The profile flagged eight challenges. The two that most change the analysis are label leakage through captions (captions name their own modality in 0.4516 of cases) and body-region labels that exist only for X-ray images.

## Analysis plan and decisions
- Both modalities were encoded with the same frozen biomedical image-text encoder, so image-caption agreement could be measured directly in one space.
- Variation was ranked on 30 principal components of the image embeddings, with a permutation baseline for every grouping.
- Each label was probed from images alone, captions alone, and both, so the gap between image-only and caption-only performance measures leakage.
- Clustering was not used: the declared labels already define the structure to audit.

## Results
Body region and imaging modality dominate the image representation (variance explained 0.3309 and 0.2325, against permutation baselines of 0.0038 and 0.0008), while the official split explains almost none.

For modality, image-only and caption-only probes are close (0.9593 and 0.9376 macro-F1), so captions do not give a large shortcut for this label, although they name it often. Angiography is the weakest class.

Images and captions agree: 0.8858 of images retrieve their own caption among the top 10 of 1,655 candidates (chance 0.006).

FIGURE: figures/var_image__variation.png | Body region and modality explain far more image variance than the train/test split, whose effect is near its permutation baseline.
FIGURE: figures/probe_modality__per_class_f1.png | Image-only and caption-only probes reach similar per-class F1 for modality; angiography is hardest for both.
FIGURE: figures/probe_region__per_class_f1.png | Body region is learnable from X-ray images for most regions, with spine and upper limb weakest.
FIGURE: figures/xmod__retrieval.png | Images and captions retrieve each other far above chance in the shared encoder space.

## Critic
Not run in this development build.

## Limitations
- The encoder was pretrained on PubMed Central figures and may have seen these images, so scores may be optimistic.
- Only one official test shard is used, so spread comes from bootstrap resamples of that shard, not from new data.
- Body-region results apply to X-ray images only.

## Recommendations
- Train an image-only modality classifier; report macro-F1, not accuracy.
- Do not train a body-region model on all images; restrict it to X-ray images and merge or drop breast.
- Keep captions out of the classifier's inputs when the goal is an image model.
