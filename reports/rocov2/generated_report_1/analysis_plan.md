# Analysis plan

**Objective:** Before we train a classifier on this radiology image–caption collection, audit it: what are the main sources of variation, which labels are reliable and learnable from the images, and where would a naive model be misled?

**Interpretation:** The user is deciding whether to train an image classifier on this image-caption collection and, if so, on which of the two derived labels (imaging modality, X-ray body region) and with what precautions. The audit must say what structures the image embeddings (labels vs. official split), whether each label is trustworthy given how it was built (first UMLS code, partly extracted from captions; body region only defined for X-ray), whether each label can be predicted from the image alone against a chance/majority baseline, and which shortcuts (caption leakage, class imbalance, missing-by-design labels, pretraining overlap) would inflate a naive model's apparent performance.

## Questions
- q1 (variation_sources): What are the main sources of variation in the image (and caption) embeddings: do the modality and body-region labels or the official train/test split structure them?
- q2 (label_reliability): Are the modality and body-region labels reliable: how much is missing and is the missingness structured, how well do labels agree with the image embedding neighborhoods, and are small classes usable?
- q3 (label_learnability): Are modality and body region learnable from the image alone, measured with a class-balanced metric on the official test split against a majority/chance baseline?
- q4 (leakage): Where would a naive model be misled: how much higher is caption-based than image-based prediction (text leakage), how much does accuracy overstate balanced performance under class imbalance, and do train and test differ?

## Challenges
- **unstructured_modality** (high): Both inputs are raw image bytes and free text, so every question (variation, label agreement, learnability, leakage) depends on which frozen encoder turns them into vectors; the image encoder choice decides whether 'learnable from the images' is measured at all, and results are conditional on that encoder.
- **label_input_leakage** (high): 45% of captions name their own modality label and 33% name their body region, and the codes were partly extracted from captions. Any model or agreement score that uses the caption will overstate how learnable the labels are from images; a naive multimodal classifier would learn to read the caption. Image-only and caption-only scores must be reported separately and the caption score treated as a leakage ceiling, not as evidence of label quality.
- **class_imbalance** (high): CT is 3653 images vs PET 52 (ratio 70.25), and chest is 1031 vs breast 13 (ratio 79.31). A naive model optimizing accuracy can look good while failing PET or breast entirely, so learnability must be judged by macro-F1 with per-class F1 against a majority-class baseline.
- **missing_values_or_labels** (high): Body region is missing for 73% of images, and the missingness is almost entirely determined by modality (missing rate 1.0 for every non-X-ray modality, 0.025 for X-ray). A body-region model trained on this data is only valid for X-ray images; treating missing as a class would turn it into a modality detector. The 88 images with no modality code (0.83%) must be excluded rather than imputed.
- **multimodal_paired** (high): Image and caption are paired per sample. For this objective the pairing is a tool for measuring leakage (caption vs image predictiveness) and image-caption agreement, not something to integrate: concatenating them for the learnability question would hide the leakage the user needs to see.
- **heterogeneous_inputs** (medium): Widths range 250-896 px and 61.7% of images are RGB vs 38.3% grayscale (L). Color mode may track modality (ultrasound/angiography/PET figures often colored) and act as a shortcut; the encoder's own resize and channel handling must harmonize them, and a naive model trained from scratch could key on format.
- **small_groups** (medium): Breast has only 13 images across both splits, so its per-class F1 on the test split rests on a handful of images and is unstable; it should be reported but not used to judge the label, and the probe's minimum-class-size rule decides whether it is scored.
- **pretraining_overlap** (medium): BiomedCLIP was trained on PubMed Central figure-caption pairs, possibly including these images, so its embeddings may encode memorized caption content and inflate image-only learnability. A general-domain encoder (DINOv2) not trained on PMC gives a comparison; if the two agree, overlap is a smaller concern.

## Steps
- **enc_image_biomedclip**: encode {"modality": "image"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, heterogeneous_inputs, multimodal_paired; answers: q1, q2, q3, q4
  - reason: Images are raw bytes of varying size (250-896 px wide) and mixed L/RGB mode; BiomedCLIP is cached for both image and caption, so using it for both puts them in one shared space where image-caption agreement can be measured, and its preprocessing resizes and converts all images to the same 3-channel input.
- **enc_image_dinov2**: encode {"modality": "image"} {"encoder": "dinov2_vitb14_frozen"}
  - addresses: unstructured_modality, heterogeneous_inputs; answers: q3, q4
  - reason: BiomedCLIP may have seen these PMC figures with their captions; DINOv2 is a self-supervised general-domain image encoder trained without captions, so image-only learnability from DINOv2 gives a second estimate not exposed to caption text. Agreement between the two would make pretraining overlap a smaller concern.
- **enc_caption_biomedclip**: encode {"modality": "caption"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, label_input_leakage, multimodal_paired; answers: q4
  - reason: Captions name their own modality in 45% of rows; encoding them lets the caption-only probe measure how much a text-reading model would gain over images, which is the leakage measurement. BiomedCLIP is the only cached caption encoder and shares a space with the image embedding.
- **variation_image**: variation {"rep": "step:enc_image_biomedclip"} {"groupings": ["label:modality", "label:body_region", "split"]}
  - addresses: missing_values_or_labels; answers: q1, q2, q4
  - reason: Ranks modality, body region and the official split as sources of image variation with a permutation baseline; the split serves as the train/test shift check (profile R2 0.0015) next to the labels (0.2213 for modality). Body region is evaluated only on the X-ray rows where it exists, which is what the missingness pattern requires.
- **variation_image_dinov2**: variation {"rep": "step:enc_image_dinov2"} {"groupings": ["label:modality", "label:body_region", "split"]}
  - addresses: pretraining_overlap; answers: q1
  - reason: Repeats the variation ranking in the DINOv2 space so the claim about main sources of image variation does not rest on one encoder that may have seen these captions during pretraining.
- **probe_modality**: probe {"reps": ["step:enc_image_biomedclip", "step:enc_image_dinov2", "step:enc_caption_biomedclip"], "label": "label:modality"} {"models": ["logistic", "knn"], "concat": false}
  - addresses: class_imbalance, label_input_leakage, missing_values_or_labels, pretraining_overlap; answers: q2, q3, q4
  - reason: Macro-F1 against majority and random baselines is the headline because CT/PET imbalance is 70.25; per-class F1 shows whether PET (52 images) is learned. Image (two encoders) and caption are probed separately, never concatenated, so the caption-minus-image gap measures text leakage. Rows without a modality code are excluded by the probe.
- **probe_body_region**: probe {"reps": ["step:enc_image_biomedclip", "step:enc_image_dinov2", "step:enc_caption_biomedclip"], "label": "label:body_region"} {"models": ["logistic", "knn"], "concat": false}
  - addresses: class_imbalance, small_groups, label_input_leakage, missing_values_or_labels; answers: q2, q3, q4
  - reason: Body region exists only for X-ray rows (missing rate 1.0 for every other modality), so the probe runs on labeled rows only and the result applies only to X-ray. Breast has 13 images in total; a minimum of 10 training images per class decides whether it is scored, and its per-class F1 will be read as unstable. Caption vs image gap measures leakage (33% of captions name the region).
- **crossmodal_image_caption**: crossmodal {"reps": ["step:enc_image_biomedclip", "step:enc_caption_biomedclip"]} {"labels": ["label:modality", "label:body_region"]}
  - addresses: multimodal_paired, label_input_leakage; answers: q2, q4
  - reason: Measures whether images and captions describe the same samples (retrieval recall@k vs chance) and whether the label of an image's nearest caption matches, in the shared BiomedCLIP space; high label agreement across modalities supports label reliability, while the retrieval level shows how strongly captions are tied to their images.
- **umap_image**: umap {"rep": "step:enc_image_biomedclip"} {"color_by": ["label:modality", "label:body_region", "split"]}
  - addresses: class_imbalance; answers: q1
  - reason: One picture of image-embedding structure colored by the two labels and the split, for the report; it illustrates the variation metrics and is not used as evidence.
- not used **preprocess**: Inputs are image and text, not count matrices; there is nothing to depth-normalize.
- not used **pca**: Variation, probe and crossmodal run on the 512-d frozen embeddings directly; the profile already reports a 30-PC diagnostic space, so a separate PCA step would add cost without a question it answers.
- not used **cluster**: Label agreement with the image structure is already measured by variation kNN enrichment and probe macro-F1 against baselines; k-means ARI would repeat this at 30-90 s cost and the clusters themselves are not asked for.
- not used **cell_cycle**: Not available and not applicable: no expression matrix.
- not used **de**: Not available and no condition/control design.
- not used **effect_size**: Not available and no condition/control design.
- not used **cpca**: Not available and no foreground/background design.
