# Analysis plan

**Objective:** Before we train a classifier on this radiology image–caption collection, audit it: what are the main sources of variation, which labels are reliable and learnable from the images, and where would a naive model be misled?

**Interpretation:** The user is deciding whether to train an image classifier on this collection, and on which of the two declared labels (imaging modality, X-ray body region). They need to know what structures the image and caption embeddings (labels vs. the official train/test split), whether each label is trustworthy given its construction and missingness, how well each label can be predicted from the images alone against a majority/chance baseline, and which shortcuts (caption text that names the label, class imbalance, label missingness tied to modality, pretraining overlap of the encoder) would make a naive model look better than it is.

## Questions
- q1 (variation_sources): What are the main sources of variation in the image and caption embeddings: the modality label, the body-region label, or the official train/test split?
- q2 (label_reliability): Are the modality and body-region labels reliable: how much is missing, is the missingness structured, and do the labels agree with the structure of the images?
- q3 (label_learnability): How well can each label be predicted from the images alone, per class, compared with a majority-class baseline and across more than one image encoder?
- q4 (leakage): Where would a naive model be misled: how much better do captions predict the labels than images (text leakage), how much does class imbalance inflate accuracy, and does the train/test split shift?

## Challenges
- **unstructured_modality** (high): Both inputs are raw images and free-text captions, so every learnability verdict depends on which frozen encoder produced the features. With only one encoder a weak score could be an encoder failure rather than an unlearnable label; two cached image encoders (one biomedical image-text model, one general self-supervised model) let the image-only verdict be checked for encoder dependence.
- **label_input_leakage** (high): About 45% of captions literally name their own modality and 33% name their own body region, and the codes were partly extracted from the captions. A classifier fed captions (or an image-text model scored with captions) would report near-perfect accuracy that says nothing about what is visible in the image. Caption-based scores must be reported only as a leakage reference, never as evidence of learnability from images.
- **class_imbalance** (high): CT is 3653 images and PET only 52; chest is 1031 X-rays and breast 13. A naive model scored by accuracy would look good while failing PET and breast entirely, so learnability must be judged by macro-F1 / balanced accuracy and per-class scores against a majority-class baseline.
- **missing_values_or_labels** (high): Body region is missing for 73% of images and the missingness is entirely determined by modality: it exists only for X-ray (2.5% missing there) and is absent for every other modality. A body-region model therefore only applies to plain X-rays; training it on all images or treating 'missing' as a class would teach it to detect modality, not anatomy. The 0.8% of images without a modality code must be dropped, not imputed.
- **multimodal_paired** (high): Image and caption are paired, and the objective asks about learnability from images, so the two must be analyzed separately and compared rather than fused: fusing would import the caption leakage into the image model. Neighbourhood overlap of 0.1749 vs chance 0.0025 shows the two views share structure, which is what makes the caption-vs-image comparison a useful leakage measure.
- **heterogeneous_inputs** (medium): Widths run from 250 to 896 px and 62% of images are stored as RGB while 38% are grayscale. If color mode or size correlates with modality (e.g. colour ultrasound or PET overlays), a classifier could learn the file format instead of the anatomy; encoders must resize and convert inputs consistently, and color mode remains a possible shortcut that we cannot test directly.
- **small_groups** (medium): Breast has 13 X-rays in total, so after the official split its test-set score rests on a handful of images and is not a stable estimate; per-class results for breast must be flagged as unreliable rather than used to judge the body-region label.
- **pretraining_overlap** (medium): The biomedical image-text encoder was trained on PubMed Central figure-caption pairs, the same source as these images, so its image embeddings may encode memorized caption content and inflate image-only scores. Comparing against the general-domain self-supervised encoder, which was not trained on captions, bounds how much of the image score could come from this overlap.

## Steps
- **enc_image_bmc**: encode {"modality": "image"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, heterogeneous_inputs, multimodal_paired; answers: q1, q3
  - reason: Images are raw files of varying size (width 250-896 px) and colour mode, so they need a frozen encoder that resizes and converts them consistently. The biomedical image-text encoder is used for images because it shares one embedding space with the caption encoder, so image-caption agreement can be measured directly.
- **enc_image_dino**: encode {"modality": "image"} {"encoder": "dinov2_vitb14_frozen"}
  - addresses: unstructured_modality, heterogeneous_inputs; answers: q3
  - reason: A second, general-domain self-supervised image encoder that never saw captions. If image-only learnability holds under it too, the verdict is not an artefact of the biomedical encoder's possible pretraining overlap with these PubMed Central figures.
- **enc_caption_bmc**: encode {"modality": "caption"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, multimodal_paired; answers: q1, q4
  - reason: Captions need a text encoder; this is the only cached one, and it matches the image encoder's space so cross-modal agreement is meaningful. Caption features are used only as a leakage reference, since 45% of captions name their own modality.
- **var_image**: variation {"rep": "step:enc_image_bmc"} {"groupings": ["label:modality", "label:body_region", "split"]}
  - addresses: label_input_leakage; answers: q1, q4
  - reason: Ranks the two labels against the official split in the image space with permutation baselines, on a larger subsample than the profiler's (the tool caps rows at 8000), so the claim that labels dominate and the split adds almost nothing (profile R2 0.0015 for split vs 0.2213 for modality) is tested, not assumed.
- **var_caption**: variation {"rep": "step:enc_caption_bmc"} {"groupings": ["label:modality", "label:body_region", "split"]}
  - addresses: label_input_leakage; answers: q1, q4
  - reason: Same decomposition in caption space so the size of the label signal in text can be set beside the image one, and so a caption-side split shift is checked as well.
- **probe_modality**: probe {"reps": ["step:enc_image_bmc", "step:enc_image_dino", "step:enc_caption_bmc"], "label": "label:modality"} {"models": ["knn", "logistic"]}
  - addresses: class_imbalance, label_input_leakage, unstructured_modality, missing_values_or_labels; answers: q2, q3, q4
  - reason: Modality learnability from each image encoder separately, with macro-F1 as headline because CT outnumbers PET 70 to 1, and per-class F1 to expose PET (52 images). The caption probe is run alongside as the leakage reference: the caption-minus-image gap measures how much a caption-fed model would be flattered. No concatenation, because fusing in the caption would hide the leakage. Unlabelled images (0.8%) are dropped by the probe.
- **probe_body_region**: probe {"reps": ["step:enc_image_bmc", "step:enc_image_dino", "step:enc_caption_bmc"], "label": "label:body_region"} {"models": ["knn", "logistic"], "min_class_train": 5}
  - addresses: class_imbalance, small_groups, label_input_leakage, missing_values_or_labels; answers: q2, q3, q4
  - reason: Body region exists only for X-rays (missing for 73% of images, all non-X-ray), so the probe runs on labelled X-rays only and its verdict applies only to plain radiographs. min_class_train is lowered to 5 so breast (13 images total) is scored rather than silently dropped; it is a judgment call: the alternative was to exclude it, and keeping it with an explicit instability flag shows the reader where a naive model fails.
- **xmodal**: crossmodal {"reps": ["step:enc_image_bmc", "step:enc_caption_bmc"]} {"labels": ["label:modality", "label:body_region"]}
  - addresses: multimodal_paired, label_input_leakage; answers: q2, q4
  - reason: Paired image and caption: retrieval recall@k against chance and label agreement of cross-modal neighbours check whether the label each caption implies matches what the image looks like, which is a label-reliability check independent of the code extraction.
- **clust_image**: cluster {"rep": "step:enc_image_dino"} {"k": 6, "compare_to": ["label:modality"]}
  - addresses: missing_values_or_labels, class_imbalance; answers: q1, q2
  - reason: Unsupervised clusters of the caption-free general encoder, compared with the modality label by ARI/NMI vs permutation, test whether modality matches the images' own structure without supervision or caption influence. k is fixed at 6, the number of modality classes, so the agreement is not capped by too few clusters (a first run chose k=4 by silhouette). Body region is not compared: clusters over all images are driven by modality and the body-region label exists only within X-rays, so that comparison would not test the label.
- **umap_image**: umap {"rep": "step:enc_image_bmc"} {"color_by": ["label:modality", "label:body_region", "split"]}
  - addresses: class_imbalance; answers: q1
  - reason: One picture of the image space coloured by both labels and the split for the report; visualization only, the claims rest on the variation and probe metrics.
- deferred **pretraining_overlap**: Whether individual images were in the biomedical encoder's pretraining cannot be tested from this data; it is bounded by comparing that encoder with the general-domain encoder in the probes and flagged as a limitation.
- not used **preprocess**: Inputs are image and text embeddings, not count matrices; depth normalization and log transforms do not apply.
- not used **pca**: Encoders give 512-768 dimensions on 10,539 samples, which probes and variation handle directly; an extra reduction would add a choice without answering a question.
- not used **de**: There is no condition-versus-control design or count matrix.
- not used **effect_size**: The profile has no design grouping, only two labels and the split, so there is no control level to measure distances from.
- not used **cpca**: Contrastive PCA needs a control background group; the groupings here are labels and the split, none of which is a control.
- not used **cell_cycle**: Cell-cycle scoring needs gene expression; the modalities here are radiology images and figure captions.
