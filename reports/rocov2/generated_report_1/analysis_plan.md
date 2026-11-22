# Analysis plan

**Objective:** Before we train a classifier on this radiology image–caption collection, audit it: what are the main sources of variation, which labels are reliable and learnable from the images, and where would a naive model be misled?

**Interpretation:** The user wants a pre-training audit, not a classifier: rank what drives variation in the images, judge each declared label for reliability (missingness, construction) and image-only learnability, and list traps such as caption leakage and imbalance.

## Questions
- q1 (variation_sources): What are the main sources of variation in the image representations?
- q2 (label_learnability): Which labels are reliable and learnable from the images alone?
- q3 (leakage): Where would a naive model be misled (leakage through captions, imbalance, missing labels, split shift)?

## Challenges
- **unstructured_modality** (high): Images and captions cannot be analyzed numerically until a pretrained encoder turns them into vectors; every later result depends on that encoder.
- **heterogeneous_inputs** (medium): Images range from 250 to 896 pixels wide and mix grayscale and RGB, so the encoder's resizing must absorb these differences or they become a nuisance signal.
- **label_input_leakage** (high): Captions name their own imaging modality in about 45% of cases and labels were partly extracted from captions, so a caption-based model would look better than an image model can be.
- **class_imbalance** (high): Body region ranges from over 1,000 chest images to 13 breast images, so accuracy would reward predicting the large classes; macro-F1 and per-class F1 are needed.
- **missing_values_or_labels** (high): Body region exists only for X-ray images, so its missingness is tied to modality; any body-region model learns X-ray images only and cannot be applied to other modalities.
- **small_groups** (medium): Some body-region classes have fewer than 30 images, so their per-class scores are unstable and may need to be excluded or reported with caution.
- **multimodal_paired** (high): Every image has a caption, so agreement between the two modalities can be measured and used to judge whether captions are trustworthy descriptions of the images.
- **pretraining_overlap** (medium): The frozen encoder was trained on PubMed Central figures, which may include these images, so its scores may be optimistic for truly new images.

## Steps
- **enc_image**: encode {"modality": "image"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, heterogeneous_inputs, pretraining_overlap; answers: -
  - reason: Images need a pretrained encoder; the biomedical CLIP encoder is cached and shares a space with the caption encoder, which the cross-modal check needs.
- **enc_caption**: encode {"modality": "caption"} {"encoder": "biomedclip_frozen"}
  - addresses: unstructured_modality, multimodal_paired; answers: -
  - reason: Captions are encoded with the same model as the images so image-caption agreement can be measured without fitting a mapping.
- **pca_image**: pca {"rep": "step:enc_image"} {"n_components": 30}
  - addresses: -; answers: q1
  - reason: Thirty components keep most image-embedding variance (the profile's 30-component fit keeps the share cited) while making variance attribution per component stable.
- **var_image**: variation {"rep": "step:pca_image"} {"groupings": ["label:modality", "label:body_region", "split"]}
  - addresses: missing_values_or_labels; answers: q1, q3
  - reason: Ranks modality, body region and the train/test split as sources of image variation with permutation baselines; a split effect would mean a naive model is evaluated on shifted data.
- **umap_image**: umap {"rep": "step:pca_image"} {"color_by": ["label:modality", "label:body_region"]}
  - addresses: class_imbalance; answers: q1
  - reason: A picture of how the imaging modalities and body regions separate; it shows where small classes sit, but the numbers come from the variation and probe steps.
- **probe_modality**: probe {"reps": ["step:enc_image", "step:enc_caption"], "label": "label:modality"} {"models": ["knn", "logistic"], "concat": true}
  - addresses: label_input_leakage, class_imbalance; answers: q2, q3
  - reason: Compares image-only and caption-only prediction of modality with macro-F1; if captions win clearly that is the leakage a naive model would exploit.
- **probe_region**: probe {"reps": ["step:enc_image", "step:enc_caption"], "label": "label:body_region"} {"models": ["knn", "logistic"], "concat": false, "min_class_train": 10}
  - addresses: small_groups, missing_values_or_labels; answers: q2, q3
  - reason: Body region exists only for X-ray images and has small classes; per-class F1 shows which regions are learnable from images and which are too rare.
- **xmod**: crossmodal {"reps": ["step:enc_image", "step:enc_caption"]} {"labels": ["label:modality"]}
  - addresses: multimodal_paired; answers: q3
  - reason: Measures whether captions match their own images; low agreement would mean caption-derived labels are unreliable descriptions of the images.
- not used **cluster**: The declared labels already give the structure to audit; clusters would add a second unlabeled partition without answering a question here.
