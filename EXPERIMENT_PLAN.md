# Virtual try-on: plan for the next experiments

**29 December 2026** · FLUX.2 Klein Base 4B + LoRA · one RTX 5060 Ti (16 GB)

## 1. What we want

Put a traditional outfit on a person from **one photo of the person and one photo of the garment**, while keeping:

1. **Her face.** This is the main problem.
2. **Everyday Islamic hijab:** arms, chest, and legs covered. A little hair, neck, wrist, or foot is fine.
3. **The outfit as it is:** headwear, robe, length, and pants worn the right way.

**Rules**

- No description of the person at run time, because that would need another heavy model. Prompts contain only garment features and fixed sentences.
- No masking or pasting on the output.
- Prompts stay short.
- Remaking images is expensive, so we relabel before we remake.
- No person or garment appears in both training and test.

**Not in this plan:** a general try-on model for modern clothes, and a larger base model.

## 2. Where we are

| Fact | Number |
|---|---|
| Data (`mahalli-v1`) | 124 training pairs (42 people), 22 test pairs (10 people), 6 extras |
| Face-only similarity to the input photo, old 20-pair test | targets **0.80**, base 0.64, female-only LoRA 0.66, Face L1 0.63 |
| Same score for reference | different people 0.28, her real face 0.96 |
| Loss from the VAE alone | small: similarity stays about 0.94 |
| Face area in the main loss | about 2% |
| Steps where Face L1 was active | 155 of 1,000 |

**What this tells us:** the targets show that 0.80 is possible, but our models do not reach it. The face is mostly lost when the model redraws the head for new headwear.

## 3. The problems and what we will do

| # | Problem | Solution | Where |
|---|---|---|---|
| 1 | Face changes | Face close-up as image 3, then more face weight in the loss | Runs 1–3 |
| 2 | Headwear is inconsistent | Label each pair's case and say it in the prompt | A1, A2 |
| 3 | Hijab too tight in base outputs | Remove "hair fully covered" from the prompt | A2 |
| 4 | Body must stay modest | One fixed sentence and a pass/fail check | A2, A5 |
| 5 | Robes and shawls confuse the model | `wrap` label, short drape sentence, worn-style garment photos | A1, S3 |
| 6 | Coat or chador must come off | Already works in the cases we checked. New data adds more | A4 |
| 7 | Short dresses stretched, pants lost | `length` and `pants` labels, new pairs | A1, A4 |
| 8 | Results jump between checkpoints | Falling learning rate, averaged final model | Section 6 |
| 9 | LPIPS and FID do not answer our questions | Separate scores for face, garment, and rules | A5 |

## 4. To-do list

### Part A. Preparation (almost no GPU)

- [ ] **A1. Label every garment and pair.**
  Add `headwear`, `wrap` (none / head / shoulder), `length` (full / short), and `pants` to `garments.json`. For each pair, record the headwear case: *from the photo*, *matching*, or *keeps her own*. Claude drafts the labels from the images; you check them, especially `length`.
  *Why:* about 15 of the 100 women's targets do not follow the headwear rule. A label turns them into correct examples, so nothing needs remaking.
- [ ] **A2. Write the new prompts** as `metadatav1.json`. Keep `metadatav0.json` unchanged. See Section 5.
  *Why:* the old prompt asks for full hair covering and never says which headwear case applies.
- [ ] **A3. Deal with doubtful targets.**
  `022-028-054` turns a tunic with trousers into a gown: remake it or leave it out. `040-067-040` (test) hides the pants: you decide whether it is acceptable.
  *Why:* wrong targets teach exactly the mistakes we want to remove.
- [ ] **A4. Add the new data, then freeze it.**
  Useful additions: new people (about two outfits each), women starting in chadors or jackets, and robes and shawls. **Save person photos at the highest resolution you have**, because the close-up uses it. Lower priority: 20–30 short dresses without pants. Their targets keep her own pants if visible, and otherwise show plain dark pants.
  **Set aside about 10 new pairs** (at least 5 new people, with garments nobody else wears) for the final check D2. Do not train on them or look at results on them until then. All other new pairs go to training.
  *Why:* 42 people is few for learning faces. Freezing matters because adding data between runs would make them impossible to compare.
- [ ] **A5. Build the evaluation** (Section 7) and check it on the images we already have.
  *Why:* you already caught headwear affecting the face score. A metric must agree with your eyes before we trust it.
- [ ] **A6. Update the scripts.**
  Read `mahalli-v1`, refuse a text cache made from different captions, accept a third image in training and rendering, and use the new settings and preview schedule.
  *Why:* the scripts still default to old folders, and an edited caption can be silently ignored.

### Part B. Small experiments

| # | Test | Question | What we do | Passes if | GPU time (estimate) |
|---|---|---|---|---|---|
| **S1** | Distilled Klein | Can we use the 4-step model for previews and evaluation? | Base and Face L1 step 800 on the old 20 test pairs, distilled against the existing 50-step images. LoRA strength 1.0, then 0.8 and 1.2 on 5 pairs | Average face-only score within 0.03 of the 50-step images, no clear loss in LPIPS, images that are easy or hard for one model are mostly the same for the other, and you accept the face and garment detail | under 1 hour |
| **S2** | Checkpoint averaging | Does averaging give a steadier model? | Average saved Face L1 checkpoints 800, 900, and 1,000. Render the old 20 pairs | Not worse than the mean of the three on face and LPIPS. If it fails, the final model is simply step 2,000 | 10 min distilled, 2 h base |
| **S3** | Robes | Do worn-style photos or a drape sentence fix robes? | Four cases (`088-081-064`, `016-042-064`, `018-042-042`, `082-077-039`), each with flat or worn garment photo and old or new prompt, on the base model and Face L1 step 800 | One combination is correct in at least 3 of 4 cases and beats flat photo + old prompt. A failure does not rule the idea out, because the LoRA was trained on old prompts | 15 min distilled, 2.5 h base |
| **S4** | Overfit four pairs | Does the training setup work at all? | Train on 4 pairs for 300 steps, before **each** new kind of run | Each face comes within 0.03 of its own target's score, and the outfits match | about 1.5 h each |
| **S5** | Memory and speed | Does the third image fit in 16 GB? | 10 steps with a 256×256 and a 512×512 close-up, with and without the decoded face loss | No out-of-memory error | 15 min |

**If S1 fails,** previews use the base model with fewer steps, and final evaluation uses the base model with 50 steps.
**If S3 passes with worn photos,** we use the `headgear-garments` version for garments with a robe or shawl wherever it agrees with the target.

### Part C. Main training runs

Each run changes **one thing** and starts from a fresh LoRA. If a change does not help, the next run goes back to the best version so far.

| Run | Images | Prompts | Inputs | Loss | Settings |
|---|---|---|---|---|---|
| Old runs | 76 pairs | v3 | person, garment | main loss (+ Face L1, ArcFace) | constant learning rate, 1,000 steps |
| **0. New baseline** | **frozen new data + 20% outfit swaps** | **new short prompts** | person, garment | main loss only | **new settings** |
| **1. Close-up** | same | + "Image 3 is a close-up of her face." | **+ face close-up** | same | same |
| **2. Face weight** | same | same | same | **face area counts 5× in the main loss** | same |
| **3. Face detail** | same | same | same | **+ LPIPS and L1 on the decoded face** | **about 35% low-noise steps** |
| **4. Repeat** | same | same | same | the winner **and Run 0** | **second seed for both** |
| **5. Rank** | same | same | same | the winner | **rank 32** |

- [ ] **Run 0. New baseline.** *Why:* the data, split, prompts, and settings all changed, so old runs cannot be the reference.
- [ ] **Run 1. Face close-up.** *Why:* her face is only about 105 pixels wide at training size, but 150–185 pixels in the original photos we measured. The close-up gives the model that lost detail, and far more latent cells for the face than the roughly 7×7 it has now. A loss can only push the model; it cannot add information.
- [ ] **Run 2. Face weight.** *Why:* the face is about 2% of the main loss. Counting it 5× raises that to about 9%, on every step and without decoding.
- [ ] **Run 3. Face detail loss.** *Why:* it compares real pixels and texture, such as eyes and skin. It needs a fairly clear image, so it only works at low noise. It changes two things together, the loss and the share of low-noise steps, because the loss is hardly active without them. **Skip it if the best run so far is already within 0.03 of the targets' score on the new test set.**
- [ ] **Run 4. Second seed, for the winner and the baseline (two nights).** *Why:* repeating only the winner would not show that its advantage is real.
- [ ] **Run 5. Rank 32.** *Why:* the closest published try-on LoRA uses 32. Worth testing once the method is fixed.

**Backup ideas** if the face is still weak: head-and-shoulders training crops (20–25% of steps), ArcFace loss against the input photo, or a baseline without outfit swaps to check that they help.

### Part D. Using the model

- [ ] **D1. Best of four.** Generate four images with different seeds and keep the one whose face best matches the input. *Why:* better faces without training. It is only practical if the distilled model works.
- [ ] **D2. Final check on completely new people and garments** from your new data. *Why:* by then we will have chosen every winner on the 22-pair test set, so it is no longer a neutral judge. This uses the 10 pairs set aside in A4.

## 5. Details of what changes

### Prompts

| Case | Women |
|---|---|
| Headwear in the photo | Dress the woman in image 1 in the outfit and headwear from image 2. |
| No headwear | Dress the woman in image 1 in the outfit from image 2 with a matching headscarf. |
| Keeps her own | Dress the woman in image 1 in the outfit from image 2. … Keep her headwear, face, pose, and background. |

Added only when the garment needs it, in this order:

1. Puffy: "Make the skirt slightly puffy."
2. Robe or shawl: "Drape the shawl over her head." or "… over her shoulder."
3. Pants in the photo: "outfit" becomes "outfit and pants" ("outfit, pants, and headwear" with headwear).
4. Short with no pants: "Keep the dress short, with pants below."

Always added for women: "Keep her arms, chest, and legs modestly covered. Keep her face, pose, and background."

Men: "Dress the man in image 1 in the outfit (and headwear) from image 2. Keep his (hair,) face, pose, and background." "Hair" is used when the garment has no headwear.

*Keeps her own* describes existing training pairs. At run time, it can only be a choice made by the user.

### Outfit swaps

A training target of a person in outfit A becomes the **input** for the same person in outfit B. We have up to 292 such pairs from the 124 training pairs. They are used for about **20% of steps**, spread evenly across people.

- Never made from test or extras images.
- With the close-up, image 3 comes from her **real photo**, not from the generated target, so it shows her true face.
- Targets labelled *keeps her own* are not used as swap targets.
- The test set contains only real pairs.

*Why:* they teach the model to keep the face while everything around it changes, and to remove old robes, at no cost.

### Face close-up

- Cropped automatically with the YuNet face detector from **image 1**, at its original resolution, then resized to 256×256 or 512×512. S4 is run with both. We use 256 unless 512 is clearly better, because these photos hold little real detail beyond 256.
- Cropped tightly, from the eyebrows to the chin, so the old headscarf is mostly outside the crop.
- Made the same way in training, evaluation, and real use.
- If no face is found in a training image, that pair is reported and left out.

### Face weight in the main loss

- The area comes from the face found in the **target**, turned into a soft-edged map on the 48×64 latent grid.
- Weights are rescaled so their average stays 1. Otherwise the learning rate would change in effect.

### Face detail loss (Run 3)

- Active only when noise is 0.5 or less.
- Compares the decoded face with the target's face.
- Its strength is set by measuring how hard each loss pushes the LoRA, aiming for 10–20% of the main loss.

## 6. Training settings for Runs 0–4

| Setting | Value | Why |
|---|---|---|
| Learning rate | `1e-4`, falling to `1e-5` along a cosine curve, 100 warm-up steps | Smaller steps at the end should reduce jumps between checkpoints |
| Steps | 2,000, or about 16 passes over the data if it grows | The main loss on held-out pairs was still falling near step 1,000 |
| Batch / accumulation | 1 / 1 | Memory, and time |
| LoRA | rank 16, alpha 16, all 25 blocks (80 layers) | Same as before, so the comparison stays fair |
| Optimizer | AdamW, weight decay 0.01, gradient limit 1.0 | Same as before |
| Image size | 768×1024 | Same as before |
| Save and preview | **every 200 steps, 5 images** | Your choice. Previews use the distilled model if S1 passes |
| Seed | 42 | A second seed in Run 4 |
| **Final model** | **average of steps 1,600, 1,800, and 2,000** | Decided now, so we do not pick a lucky checkpoint |

**Preview pairs, always the same:** `045-072-030` (headwear), `056-055-040` (pants), `076-021-050` (long dress), `082-077-039` (shawl), and `145-103-089` (man).

**Do not stop and resume** a run with a different number of steps: the learning-rate curve would change.

**Time per run (estimate):** 2,000 steps at about 15 seconds is 8–9 hours. Previews add about 20–30 minutes with the distilled model, or 4–5 hours with the base model. That is why S1 comes first. Runs 1–3 will be slower than Run 0.

## 7. Evaluation

Every final model is tested on the 22 test pairs with 2 seeds each, using the distilled model if S1 passes. The untrained model is tested once in the same way, and the targets are scored too, to show the highest realistic result. The overall winner is confirmed once more with the 50-step base model.

| Metric | Compared with | Role |
|---|---|---|
| **Face similarity** (ArcFace, face only) | input photo | **Main score** |
| Face similarity (ArcFace, face only) | target | Did it learn what we showed it? |
| Face LPIPS (aligned, 128×128, face only) | target | Skin, eyes, expression |
| Face L1 (aligned, face only) | target | Matches the training loss, so we can see whether improving the loss improves the image |
| Face FID and KID | target faces | Rough indicator only: too few images |
| Garment similarity (DINOv2, clothing area) | target | Must not get worse |
| Pose distance | input photo | Warning only |
| Full-image LPIPS and FID | target | Link to the old report |
| Main loss on held-out pairs | – | Shows overfitting |

**Checklist for each image (pass/fail).** Each sheet mixes the new model with the previous best in random order, without names, so you do not know which is which: correct headwear, covered to your standard, right length and pants, robe worn correctly, old outerwear removed, still the same person.

**Rules**

- A missing face counts as a failure.
- Average per person first, then across people.
- Compare models on the same pairs and seeds, and show the likely range.
- **A run wins if** the face score improves by at least 0.05 and by more than its likely range, garment similarity does not fall by more than its own range, and no checklist item loses more than 2 of the 22 pairs.
- **If the gain is smaller or unclear**, we keep the simpler version and note it as "not proven", not as "does not work".
- **If numbers and your eyes disagree, your eyes win**, and we investigate the metric.

## 8. Order and time

| Day | GPU | You |
|---|---|---|
| 1 | S1 distilled, S2 averaging, S3 robes | Judge S1 and S3 |
| 2 | – | Check labels (A1), decide on doubtful targets (A3) |
| 3 | S5 memory, S4 overfit | Approve the metrics (A5), freeze the data (A4) |
| 4 onward | One main run per night: 0, 1, 2, 3, 4 (two nights), 5 | Fill in one checklist per model |

If the new data is not ready by day 3, we start with the current 124 pairs and add the new data as a separate later run.

## 9. Approaches we considered

| Approach | Decision | Reason |
|---|---|---|
| **Close-up, then loss** | **Chosen** | Adds missing information first, then more pressure |
| Correct the faces in the targets | Dropped | You checked the targets and they are good enough. Blending also left visible edges |
| Loss changes only | Not alone | Cannot add detail the model does not see |
| Paste or mask the real face onto outputs | Rejected by you | Masks are not accurate |
| Headwear: always provide it, or always generate it | Not chosen | One needs headwear in every photo; the other loses traditional headwear. Both need images remade |
| ArcFace loss | Left out for now | Scored lower than Face L1 at 8 of 10 checkpoints |
| Horizontal flips | Rejected by you | – |

## 10. Risks

| Risk | What we do |
|---|---|
| The close-up makes the model keep the old scarf | Tight crop. Check headwear in S4 and in the checklist |
| The third image does not fit in memory | Use 256×256, or move some blocks to the CPU |
| Preview pairs come from the test set | They are only for watching progress. The final step is fixed in advance |
| Too much face weight harms the outfit | The garment score and checklist would show it. Try 3× |
| Too few "keeps her own" examples (about 15) | Treat this case as optional |
| Swapped inputs are generated images | Limited to 20%, and tested only on real photos |
| Ten test people is still few | Second seed, likely ranges, and D2 on new people |

## 11. Left to the builder

File names and code structure, how the soft face map is computed, how swaps are sampled, how the distilled model shares the GPU during previews, which keypoint model to use for pose, and the layout of comparison sheets.
