# Analysis plan: unseen manipulation types

Written 16 December 2026, before any of the new videos was downloaded, processed, or scored.
Changes after this date go in the log at the end, with the reason. Nothing above the log is edited.

## Question

Does the transfer pattern in the paper hold for manipulation types that no model was trained on?

## Data

- Fakes: the official FaceForensics++ test split (70 pairs, 140 fakes per type) at C23 for Face2Face (F2F), FaceSwap (FS), NeuralTextures (NT), and FaceShifter (FSh).
- Reals: the 140 real FF-C23 test videos already used in the paper. The same reals serve all four types.
- Dependency cluster: the FaceForensics++ source pair, as in the paper (70 clusters). A cluster holds its reals and its fakes of all four types.
- Face processing, clip selection (seven clips of 16 frames), and normalization are those of the paper.
- A video that does not yield seven valid clips is excluded, counted, and reported. Nothing is replaced by hand.

## Models

No training. Saved checkpoints only, three seeds each, combined by the mean video logit.

1. SwinFusion++, Swin-B, Video Swin-B, fixed recipe, trained on FF-C23, FF-C40, CDF, DFo (36 checkpoints).
2. Topology control, trained on FF-C23 and DFo (6).
3. If the free GPU hours allow: capacity control on FF-C23 (3), 30x and open variants on FF-C23 and DFo (12).

If group 3 cannot be completed for all its models, none of it is reported.

## Primary analysis

For each training set, the mean ROC-AUC over the four types, SwinFusion++ minus Swin-B and SwinFusion++ minus Video Swin-B. Eight comparisons, one Holm family (m = 8), two-sided, alpha 0.05.

- Test: the rank-based cluster permutation test of the paper, 5,000 permutations. Scores are ranked per model within each type (that type's fakes plus the reals). A cluster's model labels are exchanged jointly for all four types.
- Interval: 95% percentile interval, 5,000 bootstrap resamples of clusters, same resamples for both models.

## Secondary analyses

- The same two differences for each type separately (4 sources x 2 encoders x 4 types, m = 32).
- SwinFusion++ against the topology control, mean over types (2 sources, m = 2).
- Topology control against each encoder, mean over types (2 sources x 2 encoders, m = 4).
- Group 3, if complete: open-gate variants against the topology control, mean over types (2 x 2, m = 4).

Seed-level ROC-AUC is listed for every model. It is descriptive.

## Checks that must pass before scores are read

1. Face pipeline: for at least 10 real and 10 DeepFakes FF-C23 test videos of the paper, the recomputed face-crop recipe gives exactly the stored pixels.
2. Scoring: the FF-C23 test set re-scored on the new GPU gives three-seed ROC-AUC within 0.0005 of the saved value and a rank correlation of at least 0.999 with the saved video logits, for SwinFusion++, Swin-B, and Video Swin-B trained on FF-C23.
3. Statistics: the code reproduces the published paired tests of the paper on the old predictions.

If check 2 fails in one numeric precision, a more exact precision is tried (bfloat16, then float32). New scores are not looked at before the check passes.

All videos, including the 140 reals, are scored on the same GPU type with the same precision.

## Reporting

Every primary result is reported, whatever its direction. The paper states that this test was added after the first results were known, and that it was specified before its own scores were seen.

Known limits, stated in advance:

- The types share source videos with the FF++ training data only through the official split, so identities in the test videos are new to FF-trained models.
- DFo reuses FaceForensics++ source videos. Most real FF-C23 test videos share footage with the DFo training data, as the paper already states, so DFo-trained results carry that caveat.
- FaceForensics++ types date from 2019 and 2020. They test unseen methods, not current ones.

## Change log

1. 16 December 2026, before any new video was scored. The paper's videos were processed with face
   detections that had been stored from an earlier pass on another machine. With those stored detections
   the pipeline gives the paper's recipes exactly (check 1). New videos have no stored detections and are
   detected afresh. On two known videos, fresh detection changed 0.03 to 0.04% of pixel values, by at most
   4 of 255. To keep both classes alike, the 140 real videos are also detected afresh for the new test.
   The stored-detection versions are used only for checks 1 and 2.
2. 16 December 2026, before any new video was scored. All processing runs on Kaggle (face crops on CPU,
   scoring on its GPUs). Groups 1 and 2 (42 checkpoints) are scored first. Group 3 follows only if the
   free hours allow.
3. 17 December 2026, before any new score was opened. Check 1 passed (280 of 280 recipes identical). Check 2
   passed in bfloat16 (three-seed ROC-AUC differences at most 0.00003; lowest rank correlation 0.99989).
   Round 1 scored 26 of the 42 checkpoints within the session limit; round 2 scores the other 16 and first
   repeats one model to confirm that the two sessions agree. The free hours are enough for group 3, so it
   will be scored as well. No ROC-AUC on the new videos is computed until all 42 are complete.
4. 17 December 2026, before any new score was opened. Rule for recommending Stage 2 (more training seeds),
   based on the secondary comparison SwinFusion++ minus topology control, mean ROC-AUC over the four types:
   recommend it only if (a) on at least one training set the difference is at least +0.02, (b) on no training
   set it is -0.02 or lower, (c) the authors can pay for a GPU without hardship, and (d) it can start by
   28 December 2026. Otherwise Stage 2 is not recommended. +0.02 is about the seed-to-seed spread seen so far,
   the smallest gain ten new seeds per model could plausibly confirm.
5. 18 December 2026, after all 42 checkpoints of groups 1 and 2 were scored. Round 2 repeated one model; its
   video scores matched round 1 exactly (largest difference 0.0). The statistics were then run once, as
   written above, with unseen_stats.py; outputs are in results/stage1/. Stage 2 rule: condition (a) is not met
   (largest SwinFusion++ minus topology difference +0.0155, on DFo); Stage 2 is therefore not recommended.
   Group 3 (15 checkpoints) is being scored on Kaggle and will be analysed with the same script.
6. 18 December 2026, after group 3 was scored. All 15 checkpoints of group 3 were completed. The first two
   launches stopped before any video was scored (a configuration file, then a download link, was missing);
   neither the models nor the scoring changed. The session repeated one model of round 1 and its video
   scores matched exactly (largest difference 0.0). The statistics were run once on all 57 checkpoints with
   the same script; outputs are in results/stage1_all/. The results for groups 1 and 2 are identical to
   those in results/stage1/. make_unseen_table.py was written after the results were seen and only formats
   them for the paper. The paper reports every planned comparison on the mean over types, the per-type
   counts, and the ROC-AUC of the capacity control, for which no test was planned.
