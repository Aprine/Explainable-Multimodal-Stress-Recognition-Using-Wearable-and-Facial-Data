# FYP · UBFC-Phys Feature Extraction

**English** · [简体中文](README.zh-CN.md)

This final-year project repository contains tools for building a UBFC-Phys data manifest, extracting visual and physiological features, checking time alignment, and creating participant-level evaluation splits. See the [development log (Chinese)](CHANGELOG.md) for experiment results and open questions.

After extracting the data you are authorized to use, set the PowerShell variable below to the directory that directly contains folders such as `s51`. Generated manifests and feature tables go into the Git-ignored `output/` directory.

```powershell
$fypDataset = 'C:\path\to\s51_to_s56'
```

## Run the synthetic example

Run this command from the project root in PowerShell. It requires Python 3.12 and uses only the standard library.

```powershell
py -3.12 visual_features.py demo --output output/demo_features.csv
```

The example produces two windows. The first has face detection coverage of `1.0` and status `ok`. The second has coverage of `0.8`, status `low_face_coverage`, and empty feature columns. The output is marked `source=synthetic`. Use a new CSV filename on subsequent runs.

## Process an authorized local video

Run these commands from the project root to install dependencies and download the model.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
New-Item -ItemType Directory -Force models | Out-Null
Invoke-WebRequest 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task' -OutFile 'models/face_landmarker.task'
```

The example uses one UBFC-Phys T1 video. Confirm the dataset usage terms before running it.

```powershell
.\.venv\Scripts\python.exe visual_features.py video --input "$fypDataset/s51/vid_s51_T1.avi" --model 'models/face_landmarker.task' --participant s51 --task T1 --output output/s51_T1_visual.csv
```

The CSV contains window times relative to the first decoded frame, frame counts, face detection coverage, counts of frames with valid geometry and valid frame pairs for motion, quality flags, eye and mouth opening, and motion. `window_end_s` is the planned right boundary. `observed_end_s` estimates the actual end of coverage from decoded frame durations. The time origins of video, blood volume pulse (BVP), and electrodermal activity (EDA) still need to be checked.

Eye and mouth opening are normalized by the corresponding eye and mouth widths. The motion feature uses the two outer eye corners to correct for in-plane translation, rotation, and scaling. It is expressed in interocular distances per second. The calculation skips pairs with missing landmarks or intervals longer than 200 ms. The project uses a provisional 90% face coverage threshold, with decoded frames as the denominator. Short trailing windows are marked `partial_window`, and windows without enough geometry for motion are marked `insufficient_geometry`. The CSV includes summary features, the MediaPipe version, and the model SHA-256. [Google MediaPipe Face Landmarker documentation](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Python)

## Align visual, BVP, and EDA features

After installing the dependencies in `requirements.txt`, run the synthetic example from the project root. It includes a known BVP offset and an EDA window with insufficient coverage.

```powershell
.\.venv\Scripts\python.exe align_features.py demo --output output/demo_aligned_run.csv
```

Use the previously generated `s51/T1` visual CSV to reproduce the integration check on real data.

```powershell
.\.venv\Scripts\python.exe align_features.py ubfc --folder "$fypDataset/s51" --visual output/s51_T1_visual.csv --participant s51 --task T1 --bvp-offset-s 0 --eda-offset-s 0 --alignment provisional --note 'Task files each cover about 180 s. Zero offsets assumed for this integration check. No exported timing marker identified.' --output output/s51_T1_aligned_run.csv
```

Each offset locates the first sample of that signal on the video clock. An offset of `0.5` means the first sample occurs 0.5 seconds after the video starts. Windows include the start and exclude the end. Expected sample counts use rates of 64 Hz for BVP and 4 Hz for EDA. Empty and non-finite values are preserved in place and counted as missing. The single-column files lack per-sample timestamps, so rows removed before export cannot be detected from the files alone.

Each modality has its own quality flag. The BVP prototype requires at least 95% finite samples and uses the longest contiguous segment if it spans at least 80% of the window. It avoids interpolation across gaps. BVP is filtered offline at 0.5–5 Hz, and peak intervals are used to estimate pulse rate, the median pulse interval, and the root mean square of successive differences (RMSSD). The EDA features are the median and interquartile range in the source file's units. Validation of peak detection parameters and extraction of phasic EDA features are future work. [SciPy peak detection documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html)

`fusion_status=candidate` means all three modalities passed the current quality checks and the alignment is provisional or the data are synthetic. Use `--alignment verified` only when documented synchronization evidence supports the offsets. The `eligible` flag indicates eligibility at this stage. Participant-level training and test splits are created separately. The three `s51/T1` files each cover about 180 seconds. No marker that independently establishes their relative start times was found in the files examined, so the zero-offset run serves as an integration check.

## Check timing metadata and BVP peaks

```powershell
.\.venv\Scripts\python.exe check_task_quality.py --folder "$fypDataset/s51" --participant s51 --task T1 --output-dir output/s51_T1_quality_run
```

`timing.json` records the AVI time base, video duration, and signal sample counts. `bvp_peak_checks.csv` compares the default peak prominence factor of 0.20 with 0.15 and 0.25. It also compares per-window detection with filtering and detecting peaks over the full recording, which changes the scope of both filtering and prominence calculation. `bvp_peaks.png` shows the waveform and detected peaks, focusing on segments where the sensitivity settings disagree. For `s51/T1`, all three prominence settings agree in the first two windows. The lower threshold detects one additional peak in the third window. The full-recording check also detects one more peak in each of the second and third windows. With no manual annotations or independent reference for heartbeats, these checks describe algorithm sensitivity.

Sections 2.2 and 2.3 of the original paper describe synchronization during recording with the E4 button and the extraction of the published T1 segment from the middle of the resting task. This project treats the AVI container's zero start time, matching task filenames, and similar recording lengths as evidence of how the files are organized. Confirmation of cross-modal offsets still requires information from the dataset authors, matching event markers, or timestamped trimming logs. [Original UBFC-Phys paper](https://lead.ube.fr/wp-content/uploads/2025/04/Meziati_Sabour_et_al._2023.pdf)

## Build the dataset manifest

```powershell
.\.venv\Scripts\python.exe build_dataset_manifest.py --root $fypDataset --output-dir output/ubfc_manifest
```

Each `--root` points to a directory that directly contains participant folders such as `s51`. Repeat the flag for multiple extracted batches. To import the alignment results from the earlier example, append `--aligned output/s51_T1_aligned_run.csv`.

- `task_manifest.csv` records video headers, signal sample counts and SHA-256 hashes, and the status of questionnaire filenames for each participant and task. The video check reads metadata.
- `window_manifest.csv` records basic coverage and imported quality checks for 60-second windows. The initial screen uses the three-minute task duration and nominal sample indices. Check `feature_source_file`, `alignment_status`, and `fusion_status` together. `structural_pass=True` indicates that the duration declared in the video header and the nominal signal sample counts met the basic screening criteria. An imported `candidate` marks a run using provisional synchronization assumptions.
- `data_issues.csv` records missing files, read failures, duplicates, and other problems. The `s56` questionnaire is flagged separately from the video and physiological signal checks.

## Extract features in batches and create participant-level splits

Use the manifest from the previous section to process `s51–s56`. To reuse an existing visual CSV for `s51/T1`, append `--reuse output/s51_T1_visual.csv` to the `batch_visual.py` command. Use a new output directory when regenerating the feature tables and split plan.

```powershell
$fypManifest = 'output/ubfc_manifest/task_manifest.csv'
$fypBatch = 'output/batch_s51_s56'
.\.venv\Scripts\python.exe batch_visual.py --manifest $fypManifest --root $fypDataset --model models/face_landmarker.task --output-dir "$fypBatch/visual_tasks" --workers 3
foreach ($fypModality in 'visual', 'bvp', 'eda') {
    .\.venv\Scripts\python.exe extract_single_modality.py --manifest $fypManifest --root $fypDataset --modality $fypModality --visual-dir "$fypBatch/visual_tasks" --output "$fypBatch/${fypModality}_features.csv"
}
.\.venv\Scripts\python.exe build_grouped_splits.py --features-dir $fypBatch --output "$fypBatch/grouped_splits.json"
```

Each table covers three 60-second windows per task. Labels encode experimental conditions. Rest (`T1`) has label `0`. Speech (`T2`) and arithmetic (`T3`) have label `1`. Each table uses its own modality's time origin. Verify the cross-modal offsets before joining windows for fusion.

`grouped_splits.json` lists the predictors for each modality, per-participant window counts, and the outer leave-one-participant-out splits. Each included participant must have accepted windows from both classes in every modality and have no unresolved identity flag. The features for `s56` are retained. The duplicate questionnaire has flagged the participant for identity review before inclusion in training or testing. Five-fold grouped inner validation requires at least five training participants per outer fold, so the five eligible participants in the original `s51–s56` batch supported exploratory outer splits only.

## Evaluate random forest baselines

When adding participants from another batch, pass `--root` for each extracted batch to `build_dataset_manifest.py`, `batch_visual.py`, and `extract_single_modality.py`. Regenerate all three feature tables and the split plan before evaluating the expanded cohort.

```powershell
.\.venv\Scripts\python.exe train_random_forest.py --features-dir $fypBatch --split-plan "$fypBatch/grouped_splits.json" --output "$fypBatch/random_forest_baselines.json"
```

The script requires at least six eligible participants. It evaluates visual-only, BVP-only, and EDA-only forests and majority-class references. The outer test set always contains one participant. Each outer fold selects from the eight planned configurations using five grouped inner folds and mean participant-level macro-F1. The JSON includes per-window predictions, participant-level metrics, confusion matrices, coverage, input hashes, and software versions.

### Audit BVP and EDA timing

```powershell
.\.venv\Scripts\python.exe audit_physiology_alignment.py --root $fypDataset --task-manifest $fypManifest --split-plan "$fypBatch/grouped_splits.json" --output "$fypBatch/physiology_alignment_audit.csv"
```

Repeat `--root` for each extracted batch. The audit checks original file hashes and nominal time coverage, looks for timing metadata and records the verification status for each task. Equal durations alone leave the relative start time unresolved.

Once the task offsets have been independently verified, use `--verified-offsets` with a reviewed CSV containing `participant`, `task`, `eda_minus_bvp_start_s`, and `evidence_reference`. A positive offset means EDA starts after BVP. Add `--features-output` to export complete 60-second windows covered by both signals on the BVP timeline. Pass the paired feature CSV to the trainer with `--verified-aligned`. The combined baseline requires accepted windows from both classes for every evaluated participant. The trainer also supports verified exports from `align_features.py` on the video timeline. Use a single reference timeline per evaluation.

## Explain held-out baseline predictions with SHAP

```powershell
.\.venv\Scripts\python.exe explain_random_forest.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypBatch/shap_attributions.json"
```

The script refits the forest for each outer fold with its saved parameters and checks the held-out predictions against the baseline. It computes exact Shapley values for the task-class model score by enumerating the feature subsets and averaging replacements over that fold's training windows. The output includes signed window-level contributions, mean absolute contributions with equal participant weighting, and descriptive within-modality rank stability. This reference method can produce combinations of features that were absent from the original recordings, which matters when features are correlated. [SHAP exact explainer documentation](https://shap.readthedocs.io/en/latest/example_notebooks/api_examples/explainers/Exact.html)

## Retrain after removing individual features

```powershell
.\.venv\Scripts\python.exe run_feature_ablations.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypBatch/feature_ablations.json"
```

For each feature, the script removes that column and repeats the same eight-configuration search inside the original participant splits. Each comparison uses the same held-out windows as its full model. The output includes per-participant Macro-F1 differences and descriptive 95% participant-resampling intervals. Negative differences indicate lower Macro-F1 after removal. This experiment measures the effect of removing individual predictors within each modality.

## Open the desktop replay prototype

```powershell
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --output "$fypBatch/ubfc_replay.html"
```

Open the generated HTML in a browser. It is a self-contained local file. Choose a participant and one input stream, then play, step through, or jump between the recorded windows. The replay displays stored held-out predictions, quality flags, and offline SHAP contributions on each stream's own time axis. Turn on **Simulate missing input** to check that the estimate and explanation are unavailable. **Export session JSON** downloads the selected session and records any simulation. The file is intended for internal use and contains derived participant-level experiment outputs.

### Replay with local model inference

```powershell
$fypReplay = 'output/replay'
.\.venv\Scripts\python.exe export_replay_models.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --output "$fypReplay/ubfc_forest_package.json"
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_model_replay.html"
```

Open the new HTML and look under **Local inference**. The browser applies the corresponding held-out fold model to the recorded feature vector and compares the label and task-class score against the saved Python outputs. The score tolerance is an absolute difference of 1e-9. SHAP contributions still come from the saved offline explanations. The model package specifies the input feature order and units, class order, and training and evaluation groups. Keep the generated HTML and model package within the project. The HTML includes participant-level feature vectors. The package contains 18 evaluation models, each tied to a held-out participant and a single input stream.

### Measure browser performance on a device

```powershell
.\.venv\Scripts\python.exe build_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_device_benchmark.html"
```

Open the standalone HTML as a webpage on the test device. Under **Device benchmark**, enter the phone model and OS, select **Run benchmark**, and keep the page in the foreground. Save the result with **Export benchmark JSON**. To measure startup variability, open a fresh page and export a separate run each time. Use the same launch method and record the browser and power mode if you compare runs.

The startup metrics record browser navigation to the first replay render in JavaScript and the JSON parsing interval. The inference benchmark makes one warm-up pass, then measures three rounds of accepted input windows for each modality. Each sample is the mean per model call over repeated calls for the same window. The median and P95 summarize those sample means. Batches shorter than 8 ms at the repetition limit are recorded and omitted from the percentiles. The inference measurements cover the forest on saved feature vectors. Feature extraction, sensor transport, SHAP computation, and screen rendering are outside that timing interval. The exported benchmark stores timings, browser details, build fingerprints and aggregate agreement checks.

### Save a phone benchmark to the test computer

On a trusted private network, set `$fypHost` to the test computer's LAN IPv4 address and run the server. Open the printed address on the phone while it is on the same network. After the run, **Save to test computer** writes the report directly to the selected directory. The access link expires when the server stops. The standalone HTML still offers JSON download for offline tests.

```powershell
$fypHost = '192.168.1.2' # Replace with this computer's LAN IPv4 address.
.\.venv\Scripts\python.exe serve_device_benchmark.py --host $fypHost --replay "$fypReplay/ubfc_device_benchmark.html" --output-dir "$fypReplay/device_runs"
$fypRuns = (Get-ChildItem "$fypReplay/device_runs" -Filter 'ubfc-device-benchmark-*.json' -File).FullName
.\.venv\Scripts\python.exe summarize_device_benchmark.py --replay "$fypReplay/ubfc_device_benchmark.html" --output "$fypReplay/device_benchmark_summary.md" $fypRuns
```

Run the last two commands after stopping the server, or run them from another terminal while it is active. The summary tool checks the build fingerprints and window coverage and recomputes the reported timing statistics from each run's samples.

### Benchmark BVP and EDA from raw samples

```powershell
.\.venv\Scripts\python.exe build_physiology_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --output "$fypReplay/ubfc_physiology_benchmark.html"
```

Open the generated page and select **Run processing benchmark** for a synthetic run. For a recorded run, use **Local signal files** to select UBFC-Phys CSVs such as `bvp_s51_T1.csv` and `eda_s51_T1.csv` from the test device. The page uses the held-out fold corresponding to each filename and compares its outputs with the saved reference windows. **Export results JSON** saves processing timings, input references and quality-check outcomes. The browser reads the recordings on the test device.

The timed interval covers quality screening, feature extraction and prediction on 60-second buffers that are already in memory. Percentiles summarize the observed batch means of repeated processing calls. Record synthetic and recorded results separately. The same page tests five synthetic quality failures and checks that each suppresses prediction. To open the page on a phone over a trusted private network, use `serve_device_benchmark.py` with `--view-only`, `--host` and the new HTML under `--replay`.

### Benchmark visual processing from a recorded window

Prepare a 60-second window from authorized UBFC-Phys video. The preparation step keeps the source frame cadence, encodes each frame as JPEG, and runs the Python detector on those same JPEGs. The resulting `.ubfcframes` file contains face images. Keep it in the project's approved storage and transfer it to a test handset only through an approved method.

```powershell
$fypVisionRuntime = 'output/vision_runtime'
$fypVisionSite = "$fypReplay/visual_benchmark_site"
New-Item -ItemType Directory -Force -Path $fypVisionRuntime | Out-Null
npm pack '@mediapipe/tasks-vision@1.2.3' --pack-destination $fypVisionRuntime
.\.venv\Scripts\python.exe prepare_visual_window.py --video "$fypDataset/s51/vid_s51_T1.avi" --model models/face_landmarker.task --output "$fypReplay/visual_inputs/s51_T1_000.ubfcframes"
.\.venv\Scripts\python.exe build_visual_replay.py --features-dir $fypBatch --baseline "$fypBatch/random_forest_baselines.json" --shap "$fypBatch/shap_attributions.json" --model-package "$fypReplay/ubfc_forest_package.json" --landmarker models/face_landmarker.task --runtime "$fypVisionRuntime/mediapipe-tasks-vision-1.2.3.tgz" --output-dir $fypVisionSite
.\.venv\Scripts\python.exe serve_device_benchmark.py --host 127.0.0.1 --port 8771 --view-only --replay "$fypVisionSite/index.html" --asset-dir "$fypVisionSite/assets"
```

Open the printed URL and select the prepared file on the test device. For a phone on the same trusted private network, set `--host` to the computer's LAN IPv4 address. The page reads the selected frame bundle locally. It exports the whole-window processing interval, per-frame decode and landmark timings, and comparison against the same-frame Python reference. AVI conversion and detector loading are separate from the whole-window interval. The export also compares the features with the original AVI baseline. [MediaPipe Face Landmarker for Web](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker?tab=Web)
