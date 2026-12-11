[![DOI](https://img.shields.io/badge/DOI-10.82901%2Fnemar.nm000602-blue)](https://doi.org/10.82901/nemar.nm000602)

# Cortical-limbic circuit dynamics of approach-avoidance conflict in humans: minimally processed data

NEMAR BIDS-iEEG conversion of the minimally processed (cleaned, filtered, bipolar-referenced, epoched) SEEG data in Zenodo record 10.5281/zenodo.22717455 (version 2 of concept 10.5281/zenodo.17726564). This is a derivative (`DatasetType: derivative`): the runs are the authors' processed epochs, not continuous raw recordings. The record is openly released under CC-BY-4.0 ("Creative Commons Attribution 4.0 International").


## Citation and contact

Brooke Staveland. "Cortical-limbic circuit dynamics of approach-avoidance conflict in humans: minimally processed data" (Zenodo, version 2). https://doi.org/10.5281/zenodo.22717455. This deposit is a exact-float32 BIDS conversion of the iEEG epochs and behaviour files of that release.

## Source and licence
- Zenodo: Brooke Staveland, "Cortical-limbic circuit dynamics of approach-avoidance conflict in humans: minimally processed
  data", doi:10.5281/zenodo.22717455 (concept 10.5281/zenodo.17726564). Licence stated by the record: "Creative Commons
  Attribution 4.0 International" (CC-BY-4.0). Record text: "minimally processed (cleaned, filtered, bipolar-referenced, and
  epoched) iEEG data files, the localization of the electrodes, and the behavioral data for the Staveland et al Nature
  Communications paper".

## Included and omitted upstream material

Zenodo version 2 holds two archives: `minimally_processed_ieeg_data.zip` and `for_minimal_upload_behavior.zip`.

- Included, converted: all 22 MNE Epochs `.fif` files found in `minimally_processed_ieeg_data.zip` (one per patient for 20 patients as `acq-bp`, plus the release's extra `_tmp` file of one patient as `acq-bptmp` and its white-matter-referenced file of another patient as `acq-wm`). Every presentation-locked epoch of every file is kept, in release order (5,603 `acq-bp` epochs; summed epoch duration 25.3149 h, 9.5276 h of distinct recording time).
- Included, unchanged: the behaviour CSV files of `for_minimal_upload_behavior.zip`, in `sourcedata/zenodo-22717455-behaviour/`. The release has behaviour files for 24 patient codes; 4 of them have no iEEG file in the release, so they have behaviour files but no `sub-` folder.
- Omitted: macOS metadata entries of the behaviour archive. The electrode localisation files mentioned in the record description are not in either archive, so `*_electrodes.tsv` lists contact names with coordinates `n/a`.
- Not included: continuous raw recordings, which the release does not contain.

## THESE ARE OVERLAPPING EPOCHS, NOT CONTINUOUS RECORDINGS
Each run is one release .fif file: its epochs (around each presentation event) concatenated in release order, so the run is
discontinuous at every epoch boundary (`RecordingType` = epoched). Epochs are long (16-21 s) and consecutive events are only
seconds apart, so neighbouring epochs OVERLAP in time and the same recording time appears in several epochs. Summed epoch
duration (acq-bp): 25.3149 h; recording time actually covered (union of all epoch windows per participant, counted
once): 9.5276 h. Use the second number as the amount of distinct signal.

## Contents
- 20 participants (`sub-<ID>` = release patient code), 22 runs. `acq-bp` = the main release file per patient;
  the release also has `BJH027 ..._tmp_ieeg.fif` (written as `acq-bptmp`) and `SLCH002_wm_clean...fif` (white-matter
  referenced, written as `acq-wm`); both are kept as released and are not counted in the summed epoch time.
- Values: exactly the stored float32 values of the release FIF epochs (every epoch read back and compared byte for byte via
  md5; MNE read-back of the first and last epoch). Units are not stated in the release (`n/a`); filter band from the FIF header.
- `events.tsv`: per epoch an `epoch` row and a `presentation` row at time 0 of the epoch, with the release event sample (in the
  original recording) and code.
- Channels: release labels (bipolar pairs; one `STI` stimulus channel typed TRIG). FIF headers carry no measurement date,
  subject information or experimenter (checked for every file).
- `sourcedata/zenodo-22717455-behaviour/`: the release behaviour CSV files (for_minimal_upload_behavior.zip; macOS metadata
  files dropped). Electrode localisations promised by the record text are not in the downloaded files.
- A separate NEMAR deposit of Starkweather et al. (2026, orbitofrontal cortex in approach-avoidance decisions, same lab)
  holds high-frequency activity (a derived feature) of 6 patients; it is not the same signal as these voltage epochs.

## Review notes (Julien Gadonneix report, Oct 2026)

- In LL14 and LL17 the release's behaviour trial numbering diverges from the epochs: 6 epochs in each have no behaviour row
  (as released).

## Ethics

"All patients provided written informed consent as part of the research protocol approved by each hospital’s Institutional Review Board and by the University of California, Berkeley." (verbatim, Methods of Staveland et al. (2026), Nature Communications, https://doi.org/10.1038/s41467-026-70287-5).

## Licence and ethics status (2026-12-11)

- Licence recorded for this deposit: CC-BY-4.0 (matching the open licence stated by the source record).
- Ethics approvals recorded in dataset_description.json: the verbatim sentence quoted above, from Staveland et al. (2026), Nature Communications, https://doi.org/10.1038/s41467-026-70287-5.

## At a glance

- 20 participant(s); task(s): approachavoid (stored float32 epoch values preserved byte-for-byte).
