from datetime import datetime, timedelta
import glob
import os
import time
import struct
import source.log as log
import csv
import sys
import math
import pandas as pd
from pathlib import Path
from ultralytics import YOLO
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from source.misc import read_clean_wav, get_dirs_wav
from source.predict import recording_to_predict
from source.postprocess import overlap_tidy

""" Make path to model executable-safe """
def resource_path(rel):
    base = Path(sys._MEIPASS) if hasattr(sys, "_MEIPASS") else Path(__file__).parent
    return base / rel


""" Keep only folders whose name contains (one of) the filter string(s). Case-insensitive. """
def filter_dirs(dir_list, folder_filter):
    if not folder_filter: return dir_list
    if isinstance(folder_filter, str): folder_filter = [folder_filter]

    patterns = [p.strip().lower() for p in folder_filter if p and p.strip()]
    if not patterns: return dir_list

    # Matches on the folder name itself. To match anywhere in the path, replace basename(...) by d
    return [d for d in dir_list if any(p in os.path.basename(os.path.normpath(d)).lower() for p in patterns)]


""" Read sample rate from the wav header only (a few hundred bytes), without loading the audio. Returns None if unreadable. """
def wav_samplerate(path):
    try:
        with open(path, "rb") as f:
            riff, _, wave_id = struct.unpack("<4sI4s", f.read(12))
            if riff not in (b"RIFF", b"RF64") or wave_id != b"WAVE":
                return None
            while True:
                header = f.read(8)
                if len(header) < 8:
                    return None
                chunk_id, chunk_size = struct.unpack("<4sI", header)
                if chunk_id == b"fmt ":
                    _, _, samplerate = struct.unpack("<HHI", f.read(8))
                    return samplerate
                f.seek(chunk_size + (chunk_size & 1), 1) # Chunks are word-aligned
    except (OSError, struct.error):
        return None


""" Drop wav files with a sample rate too low to contain ultrasound (e.g. AudioMoth bird recordings).
Header reads are I/O-bound, so threads are used. Files with unreadable headers are kept so they are handled as before. """
def filter_ultrasonic(file_paths, min_samplerate, n_threads=16):
    if not min_samplerate or not file_paths: return file_paths, 0

    with ThreadPoolExecutor(max_workers=n_threads) as executor:
        samplerates = list(executor.map(wav_samplerate, file_paths))

    keep = [f for f, sr in zip(file_paths, samplerates) if sr is None or sr >= min_samplerate]
    return keep, len(file_paths) - len(keep)


""" Mark directory as done in log file """
def mark_dir_done(log_path, dir):
    if log_path is False: return
    log_path_csv = os.path.join(log_path, "log.csv")
    log_file = pd.read_csv(log_path_csv)
    log_file["done"] = log_file["done"].astype("object") # Ensure column is string-compatible
    log_file.loc[log_file["dir"] == dir, "done"] = "yes"
    log_file.to_csv(log_path_csv, index=False)


""" Main function to process all wav files """
def main(
    dir_list, # Single path or list of paths
    log_path, # False or name of dir where to store/find log file
    msg_queue=None, # needed for app
    cancel_event=None, # needed for app
    model_path=r"model\0016_best.pt", # Location of YOLOv8 model, only change when you moved the model or want to use another one
    files_per_batch=5_000, # Number of recordings checked before writing to output file
    output_name=False, # False or name of output name. Output name will be supplemented with the recording file index of which the output is stored in that specific file
    recursive=True, # True (if all folders should be checked recursively for wav files) or False (if only wav files in the folder paths as assigned in 'dir_list' should be analysed)
    proc=8, # Number of processors to use to speed up analysis
    overlap=0.3, # 0 when not using sliding window approach. 0.1-0.9 when using sliding window, where 0.1 if the proportion overlap between subsequent spectrograms analysed.
    folder_filter=None, # None, a string, or list of strings. Only folders whose name contains (one of) these strings are analysed. Case-insensitive.
    min_samplerate=96_000, # None/0 to analyse all wav files. Otherwise wav files with a lower sample rate (Hz) are skipped (Nyquist = sample rate / 2)
    app=False # needed for app
    ):

    """ Preliminaries (find directories with recordings, set parameters, etc) """
    model_path_fix = resource_path(model_path)
    model = YOLO(model_path_fix)

    if recursive: dir_list = get_dirs_wav(head_dir_list=dir_list)
    elif isinstance(dir_list, str): dir_list = [dir_list]
    dir_list.sort()

    dir_list = filter_dirs(dir_list, folder_filter) # Filter before logging, so the log only contains folders that will be analysed

    dir_list_check = log.logging(path=log_path, dirs=dir_list) # Handles all logging functionality when path is not False

    if len(dir_list_check) == 0:
        msg = "No folders with wav-files found" + (" matching the folder filter" if folder_filter else "")
        print(msg)
        if app: msg_queue.put(("update", msg))
        return

    print(f"Starting analysis using {proc} logical processors. Total dirs: {len(dir_list_check)}")
    if app: msg_queue.put(("update", f"Starting analysis of {len(dir_list_check)} folders using {proc} logical processors"))


    """ Analyse recordings per directory """
    recording_to_predict_with_model = partial(recording_to_predict, model=model, output_size=1, overlap=overlap, colour_scale="jet", write_plot=False, cancel_event=cancel_event)

    count_dir = 1
    for dir in dir_list_check:
        if cancel_event and cancel_event.is_set(): return

        start_time_dir = datetime.now()

        if app:
            msg_queue.put(("update", f"Analysing... Working on folder {count_dir} of {len(dir_list_check)} using {proc} logical processors"))
            msg_queue.put(("current_folder", f"Current folder: {dir}"))
            msg_queue.put(("progress", ""))

            count_dir += 1

        file_paths = glob.glob(os.path.join(dir, "*.[Ww][Aa][Vv]"))

        if len(file_paths) == 0:
            print("No wav-files found")
            if app: msg_queue.put(("progress", f"No wav-files found"))
            time.sleep(5)
            continue

        """ Skip non-ultrasonic recordings (header check only, before any multiprocessing is started) """
        if app: msg_queue.put(("progress", f"Checking sample rates of {len(file_paths)} wav-files..."))
        file_paths, n_skipped = filter_ultrasonic(file_paths, min_samplerate)

        if n_skipped:
            msg_skip = f"Skipped {n_skipped} wav-files with sample rate < {min_samplerate/1000:g} kHz in {dir}"
            print(msg_skip)
            if app: msg_queue.put(("log", f"{msg_skip}\n"))

        if len(file_paths) == 0:
            print("No ultrasonic wav-files found")
            if app: msg_queue.put(("progress", "No ultrasonic wav-files found"))
            mark_dir_done(log_path, dir)
            continue

        total_files = len(file_paths)

        print("---------")

        print(f"Analysing {total_files} wav-files in {dir}.")

        """ Analyse in multiple batches when too many wav-files in dir """
        rounds = math.ceil(total_files / files_per_batch)
        start_idx = 0

        for i in range(0, rounds):
            csv_data_total = []

            stop_idx = min((start_idx + files_per_batch), total_files)
            index_file_paths = file_paths[start_idx:stop_idx]
            index_file_paths_len = len(index_file_paths)

            print_batch_message = f"\tAnalysing files {start_idx+1} - {stop_idx}... "
            sys.stdout.write(print_batch_message)
            sys.stdout.flush()
            if app: msg_queue.put(("progress", f"Analysing files {start_idx+1} - {stop_idx}... "))

            """ Using multiprocessing to process files in parallel """
            with ProcessPoolExecutor(max_workers=proc) as executor:
                results = executor.map(recording_to_predict_with_model, index_file_paths)

                # Track progress
                start_time = datetime.now()
                for counter, result in enumerate(results, start=1):

                    if cancel_event and cancel_event.is_set(): return

                    if result: csv_data_total.extend(result)

                    if counter % 10 == 0 or counter == index_file_paths_len:
                        elapsed_time = (datetime.now() - start_time).total_seconds()
                        time_per_file = elapsed_time / counter
                        remaining_files = index_file_paths_len - counter
                        estimated_time_left = time_per_file * remaining_files

                        if app:
                            msg_queue.put(("progress", f"Analysing files {start_idx+1} - {stop_idx}... : Processed {counter}/{index_file_paths_len} files... ETA: {str(timedelta(seconds=int(estimated_time_left)))}"))
                        else:
                            sys.stdout.write(f"\r{print_batch_message} Processed {counter}/{index_file_paths_len} files... Estimated time left: {str(timedelta(seconds=int(estimated_time_left)))} ")
                            sys.stdout.flush()

            """ Predictions to csv file """
            if not output_name:
                output_name_new = f"output_{start_idx+1}-{stop_idx}.csv"
            else:
                output_name_new = output_name + f"_{start_idx+1}-{stop_idx}.csv"

            output_name_path = os.path.join(dir, output_name_new)

            if csv_data_total:
                df_total_tidy = overlap_tidy(pd.DataFrame(csv_data_total), threshold=5)
            else: # No detections in this batch: write an empty csv with header only
                df_total_tidy = pd.DataFrame(columns=["filename", "filepath", "category", "confidence", "start_time_ms", "end_time_ms", "freq_min", "freq_max"])

            df_total_tidy.to_csv(output_name_path, index=False, encoding='utf-8')

            time_batch = datetime.now() - start_time
            formatted_time = str(timedelta(seconds=int(time_batch.total_seconds())))
            sys.stdout.write(f"\r{print_batch_message} Finished in {formatted_time}. Output stored in {output_name_new}\n")
            sys.stdout.flush()

            if app: msg_queue.put(("progress", f"{print_batch_message} Finished in {formatted_time}. Output stored in {output_name_new}"))

            start_idx += files_per_batch


        """ Log results and print to console/app """
        timestamp = datetime.now().strftime("[%Y-%m-%d %H:%M:%S]")
        dir_duration = str(timedelta(seconds=int((datetime.now() - start_time_dir).total_seconds())))
        if app: msg_queue.put(("log", f"{timestamp} Finished in {dir_duration}. Output stored in {os.path.join(dir, output_name_new)}\n"))

        # Update log file
        mark_dir_done(log_path, dir)

    if app:
        msg_end = "\nAll folders are analysed. See you next time!"
        msg_queue.put(("update", "Done!"))
        msg_queue.put(("current_folder", ""))
        msg_queue.put(("progress", ""))

        msg_queue.put(("log", msg_end))


if __name__ == "__main__":

    head_dir = r"e:\buzz"

    main(
        dir_list=head_dir, # Single path or list of paths
        log_path=head_dir, # False or path where to store/find log file
        files_per_batch=10_000, # Number of recordings checked before writing to output file
        overlap=0.3, # 0 when not using sliding window approach. 0.1-0.9 when using sliding window, where 0.1 if the proportion overlap between subsequent spectrograms analysed.
        recursive=True,
        proc=8,
        folder_filter=None, # e.g. "Chan08" or ["Chan08", "Chan09"]
        min_samplerate=96_000 # None to analyse all wav files
        )