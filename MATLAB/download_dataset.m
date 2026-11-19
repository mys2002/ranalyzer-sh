%% download_dataset.m — Download RANalyzer processed dataset from GitHub
% Downloads processed-dataset.csv from the wineslab/RANalyzer-Dataset
% repository on GitHub and saves it to the data/ subfolder.
%
% Usage:
%   download_dataset
%
% Author: M. Youssef
% Date: 2026

function download_dataset()
%DOWNLOAD_DATASET Download the RANalyzer processed dataset from GitHub.
%   Downloads processed-dataset.csv to the data/ subfolder. If the file
%   already exists, the user is prompted before overwriting.

    fprintf('=== RANalyzer Dataset Downloader ===\n');

    % --- Configuration ---
    url = 'https://raw.githubusercontent.com/wineslab/RANalyzer-Dataset/main/processed-dataset.csv';
    dataDir = fullfile(fileparts(mfilename('fullpath')), 'data');
    outputFile = fullfile(dataDir, 'processed-dataset.csv');

    % --- Create data directory if needed ---
    if ~exist(dataDir, 'dir')
        mkdir(dataDir);
        fprintf('[INFO] Created data directory: %s\n', dataDir);
    end

    % --- Check if file already exists ---
    if exist(outputFile, 'file')
        fprintf('[WARN] File already exists: %s\n', outputFile);
        reply = input('Overwrite? (y/n): ', 's');
        if ~strcmpi(reply, 'y')
            fprintf('[INFO] Download cancelled.\n');
            return;
        end
    end

    % --- Download ---
    fprintf('[INFO] Downloading from:\n       %s\n', url);
    try
        websave(outputFile, url);
        fileInfo = dir(outputFile);
        fprintf('[OK]   Downloaded successfully (%.2f MB)\n', fileInfo.bytes / 1e6);
        fprintf('       Saved to: %s\n', outputFile);
    catch ME
        fprintf('[ERROR] Download failed: %s\n', ME.message);
        fprintf('[TIP]   If behind a proxy, configure MATLAB web preferences.\n');
        fprintf('[TIP]   Alternatively, download manually from:\n');
        fprintf('        %s\n', url);
        fprintf('        and place in: %s\n', dataDir);
    end
end
