% Run 2D-PTM (Britton et al., Mater. Charact. 213, 114017, 2024; code in ../2D-PTM-main, BSD-3) on the 840 synthetic
% benchmark images in samples_bench/ and write one per-atom table per image to results_bench/ (no figures, for speed).
% Same default settings as for the tutorial cases (rmsd threshold 0.05, edges off), no tuning per image.
% Peaks are found exactly as in DispImage (flipud + atom_detect), without its plot, so 2D-PTM's y axis points up.
% Resumable: images whose CSV already exists are skipped, so after a time-out just run it again.
% In MATLAB Online:  unzip the bundles, cd('2D-PTM-runs'), run_2dptm_bench
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', '2D-PTM-main')));
addpath(here, '-begin');                                     % our patched center_template.m / plotValues.m win
out = fullfile(here, 'results_bench'); if ~exist(out, 'dir'), mkdir(out); end
files = dir(fullfile(here, 'samples_bench', '*.png')); [~, order] = sort({files.name}); files = files(order);
sumf = fullfile(out, 'summary_bench.csv'); newsum = ~exist(sumf, 'file');
summ = fopen(sumf, 'a'); if newsum, fprintf(summ, 'image,n_atoms,FCC,BCC,HCP,other,unlabelled_edge,seconds,status\n'); end
tall = tic; ndone = 0;
for k = 1:numel(files)
    [~, name] = fileparts(files(k).name); csv = fullfile(out, [name '_ptm.csv']);
    if exist(csv, 'file'), continue; end
    t0 = tic;
    try
        img = flipud(imread(fullfile(files(k).folder, files(k).name)));
        p2dshift = atom_detect(img, []);
        ptmInfo = identifyAll_parfor(p2dshift);
        writePointsArray(ptmInfo, csv);
        s = ptmInfo.structure;
        fprintf(summ, '%s,%d,%d,%d,%d,%d,%d,%.1f,ok\n', name, numel(s), sum(s==1), sum(s==2), sum(s==3), sum(s==0), sum(isnan(s)), toc(t0));
    catch err
        fprintf(summ, '%s,,,,,,,%.1f,"failed: %s"\n', name, toc(t0), strrep(err.message, '"', ''''));
    end
    close all force; ndone = ndone + 1;
    if mod(ndone, 10) == 0
        left = numel(files) - numel(dir(fullfile(out, '*_ptm.csv')));
        fprintf('%d done this session, %d left, %.1f s per image, about %.0f min to go\n', ndone, left, toc(tall)/ndone, left*toc(tall)/ndone/60);
    end
end
fclose(summ);
fprintf('done: %d tables in %s\n', numel(dir(fullfile(out, '*_ptm.csv'))), out);
