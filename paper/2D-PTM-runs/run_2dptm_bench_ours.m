% Labeling-only test: 2D-PTM's template matching (identifyAll_parfor, default settings) on the columns found by
% TEM-AtomTrace (pos_bench/<name>_pos.csv, already in 2D-PTM's flipped coordinates), so that 2D-PTM's own peak finder
% is not used. Writes results_bench_ours/<name>_ptm.csv and summary_bench_ours.csv. Resumable.
% In MATLAB Online:  cd('/MATLAB Drive/2D-PTM-runs'); run_2dptm_bench_ours
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', '2D-PTM-main')));
addpath(here, '-begin');
out = fullfile(here, 'results_bench_ours'); if ~exist(out, 'dir'), mkdir(out); end
files = dir(fullfile(here, 'pos_bench', '*_pos.csv')); [~, order] = sort({files.name}); files = files(order);
sumf = fullfile(out, 'summary_bench_ours.csv'); newsum = ~exist(sumf, 'file');
summ = fopen(sumf, 'a'); if newsum, fprintf(summ, 'image,n_atoms,FCC,BCC,HCP,other,unlabelled_edge,seconds,status\n'); end
tall = tic; ndone = 0;
for k = 1:numel(files)
    name = strrep(files(k).name, '_pos.csv', ''); csv = fullfile(out, [name '_ptm.csv']);
    if exist(csv, 'file'), continue; end
    t0 = tic;
    try
        p2dshift = readmatrix(fullfile(files(k).folder, files(k).name));
        ptmInfo = identifyAll_parfor(p2dshift);
        writePointsArray(ptmInfo, csv);
        s = ptmInfo.structure;
        fprintf(summ, '%s,%d,%d,%d,%d,%d,%d,%.1f,ok\n', name, numel(s), sum(s==1), sum(s==2), sum(s==3), sum(s==0), sum(isnan(s)), toc(t0));
    catch err
        fprintf(summ, '%s,,,,,,,%.1f,"failed: %s"\n', name, toc(t0), strrep(err.message, '"', ''''));
    end
    close all force; ndone = ndone + 1;
    if mod(ndone, 50) == 0
        left = numel(files) - numel(dir(fullfile(out, '*_ptm.csv')));
        fprintf('%d done this session, %d left, %.1f s per image\n', ndone, left, toc(tall)/ndone);
    end
end
fclose(summ);
fprintf('done: %d tables in %s\n', numel(dir(fullfile(out, '*_ptm.csv'))), out);
