% Run 2D-PTM (Britton et al., Mater. Charact. 213, 114017, 2024; code in ../2D-PTM-main, BSD-3) on every image in
% a sample folder and save, per image, the structure / angle / rmsd / centrosymmetry maps (PNG) and the per-atom table
% (CSV), plus a summary CSV with the structure counts and run time per image.
% Open this folder in MATLAB (desktop or MATLAB Online) and type:   run_2dptm
%   default sample folder 'samples' -> 'results';  sampdir = 'samples_cases'; run_2dptm  -> 'results_cases'
% Needs the Image Processing, Signal Processing and Statistics toolboxes (Parallel Computing is optional: without it
% parfor runs as a normal loop). export_fig is not needed.
% Note: 2D-PTM flips the image upside down (flipud) before finding atoms, so its y axis points up.
% Default settings throughout (rmsd threshold 0.05, edges off): no tuning per image.
here = fileparts(mfilename('fullpath'));
addpath(genpath(fullfile(here, '..', '2D-PTM-main')));
addpath(here, '-begin');                                     % our two patched copies win over the originals
if ~exist('sampdir', 'var'), sampdir = 'samples'; end
if strcmp(sampdir, 'samples'), outname = 'results'; else, outname = strrep(sampdir, 'samples', 'results'); end
out = fullfile(here, outname); if ~exist(out, 'dir'), mkdir(out); end
files = [dir(fullfile(here, sampdir, '*.png')); dir(fullfile(here, sampdir, '*.tif')); dir(fullfile(here, sampdir, '*.jpg'))];
[~, order] = sort({files.name}); files = files(order);
summ = fopen(fullfile(out, 'summary_2dptm.csv'), 'w');
fprintf(summ, 'image,n_atoms,FCC,BCC,HCP,other,unlabelled_edge,seconds,status\n');
for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name); [~, name] = fileparts(f);
    fprintf('== %d/%d %s\n', k, numel(files), name); t0 = tic;
    try
        p2dshift = DispImage(f);                              % atom peaks (also plots them on the image)
        fh = findobj(0, 'Type', 'figure', '-not', 'Tag', 'imcontrast');   % DispImage also opens an imcontrast tool window
        savefig_png(fh(1), fullfile(out, [name '_peaks.png'])); close all force;
        ptmInfo = identifyAll_parfor(p2dshift);               % default rmsd threshold 0.05, edges off
        for what = ["structure", "angle", "rmsd", "centrosymmetry"]
            if what == "structure", plotValues(ptmInfo, char(what), [], [], [], 'on'); else, plotValues(ptmInfo, char(what)); end
            savefig_png(gcf, fullfile(out, sprintf('%s_%s.png', name, what)));
        end
        writePointsArray(ptmInfo, fullfile(out, [name '_ptm.csv']));
        s = ptmInfo.structure;
        fprintf('   %d atoms: FCC %d, BCC %d, HCP %d, other %d (%.0f s)\n', numel(s), sum(s==1), sum(s==2), sum(s==3), sum(s==0), toc(t0));
        close all force;
        fprintf(summ, '%s,%d,%d,%d,%d,%d,%d,%.1f,ok\n', name, numel(s), sum(s==1), sum(s==2), sum(s==3), sum(s==0), sum(isnan(s)), toc(t0));
    catch err
        fprintf('   FAILED: %s\n', err.message); close all;
        fprintf(summ, '%s,,,,,,,%.1f,"failed: %s"\n', name, toc(t0), strrep(err.message, '"', ''''));
    end
end
fclose(summ);
fprintf('done: results in %s\n', out);

function savefig_png(fig, fn)
% exportgraphics works for docked MATLAB Online figures (saveas wrote 0-byte PNGs there on 2026-10-30)
try, exportgraphics(fig, fn, 'Resolution', 150); catch, saveas(fig, fn); end
close(fig);
end
