%RUN_CLAIMS_PLOTS Load repository claims data and open the core diagnostic figures.

plotsDir = fileparts(mfilename("fullpath"));
repoRoot = fileparts(plotsDir);
addpath(genpath(plotsDir));

dfRaw = readtable(fullfile(repoRoot, "data", "df_raw.csv"), ...
    "VariableNamingRule", "preserve");
dfClaims = readtable(fullfile(repoRoot, "data", "df_claims.csv"), ...
    "VariableNamingRule", "preserve");
markovCfg = jsondecode(fileread(fullfile(repoRoot, "config", "markov_and_mlr.json")));
pricingCfg = jsondecode(fileread(fullfile(repoRoot, "config", "pricing_assumptions.json")));

plot_cohort_overview(dfRaw);
%plot_claims_diagnostics(dfClaims, string(markovCfg.state_order));
%plot_hurdle_negbinom_dashboard(dfClaims, markovCfg, pricingCfg);

