function fig = plot_hurdle_negbinom_dashboard(dfClaims, markovCfg, pricingCfg)
required = ["Annual_Inpatient_Claim_PHP", "Annual_Pharmacy_Claim_PHP", ...
    "Annual_Outpatient_Claim_PHP", "Annual_Gross_Claim_PHP", ...
    "Initial_State_S0", "Sim_Total_Claims_12m"];
requireColumns(dfClaims, required);

stateOrder = string(markovCfg.state_order);
cap = double(markovCfg.weibull_diagnostics.annual_stoploss_cap_php);
tierOrder = string(pricingCfg.plan_tier_order);
avRules = pricingCfg.plan_tier_av_rules;
defaultAv = double(pricingCfg.default_av);
weibullCfg = markovCfg.weibull_diagnostics;

fig = gobjects(3, 1);

channelNames = ["Annual_Inpatient_Claim_PHP", "Annual_Pharmacy_Claim_PHP", ...
    "Annual_Outpatient_Claim_PHP"];
channelLabels = ["Inpatient", "Pharmacy", "Outpatient"];
nChannels = numel(channelNames);
y = 1:nChannels;
medianClaims = nan(1, nChannels);
upperQuartileClaims = nan(1, nChannels);
p90Claims = nan(1, nChannels);
meanClaims = nan(1, nChannels);

for i = 1:nChannels
    values = double(dfClaims.(channelNames(i)));
    positive = values(values > 0);
    [scale, shape] = fitCensoredWeibull(positive, cap, weibullCfg);
    medianClaims(i) = scale * (-log(1 - 0.50))^(1 / shape);
    upperQuartileClaims(i) = scale * (-log(1 - 0.75))^(1 / shape);
    p90Claims(i) = scale * (-log(1 - 0.90))^(1 / shape);
    meanClaims(i) = mean(positive);
end

medianPct = 100 * medianClaims ./ p90Claims;
upperQuartilePct = 100 * upperQuartileClaims ./ p90Claims;
meanPct = 100 * meanClaims ./ p90Claims;

fig(1) = figure("Name", "Channel Severity Utilization", ...
    "Color", "w", "Position", [100, 100, 1000, 480]);
ax = axes(fig(1), "Color", [0.973 0.980 0.988]);
hold(ax, "on");

bar90 = barh(ax, y, repmat(100, 1, nChannels), 0.54, ...
    "FaceColor", [0.886 0.910 0.941], "EdgeColor", "none", ...
    "DisplayName", "90th Percentile");
bar75 = barh(ax, y, upperQuartilePct, 0.54, ...
    "FaceColor", [0.576 0.773 0.992], "EdgeColor", "none", ...
    "DisplayName", "75th Percentile");
bar50 = barh(ax, y, medianPct, 0.54, ...
    "FaceColor", [0.231 0.510 0.965], "EdgeColor", "none", ...
    "DisplayName", "50th Percentile (Weibull Median)");
barMean = barh(ax, y, meanPct, 0.22, ...
    "FaceColor", [0.059 0.090 0.165], "EdgeColor", "none", ...
    "DisplayName", "Average Claim Amount (Mean)");

for i = 1:nChannels
    text(ax, medianPct(i), y(i) + 0.35, sprintf("PHP %.0f", medianClaims(i)), ...
        "HorizontalAlignment", "center", "FontWeight", "bold", ...
        "FontSize", 8.5, "Color", [0.114 0.306 0.847]);
    text(ax, 101.5, y(i), sprintf("90th Percentile:\nPHP %.0f", p90Claims(i)), ...
        "VerticalAlignment", "middle", "FontWeight", "bold", ...
        "FontSize", 8.5, "Color", [0.278 0.333 0.412]);
    text(ax, meanPct(i) - 9.7, y(i), sprintf("PHP %.0f", meanClaims(i)), ...
        "VerticalAlignment", "middle", "FontWeight", "bold", ...
        "FontSize", 8.5, "Color", "w");
    text(ax, upperQuartilePct(i), y(i) + 0.35, ...
        sprintf("PHP %.0f", upperQuartileClaims(i)), ...
        "HorizontalAlignment", "center", "FontWeight", "bold", ...
        "FontSize", 8.5, "Color", [0.012 0.412 0.631]);
end

yticks(ax, y);
yticklabels(ax, channelLabels);
xlim(ax, [0, max(120, 1.1 * max([100, meanPct], [], "omitnan"))]);
xticks(ax, [0 25 50 75 100]);
xticklabels(ax, ["0%", "25%", "50%", "75%", "100%"]);
title(ax, "Benefit Utilization Distribution", ...
    "FontSize", 13, "FontWeight", "bold");
subtitle(ax, "Average Claim Amount vs. Total Spend", "FontSize", 9.2);
legend(ax, [bar90, bar75, bar50, barMean], "Location", "southoutside", ...
    "NumColumns", 2, "Box", "off", "FontSize", 9);
grid(ax, "on");
ax.GridLineStyle = "--";
ax.GridAlpha = 0.4;
ax.Box = "off";
apply_plot_style(ax);

fig(2) = figure("Name", "AV-Adjusted Weibull Exceedance", "Color", "w");
ax = axes(fig(2));
apply_plot_style(ax);
ax.Color = [0.973 0.980 0.988];
hold(ax, "on");

gross = double(dfClaims.Annual_Gross_Claim_PHP);
nStudents = height(dfClaims);
tierColors = [0.231 0.510 0.965; 0.063 0.725 0.506; 0.545 0.361 0.965];
avValues = arrayfun(@(tier) planAV(tier, avRules, defaultAv), tierOrder);
xMax = max(cap * max([1; avValues(:)]));
x = linspace(0, xMax, 800);

patch(ax, [0 50000 50000 0], [0 0 100 100], [0.863 0.988 0.906], ...
    "FaceAlpha", 0.28, "EdgeColor", "none", "HandleVisibility", "off");
patch(ax, [50000 150000 150000 50000], [0 0 100 100], [0.996 0.953 0.780], ...
    "FaceAlpha", 0.28, "EdgeColor", "none", "HandleVisibility", "off");
patch(ax, [150000 xMax xMax 150000], [0 0 100 100], [0.996 0.886 0.886], ...
    "FaceAlpha", 0.28, "EdgeColor", "none", "HandleVisibility", "off");

text(ax, 25000, 96, "Routine Care Zone", "HorizontalAlignment", "center", ...
    "FontSize", 8.5, "FontWeight", "bold", "Color", [0.020 0.588 0.412]);
text(ax, 100000, 96, "Moderate Hospitalization", "HorizontalAlignment", "center", ...
    "FontSize", 8.5, "FontWeight", "bold", "Color", [0.706 0.325 0.035]);
text(ax, min(325000, 0.75*xMax), 96, "Severe Inpatient Zone", ...
    "HorizontalAlignment", "center", "FontSize", 8.5, ...
    "FontWeight", "bold", "Color", [0.725 0.110 0.110]);

curveHandles = gobjects(1, numel(tierOrder));
legendEntries = strings(1, numel(tierOrder));
for i = 1:numel(tierOrder)
    av = avValues(i);
    effCap = cap * av;
    covered = gross * av;
    positive = covered(covered > 0);
    pClaim = numel(positive) / nStudents;
    [scale, shape] = fitCensoredWeibull(positive, effCap, weibullCfg);

    exceedance = 100 * pClaim .* exp(-(x / scale).^shape);
    exceedance(x >= effCap) = 0;
    curveHandles(i) = plot(ax, x, exceedance, "LineWidth", 1.8, ...
        "Color", tierColors(i, :));

    xline(ax, effCap, "--", "Color", tierColors(i, :), ...
        "LineWidth", 1.4, "HandleVisibility", "off");
    text(ax, effCap, max(5, 68 - 8*i), ...
        sprintf("%s Cap\nPHP %.0f", tierOrder(i), effCap), ...
        "HorizontalAlignment", "right", "FontSize", 8, ...
        "FontWeight", "bold", "Color", tierColors(i, :), ...
        "BackgroundColor", "w", "EdgeColor", tierColors(i, :), "Margin", 2.5);

    medianPositive = scale * (-log(1 - 0.50))^(1 / shape);
    if pClaim > 0.10
        p90 = scale * (-log(1 - (0.90 - (1 - pClaim)) / pClaim))^(1 / shape);
    else
        p90 = 0;
    end
    legendEntries(i) = sprintf("%s (AV %.0f%%) — Median: %.0f | 90th %%tile: %.0f", ...
        tierOrder(i), 100 * av, medianPositive, p90);
end

yline(ax, 10, ":", "Color", [0.392 0.455 0.545], ...
    "LineWidth", 1.2, "HandleVisibility", "off");
text(ax, xMax, 12.2, "10% Tail Risk (90th Percentile)", ...
    "HorizontalAlignment", "right", "FontSize", 8.2, ...
    "FontWeight", "bold", "Color", [0.278 0.333 0.412]);
yline(ax, 5, ":", "Color", [0.392 0.455 0.545], ...
    "LineWidth", 1.2, "HandleVisibility", "off");
text(ax, xMax, 2.5, "5% Catastrophic Risk (95th Percentile)", ...
    "HorizontalAlignment", "right", "FontSize", 8.2, ...
    "FontWeight", "bold", "Color", [0.278 0.333 0.412]);

xlim(ax, [0 xMax]);
ylim(ax, [0 102]);
xlabel(ax, "Covered Claim (PHP)", "FontWeight", "bold");
ylabel(ax, "P(Bill > x) (%)", "FontWeight", "bold");
title(ax, "Annual Claim Risk by Plan Tier", "FontSize", 13, "FontWeight", "bold");
subtitle(ax, "AV-adjusted hurdle-Weibull exceedance probability");
legend(ax, curveHandles, legendEntries, "Location", "southoutside", ...
    "NumColumns", 1, "Box", "on", "Color", "w", "FontSize", 8.8);
grid(ax, "on");
ax.GridLineStyle = "--";
ax.GridColor = [0.75 0.75 0.75];
ax.GridAlpha = 0.6;
ax.Layer = "top";
apply_plot_style(ax);

% chart 3 - negative binomial pmf
fig(3) = figure("Name", "Negative Binomial Claim Frequency", ...
    "Color", "w", "Position", [180, 180, 1000, 520]);
ax = axes(fig(3), "Color", [0.973 0.980 0.988]);
hold(ax, "on");

states = string(dfClaims.Initial_State_S0);
claimCounts = double(dfClaims.Sim_Total_Claims_12m);
k = 0:12;
legendEntries = strings(1, numel(stateOrder));

for i = 1:numel(stateOrder)
    counts = claimCounts(states == stateOrder(i));
    if isempty(counts)
        error("plot_hurdle_negbinom_dashboard:EmptyState", ...
            "No claim-frequency observations for state %s.", stateOrder(i));
    end
    if any(counts < 0 | counts ~= floor(counts))
        error("plot_hurdle_negbinom_dashboard:InvalidCounts", ...
            "Sim_Total_Claims_12m must contain nonnegative integer counts.");
    end

    [r, p] = fitNegativeBinomial(counts);
    mu = mean(counts);
    pmfPct = 100 * negativeBinomialPmf(k, r, p);
    color = ax.ColorOrder(mod(i - 1, size(ax.ColorOrder, 1)) + 1, :);

    plot(ax, k, pmfPct, "-o", "LineWidth", 2, "MarkerSize", 4, ...
        "Color", color, "MarkerFaceColor", color);
    legendEntries(i) = sprintf("%s (Mean: %.1f claims | 0-claim chance: %.1f%%)", ...
        stateOrder(i), mu, pmfPct(1));
end

xticks(ax, k);
xticklabels(ax, [string(0:11), "12+"]);
xlabel(ax, "Number of Claims Filed in 12 Months", ...
    "FontWeight", "bold", "FontSize", 10.5);
ylabel(ax, "Probability of Exact Claim Count (%)", ...
    "FontWeight", "bold", "FontSize", 10.5);
title(ax, "Annual Claim Count Distribution", "FontSize", 13, ...
    "FontWeight", "bold");
subtitle(ax, "Negative Binomial Frequency Model", "FontSize", 9.5);
legend(ax, legendEntries, "Location", "northeast", "Box", "on", ...
    "Color", "w", "FontSize", 9);
grid(ax, "on");
ax.GridLineStyle = "--";
ax.GridAlpha = 0.4;
ax.Box = "off";
apply_plot_style(ax);
exportgraphics(fig(3), "negative_binomial.png", "Resolution", 150);
end

function [scale, shape] = fitCensoredWeibull(values, capValue, weibullCfg)
if isempty(values)
    error("plot_hurdle_negbinom_dashboard:NoPositiveClaims", ...
        "Cannot fit Weibull severity without positive claims.");
end
isCensored = double(values >= capValue);
observed = min(values, capValue);
logKBounds = double(weibullCfg.log_k_bounds);
logLambdaBounds = double(weibullCfg.log_lam_bounds);
logUncensored = log(observed(isCensored == 0));
if isempty(logUncensored)
   logShape0 = 0;
   logScale0 = log(mean(observed));
else
   logShape0 = log(pi / (sqrt(6) * max(std(logUncensored), 0.05)));
   shape0 = exp(min(max(logShape0, logKBounds(1)), logKBounds(2)));
   logScale0 = mean(logUncensored) + 0.5772156649 / shape0;
end
start = [min(max(logShape0, logKBounds(1) + 1e-5), logKBounds(2) - 1e-5), ...
   min(max(logScale0, logLambdaBounds(1) + 1e-5), logLambdaBounds(2) - 1e-5)];
options = optimset("Display", "off", "MaxIter", 4000, "MaxFunEvals", 8000, ...
   "TolX", 1e-8, "TolFun", 1e-8);
[estimate, ~, exitFlag] = fminsearch( ...
   @(params) censoredWeibullNll(params, observed, isCensored, ...
   logKBounds, logLambdaBounds), start, options);
if exitFlag <= 0
   error("plot_hurdle_negbinom_dashboard:WeibullFitFailed", ...
       "Right-censored Weibull MLE did not converge.");
end
shape = exp(estimate(1));
scale = exp(estimate(2));
if ~isfinite(scale) || ~isfinite(shape) || scale <= 0 || shape <= 0
    error("plot_hurdle_negbinom_dashboard:InvalidWeibullFit", ...
        "Right-censored Weibull fit returned invalid parameters.");
end
end

function nll = censoredWeibullNll(params, observed, isCensored, ...
    logKBounds, logLambdaBounds)
if params(1) < logKBounds(1) || params(1) > logKBounds(2) || ...
        params(2) < logLambdaBounds(1) || params(2) > logLambdaBounds(2)
    nll = 1e12 + sum(max(logKBounds(1) - params(1), 0).^2) * 1e10 + ...
        sum(max(params(1) - logKBounds(2), 0).^2) * 1e10 + ...
        sum(max(logLambdaBounds(1) - params(2), 0).^2) * 1e10 + ...
        sum(max(params(2) - logLambdaBounds(2), 0).^2) * 1e10;
    return;
end
logShape = params(1);
logScale = params(2);
shape = exp(logShape);
logRatio = log(observed) - logScale;
logHazard = shape .* logRatio;
if any(logHazard > 700)
    nll = 1e100;
    return;
end
hazard = exp(logHazard);
uncensored = isCensored == 0;
logLikelihood = sum(uncensored) * (logShape - logScale) + ...
    (shape - 1) * sum(logRatio(uncensored)) - sum(hazard(uncensored)) - ...
    sum(hazard(isCensored == 1));
nll = -logLikelihood;
if ~isfinite(nll)
    nll = 1e100;
end
end

function [r, p] = fitNegativeBinomial(counts)
mu = mean(counts);
if mu == 0
    r = 1e4;
    p = 1;
    return;
end
variance = var(counts, 0);
rMom = min(max(mu^2 / max(variance - mu, 1e-3), 1e-2), 1e4);
objective = @(logR) negativeBinomialNll(counts, exp(logR), mu);
options = optimset("Display", "off", "TolX", 1e-9);
logR = fminbnd(objective, -5, 10, options);
if ~isfinite(logR)
    r = rMom;
else
    r = exp(logR);
end
p = r / (r + mu);
end

function nll = negativeBinomialNll(counts, r, mu)
p = r / (r + mu);
logPmf = gammaln(counts + r) - gammaln(r) - gammaln(counts + 1) + ...
    r * log(p) + counts .* log1p(-p);
nll = -sum(logPmf);
if ~isfinite(nll)
    nll = realmax;
end
end

function probabilities = negativeBinomialPmf(k, r, p)
if p >= 1
    probabilities = double(k == 0);
    return;
end
logPmf = gammaln(k + r) - gammaln(r) - gammaln(k + 1) + ...
    r * log(p) + k .* log1p(-p);
probabilities = exp(logPmf);
end

function av = planAV(tier, rules, defaultAv)
av = defaultAv;
if ~iscell(rules)
    error("plot_hurdle_negbinom_dashboard:InvalidAVRules", ...
        "Pricing plan_tier_av_rules must decode to a cell array.");
end
for i = 1:size(rules, 1)
    if size(rules, 2) == 1
        rule = rules{i};
        ruleKey = string(rule{1});
        ruleValue = double(rule{2});
    else
        ruleKey = string(rules{i, 1});
        ruleValue = double(rules{i, 2});
    end
    if contains(lower(tier), lower(ruleKey))
        av = ruleValue;
        return;
    end
end
end

function name = displayName(index, label)
if index == 1
    name = label;
else
    name = "";
end
end

function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_hurdle_negbinom_dashboard:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end
