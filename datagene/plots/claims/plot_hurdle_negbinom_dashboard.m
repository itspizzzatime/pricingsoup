function fig = plot_hurdle_negbinom_dashboard(dfClaims, markovCfg, pricingCfg)
%PLOT_HURDLE_NEGBINOM_DASHBOARD Show censored severity, tier AV, and frequency fits.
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
fig(1) = figure("Name", "Channel Severity Utilization", "Color", "w");
ax = axes(fig(1));
hold(ax, "on");
meanRatios = nan(1, numel(channelNames));
medianRatios = nan(1, numel(channelNames));
upperQuartileRatios = nan(1, numel(channelNames));
for i = 1:numel(channelNames)
    values = double(dfClaims.(channelNames(i)));
    positive = values(values > 0);
    [scale, shape] = fitCensoredWeibull(positive, cap, weibullCfg);
    q50 = scale * (-log(1 - 0.50))^(1 / shape);
    q75 = scale * (-log(1 - 0.75))^(1 / shape);
    q90 = scale * (-log(1 - 0.90))^(1 / shape);
    meanRatios(i) = mean(positive) / q90 * 100;
    medianRatios(i) = q50 / q90 * 100;
    upperQuartileRatios(i) = q75 / q90 * 100;
end
for i = 1:numel(channelNames)
    barh(ax, i, 100, "FaceColor", [0.9 0.92 0.95], "EdgeColor", "none", ...
        "HandleVisibility", "off");
    barh(ax, i, meanRatios(i), "FaceColor", [0.2 0.48 0.68], ...
        "DisplayName", displayName(i, "Empirical positive mean / P90"));
end
for i = 1:numel(channelNames)
    scatter(ax, medianRatios(i), i, 58, "o", "filled", ...
        "DisplayName", displayName(i, "Weibull median"));
    scatter(ax, upperQuartileRatios(i), i, 58, "d", "filled", ...
        "DisplayName", displayName(i, "Weibull 75th percentile"));
end
xline(ax, 100, "--k", "Weibull P90 = 100%");
yticks(ax, 1:numel(channelLabels));
yticklabels(ax, channelLabels);
xlim(ax, [0 max(120, 1.1 * max(meanRatios, [], "omitnan"))]);
title(ax, "Channel Severity Utilization");
xlabel(ax, "Share of Weibull Positive-Claim P90 (%)");
legend(ax, "Location", "best");
grid(ax, "on");

fig(2) = figure("Name", "AV-Adjusted Weibull Exceedance", "Color", "w");
ax = axes(fig(2));
hold(ax, "on");
gross = double(dfClaims.Annual_Gross_Claim_PHP);
nStudents = height(dfClaims);
colors = lines(numel(tierOrder));
for i = 1:numel(tierOrder)
    av = planAV(tierOrder(i), avRules, defaultAv);
    effCap = cap * av;
    covered = gross * av;
    positive = covered(covered > 0);
    [scale, shape] = fitCensoredWeibull(positive, effCap, weibullCfg);
    x = linspace(0, max(cap * max(1, defaultAv), effCap), 400);
    survival = exp(-(x / scale).^shape);
    exceedance = 100 * (numel(positive) / nStudents) .* survival;
    exceedance(x >= effCap) = 0;
    plot(ax, x, exceedance, "LineWidth", 1.8, "Color", colors(i, :), ...
        "DisplayName", sprintf("%s (AV %.0f%%)", tierOrder(i), 100 * av));
    xline(ax, effCap, "--", "Color", colors(i, :), ...
        "HandleVisibility", "off");
end
title(ax, "AV-Adjusted Hurdle Weibull Exceedance");
xlabel(ax, "Covered Claim (PHP)");
ylabel(ax, "P(Bill > x) (%)");
legend(ax, "Location", "best");
grid(ax, "on");

fig(3) = figure("Name", "Negative Binomial Claim Frequency", "Color", "w");
ax = axes(fig(3));
hold(ax, "on");
states = string(dfClaims.Initial_State_S0);
claimCounts = double(dfClaims.Sim_Total_Claims_12m);
k = 0:15;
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
    zeroPct = 100 * mean(counts == 0);
    plot(ax, k, negativeBinomialPmf(k, r, p), "o-", "Color", colorsForState(i), ...
        "DisplayName", sprintf("%s: \\mu=%.2f, r=%.2f, zero=%.1f%%", ...
        stateOrder(i), mu, r, zeroPct));
end
title(ax, "Negative Binomial Claim Frequency by Initial State");
xlabel(ax, "Annual Claim Count (k)");
ylabel(ax, "Fitted PMF");
xticks(ax, k);
legend(ax, "Location", "best");
grid(ax, "on");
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

function color = colorsForState(index)
palette = lines(4);
color = palette(index, :);
end

function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_hurdle_negbinom_dashboard:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end
