function fig = plot_actuarial_diagnostics(dfPriced, portMlrDist, dfWeibullDiag, ...
    dfAll, markovCfg, pricingCfg)
%PLOT_ACTUARIAL_DIAGNOSTICS Plot pricing, COB, MLR, and severity diagnostics.
requiredPriced = ["Selected_Plan_Tier", "Initial_State_S0", ...
    "Monthly_Gross_Premium_PHP", "COB_Profile"];
requireColumns(dfPriced, requiredPriced);
requireColumns(dfAll, ["Initial_State_S0", "Annual_Gross_Claim_PHP"]);

fig = gobjects(4, 1);
insStates = string(markovCfg.insurable_state_order);
tierOrder = string(pricingCfg.plan_tier_order);

fig(1) = figure("Name", "Portfolio MLR Distribution", "Color", "w");
ax = axes(fig(1));
apply_plot_style(ax);
mlr = double(portMlrDist(:));
histogram(ax, mlr, 40, "FaceColor", ax.ColorOrder(1, :));
hold(ax, "on");
xline(ax, mean(mlr), "-", sprintf("Mean %.1f%%", mean(mlr)), "LineWidth", 1.8);
xline(ax, percentile(mlr, 95), "--", sprintf("P95 %.1f%%", percentile(mlr, 95)));
xline(ax, percentile(mlr, 99), "--", sprintf("P99 %.1f%%", percentile(mlr, 99)));
xline(ax, 100, ":", "Breakeven", "Color", ax.ColorOrder(5, :));
title(ax, sprintf("Portfolio MLR Distribution (%s Runs)", string(numel(mlr))));
xlabel(ax, "Portfolio Medical Loss Ratio (%)");
ylabel(ax, "Simulation Count");
grid(ax, "on");
apply_plot_style(ax);

fig(2) = figure("Name", "Monthly Gross Premium by State and Tier", "Color", "w");
ax = axes(fig(2));
apply_plot_style(ax);
states = string(dfPriced.Initial_State_S0);
tiers = string(dfPriced.Selected_Plan_Tier);
boxchart(ax, categorical(states, insStates), ...
    double(dfPriced.Monthly_Gross_Premium_PHP), ...
    "GroupByColor", categorical(tiers, tierOrder));
title(ax, "Monthly Gross Premium by State and Tier");
xlabel(ax, "Initial Markov State (S0)");
ylabel(ax, "Monthly Gross Premium (PHP)");
legend(ax, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(3) = figure("Name", "COB Offset Effect on Monthly Premium", "Color", "w");
ax = axes(fig(3));
apply_plot_style(ax);
cobOrder = ["No COB (0%)", "PhilHealth Only", "Parent HMO Only", "Dual COB (Capped)"];
cobValues = string(dfPriced.COB_Profile);
cobOrder = cobOrder(ismember(cobOrder, unique(cobValues)));
means = nan(numel(insStates), numel(cobOrder));
ses = nan(size(means));
for i = 1:numel(insStates)
    for j = 1:numel(cobOrder)
        mask = states == insStates(i) & cobValues == cobOrder(j);
        values = double(dfPriced.Monthly_Gross_Premium_PHP(mask));
        if ~isempty(values)
            means(i, j) = mean(values);
            ses(i, j) = std(values) / sqrt(numel(values));
        end
    end
end
bar(ax, means);
hold(ax, "on");
for j = 1:numel(cobOrder)
    errorbar(ax, (1:numel(insStates)) + (j - (numel(cobOrder) + 1) / 2) * ...
        (0.8 / max(numel(cobOrder), 1)), means(:, j), ses(:, j), ...
        "k.", "HandleVisibility", "off");
end
xticks(ax, 1:numel(insStates));
xticklabels(ax, insStates);
title(ax, "COB Offset Effect on Monthly Premium");
xlabel(ax, "Initial Markov State (S0)");
ylabel(ax, "Mean Monthly Gross Premium (PHP)");
legend(ax, cobOrder, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(4) = figure("Name", "Positive Claim Severity and Weibull Fit", "Color", "w");
ax = axes(fig(4));
apply_plot_style(ax);
moderate = "Moderate (R2)";
stateLabels = string(dfAll.Initial_State_S0);
focusState = moderate;
if sum(stateLabels == moderate) < 10
    focusState = "Low (R1)";
end
positive = double(dfAll.Annual_Gross_Claim_PHP(stateLabels == focusState));
positive = positive(positive > 0);
fitRow = string(dfWeibullDiag.State_Label) == focusState;
if numel(positive) >= 5 && any(fitRow)
    shape = double(dfWeibullDiag.Weibull_Shape_k(find(fitRow, 1)));
    scale = double(dfWeibullDiag.Weibull_Scale_PHP(find(fitRow, 1)));
    x = linspace(max(1, min(positive)), percentile(positive, 98), 250);
    histogram(ax, positive(positive <= max(x)), 25, ...
        "Normalization", "pdf", "FaceAlpha", 0.45, ...
        "FaceColor", ax.ColorOrder(1, :), ...
        "DisplayName", "Empirical positive claims");
    hold(ax, "on");
    density = (shape / scale) .* (x / scale).^(shape - 1) .* ...
        exp(-(x / scale).^shape);
    plot(ax, x, density, "LineWidth", 2, ...
        "DisplayName", sprintf("Weibull (shape %.2f, scale %.0f)", shape, scale));
    title(ax, "Positive Claim Severity and Weibull Fit");
    xlabel(ax, "Annual Gross Claim (PHP, up to P98)");
    ylabel(ax, "Density");
    legend(ax, "Location", "best");
else
    text(ax, 0.5, 0.5, "Insufficient positive claims for Weibull plot", ...
        "HorizontalAlignment", "center");
    axis(ax, "off");
end
grid(ax, "on");
apply_plot_style(ax);
end

function value = percentile(values, percentileValue)
values = sort(double(values(:)));
position = 1 + (numel(values) - 1) * percentileValue / 100;
lower = floor(position);
upper = ceil(position);
fraction = position - lower;
value = values(lower) * (1 - fraction) + values(upper) * fraction;
end

function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_actuarial_diagnostics:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end
