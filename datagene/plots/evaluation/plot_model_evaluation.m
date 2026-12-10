function fig = plot_model_evaluation(dfPriced, evalResults)
%PLOT_MODEL_EVALUATION Plot decile calibration, residuals, Lorenz, and stress tests.
required = ["Initial_State_S0"];
requireColumns(dfPriced, required);
actual = double(evalResults.actual_term_gross(:));
predMc = double(evalResults.mc_exp_gross(:));
predMlr = double(evalResults.mlr_term_gross(:));
decile = evalResults.decile_lift;
stress = evalResults.stress_tests;

fig = gobjects(4, 1);

fig(1) = figure("Name", "Decile Lift and Calibration", "Color", "w");
ax = axes(fig(1));
apply_plot_style(ax);
x = double(decile.Decile);
plot(ax, x, double(decile.Mean_Actual_PHP), "o-", "LineWidth", 2, ...
    "DisplayName", "Actual term gross claim");
hold(ax, "on");
plot(ax, x, double(decile.Mean_MC_Pred_PHP), "s--", "LineWidth", 2, ...
    "DisplayName", "MC expected gross loss");
title(ax, "Decile Lift and Calibration");
xlabel(ax, "Predicted Risk Decile");
ylabel(ax, "Mean Term Gross Claim (PHP)");
xticks(ax, x);
legend(ax, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(2) = figure("Name", "MLR Residuals vs Fitted Claims", "Color", "w");
ax = axes(fig(2));
apply_plot_style(ax);
residual = actual - predMlr;
states = string(dfPriced.Initial_State_S0);
stateOrder = ["Low (R1)", "Moderate (R2)", "High (R3)"];
colors = ax.ColorOrder(1:numel(stateOrder), :);
hold(ax, "on");
for i = 1:numel(stateOrder)
    mask = states == stateOrder(i);
    scatter(ax, predMlr(mask), residual(mask), 18, colors(i, :), ...
        "filled", "DisplayName", stateOrder(i));
end
yline(ax, 0, "--k");
title(ax, "MLR Residuals vs. Fitted Term Claims");
xlabel(ax, "Fitted Static MLR Claim (PHP)");
ylabel(ax, "Residual (PHP)");
legend(ax, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(3) = figure("Name", "Actuarial Lorenz Curve", "Color", "w");
ax = axes(fig(3));
apply_plot_style(ax);
[~, order] = sort(predMc, "ascend");
population = (0:numel(actual))' / numel(actual);
cumulativeModel = [0; cumsum(actual(order)) / sum(actual)];
cumulativeOracle = [0; cumsum(sort(actual)) / sum(actual)];
plot(ax, population, population, ":", "Color", [0.392 0.455 0.545], ...
    "DisplayName", "Random equality");
hold(ax, "on");
plot(ax, population, cumulativeModel, "LineWidth", 2, ...
    "DisplayName", sprintf("MC model (Gini %.3f)", ...
    evalResults.overall_kpis.Normalized_Gini_MC));
plot(ax, population, cumulativeOracle, "--", "LineWidth", 1.5, ...
    "DisplayName", "Oracle");
title(ax, "Actuarial Lorenz Curve");
xlabel(ax, "Cumulative Share of Insured Students");
ylabel(ax, "Cumulative Share of Actual Claims");
legend(ax, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(4) = figure("Name", "Solvency Stress Tests", "Color", "w");
ax = axes(fig(4));
apply_plot_style(ax);
y = 1:height(stress);
barh(ax, y + 0.18, double(stress.Mean_MLR_Pct), 0.35, ...
    "DisplayName", "Mean MLR");
hold(ax, "on");
barh(ax, y - 0.18, double(stress.P99_MLR_Pct), 0.35, ...
    "DisplayName", "P99 MLR");
xline(ax, 85, "--", "85% Pricing Ceiling");
xline(ax, 100, "-", "100% Solvency Limit");
yticks(ax, y);
yticklabels(ax, string(stress.Scenario));
set(ax, "YDir", "reverse");
title(ax, "Solvency Stress Tests");
xlabel(ax, "Portfolio Medical Loss Ratio (%)");
legend(ax, "Location", "best");
grid(ax, "on");
apply_plot_style(ax);
end

function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_model_evaluation:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end
