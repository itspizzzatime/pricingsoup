function fig = plot_claims_diagnostics(dfClaims, stateOrder)
%PLOT_CLAIMS_DIAGNOSTICS Plot monthly costs, annual composition, and COB separation.
if nargin < 2
    stateOrder = ["Low (R1)", "Moderate (R2)", "High (R3)", "Critical (R4)"];
else
    stateOrder = string(stateOrder);
end
required = ["Initial_State_S0", "Monthly_Gross_Claim_PHP", ...
    "Annual_Outpatient_Claim_PHP", "Annual_Pharmacy_Claim_PHP", ...
    "Annual_Inpatient_Claim_PHP", "Insurable_Eligible", ...
    "PhilHealth_Konsulta_Active"];
requireColumns(dfClaims, required);

fig = gobjects(3, 1);
states = string(dfClaims.Initial_State_S0);

fig(1) = figure("Name", "Monthly Claims by State", "Color", "w");
ax = axes(fig(1));
apply_plot_style(ax);
monthly = max(double(dfClaims.Monthly_Gross_Claim_PHP), 1);
boxchart(ax, categorical(states, stateOrder), monthly);
set(ax, "YScale", "log");
title(ax, "Monthly Gross Claims by Initial State");
xlabel(ax, "Initial Markov State (S0)");
ylabel(ax, "Monthly Gross Claim (PHP, log scale)");
grid(ax, "on");
apply_plot_style(ax);

fig(2) = figure("Name", "Mean Monthly Claim by Cost Bucket", "Color", "w");
ax = axes(fig(2));
apply_plot_style(ax);
components = ["Annual_Outpatient_Claim_PHP", "Annual_Pharmacy_Claim_PHP", ...
    "Annual_Inpatient_Claim_PHP"];
means = groupedMeans(dfClaims, states, stateOrder, components) / 12;
bar(ax, means, "stacked");
xticks(ax, 1:numel(stateOrder));
xticklabels(ax, stateOrder);
title(ax, "Mean Monthly Claim by Cost Bucket");
xlabel(ax, "Initial Markov State (S0)");
ylabel(ax, "Mean Monthly Claim (PHP)");
legend(ax, ["Outpatient", "Pharmacy", "Inpatient / ER"], "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(3) = figure("Name", "Gross Claims by PhilHealth Status", "Color", "w");
ax = axes(fig(3));
apply_plot_style(ax);
eligibleValues = dfClaims.Insurable_Eligible;
if islogical(eligibleValues) || isnumeric(eligibleValues)
    eligible = logical(eligibleValues);
else
    eligible = ismember(lower(strtrim(string(eligibleValues))), ["true", "1", "yes"]);
end
ph = string(dfClaims.PhilHealth_Konsulta_Active);
phOrder = unique(ph(eligible), "stable");
stateIns = stateOrder(1:min(3, numel(stateOrder)));
means = nan(numel(stateIns), numel(phOrder));
for i = 1:numel(stateIns)
    for j = 1:numel(phOrder)
        mask = eligible & states == stateIns(i) & ph == phOrder(j);
        if any(mask)
            means(i, j) = mean(double(dfClaims.Monthly_Gross_Claim_PHP(mask)));
        end
    end
end
bar(ax, means);
xticks(ax, 1:numel(stateIns));
xticklabels(ax, stateIns);
title(ax, "Gross Claims by PhilHealth Status");
xlabel(ax, "Initial Markov State (S0)");
ylabel(ax, "Mean Monthly Gross Claim (PHP)");
legend(ax, cellstr(phOrder), "Location", "best");
grid(ax, "on");
apply_plot_style(ax);
end

function means = groupedMeans(tbl, labels, groupOrder, variables)
means = nan(numel(groupOrder), numel(variables));
for i = 1:numel(groupOrder)
    mask = labels == groupOrder(i);
    if any(mask)
        for j = 1:numel(variables)
            column = tbl.(char(variables(j)));
            means(i, j) = mean(double(column(mask)));
        end
    end
end
end

function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_claims_diagnostics:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end


