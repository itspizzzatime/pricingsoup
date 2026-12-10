function fig = plot_cohort_overview(dfRaw)
%PLOT_COHORT_OVERVIEW Plot Stage 1 demographic and selection summaries.
required = ["Age", "Weight_kg", "Height_cm", "Primary_Medical_Condition", ...
    "Selected_Plan_Tier", "Condition_Control_Status", "Sex"];
requireColumns(dfRaw, required);

fig = gobjects(4, 1);

fig(1) = figure("Name", "Applicant Age Distribution by Sex", "Color", "w");
ax = axes(fig(1));
apply_plot_style(ax);
age = double(dfRaw.Age);
sex = string(dfRaw.Sex);
sexOrder = unique(sex, "stable");
edges = (floor(min(age)) - 0.5):1:(ceil(max(age)) + 0.5);
counts = zeros(numel(edges) - 1, numel(sexOrder));
for i = 1:numel(sexOrder)
    counts(:, i) = histcounts(age(sex == sexOrder(i)), edges).';
end
bar(ax, edges(1:end-1) + 0.5, counts, "stacked");
title(ax, "Applicant Age Distribution by Sex");
xlabel(ax, "Age (Years)");
ylabel(ax, "Count");
legend(ax, cellstr(sexOrder), "Location", "best");
grid(ax, "on");
apply_plot_style(ax);

fig(2) = figure("Name", "Derived BMI Distribution", "Color", "w");
ax = axes(fig(2));
apply_plot_style(ax);
bmi = double(dfRaw.Weight_kg) ./ (double(dfRaw.Height_cm) / 100).^2;
histogram(ax, bmi, 30, "FaceColor", ax.ColorOrder(1, :));
hold(ax, "on");
for cutoff = [18.5, 25, 30]
    xline(ax, cutoff, "--", "Color", ax.ColorOrder(5, :), "LineWidth", 1);
end
title(ax, "Derived BMI Distribution");
xlabel(ax, "BMI (kg/m^2)");
ylabel(ax, "Count");
grid(ax, "on");
apply_plot_style(ax);

fig(3) = figure("Name", "Top Declared Medical Conditions", "Color", "w");
ax = axes(fig(3));
apply_plot_style(ax);
condition = string(dfRaw.Primary_Medical_Condition);
valid = condition ~= "None" & strlength(strtrim(condition)) > 0;
[conditionNames, ~, group] = unique(condition(valid));
conditionCounts = accumarray(group, 1);
[conditionCounts, order] = sort(conditionCounts, "descend");
conditionNames = conditionNames(order);
nTop = min(10, numel(conditionNames));
barh(ax, conditionCounts(nTop:-1:1), "FaceColor", ax.ColorOrder(2, :));
yticks(ax, 1:nTop);
yticklabels(ax, conditionNames(nTop:-1:1));
title(ax, "Top Declared Medical Conditions");
xlabel(ax, "Student Count");
grid(ax, "on");
apply_plot_style(ax);

fig(4) = figure("Name", "Selected Plan Tier by Clinical Control", "Color", "w");
ax = axes(fig(4));
apply_plot_style(ax);
tierOrder = ["Basic", "Standard", "Plus"];
tiers = string(dfRaw.Selected_Plan_Tier);
control = string(dfRaw.Condition_Control_Status);
controlOrder = unique(control, "stable");
counts = zeros(numel(tierOrder), numel(controlOrder));
for i = 1:numel(tierOrder)
    for j = 1:numel(controlOrder)
        counts(i, j) = sum(tiers == tierOrder(i) & control == controlOrder(j));
    end
end
bar(ax, counts, "stacked");
xticks(ax, 1:numel(tierOrder));
xticklabels(ax, tierOrder);
title(ax, "Selected Plan Tier by Clinical Control");
xlabel(ax, "Selected Plan Tier");
ylabel(ax, "Count");
legend(ax, cellstr(controlOrder), "Location", "best");
grid(ax, "on");
apply_plot_style(ax);
end



function requireColumns(tbl, names)
missing = names(~ismember(names, string(tbl.Properties.VariableNames)));
if ~isempty(missing)
    error("plot_cohort_overview:MissingColumns", ...
        "Missing required columns: %s", strjoin(missing, ", "));
end
end
