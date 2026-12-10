function palette = apply_plot_style(ax)
%APPLY_PLOT_STYLE Apply the shared visual theme to a plotting axes.
palette = [
    0.231 0.510 0.965
    0.063 0.725 0.506
    0.545 0.361 0.965
    0.961 0.620 0.043
    0.937 0.267 0.267
    0.059 0.090 0.165
];

fig = ancestor(ax, "figure");
fig.Color = "w";
fig.Position = [100 100 1000 560];
ax.Color = [0.973 0.980 0.988];
ax.ColorOrder = palette;
ax.FontName = "Arial";
ax.FontSize = 9.5;
ax.XColor = [0.278 0.333 0.412];
ax.YColor = [0.278 0.333 0.412];

if strcmpi(ax.Visible, "off")
    return;
end

grid(ax, "on");
ax.GridLineStyle = "--";
ax.GridColor = [0.75 0.78 0.84];
ax.GridAlpha = 0.4;
ax.Layer = "top";
ax.Box = "off";
ax.TickDir = "out";
ax.LineWidth = 0.8;
ax.Title.FontName = "Arial";
ax.Title.FontSize = 13;
ax.Title.FontWeight = "bold";
ax.Title.Color = [0.059 0.090 0.165];
ax.XLabel.FontName = "Arial";
ax.XLabel.FontSize = 10.5;
ax.XLabel.FontWeight = "bold";
ax.YLabel.FontName = "Arial";
ax.YLabel.FontSize = 10.5;
ax.YLabel.FontWeight = "bold";

lgd = ax.Legend;
if ~isempty(lgd) && isvalid(lgd)
    lgd.FontName = "Arial";
    lgd.FontSize = 8.5;
    lgd.TextColor = [0.278 0.333 0.412];
    lgd.Color = "w";
    lgd.Box = "off";
end
end
