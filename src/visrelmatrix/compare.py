"""
Compare two pairwise distance/relationship matrices.

Creates an interactive Plotly scatter plot of matrix1 vs matrix2 values.
Points are colored by population pair (PopA|PopB).
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from textwrap import dedent

import numpy as np
import pandas as pd

from .io import read_square_matrix, read_sample_ids, read_population_file, validate_matrix_ids
from .colors import DISTINCT_COLORS

logger = logging.getLogger(__name__)


def _pair_color_map(pair_labels: List[str]) -> Dict[str, str]:
    """Assign colors to population-pair labels."""
    colors = {}
    idx = 0
    for label in pair_labels:
        colors[label] = DISTINCT_COLORS[idx % len(DISTINCT_COLORS)]
        idx += 1
    return colors


def _aligned_common_ids(
    ids1: List[str],
    ids2: List[str],
) -> List[str]:
    """Return common IDs in the order of ids1."""
    set2 = set(ids2)
    return [sid for sid in ids1 if sid in set2]


def plot_compare(
    matrix_file1: Union[str, Path],
    id_file1: Union[str, Path],
    matrix_file2: Union[str, Path],
    id_file2: Union[str, Path],
    output: Optional[Union[str, Path]] = None,
    population_file: Optional[Union[str, Path]] = None,
    title1: Optional[str] = None,
    title2: Optional[str] = None,
    x_range: Optional[Tuple[float, float]] = None,
    y_range: Optional[Tuple[float, float]] = None,
    color_file: Optional[Union[str, Path]] = None,
    color_transform: str = "none",
    color_scale: Optional[str] = None,
) -> "plotly.graph_objects.Figure":
    """
    Compare two matrices with a Plotly scatter plot.
    
    Parameters
    ----------
    matrix_file1 : str or Path
        First input square matrix file.
    id_file1 : str or Path
        Sample ID file for the first matrix.
    matrix_file2 : str or Path
        Second input square matrix file.
    id_file2 : str or Path
        Sample ID file for the second matrix.
    output : str or Path, optional
        Output HTML file.
    population_file : str or Path, optional
        Population assignment file.
    title1 : str, optional
        X-axis title.
    title2 : str, optional
        Y-axis title.
    color_file : str or Path, optional
        Optional 3-column file (ID1 ID2 VALUE) to override point colors.
    color_transform : str, default "none"
        Transform for color values: none, abs, log1p, sqrt, square, zscore.
    color_scale : str, optional
        Plotly colorscale name for VALUE coloring.
    """
    try:
        import plotly.graph_objects as go
    except ImportError:
        raise ImportError("plotly is required for compare. Install with: pip install plotly")
    
    matrix1 = read_square_matrix(matrix_file1)
    ids1 = read_sample_ids(id_file1)
    validate_matrix_ids(matrix1, ids1)
    
    matrix2 = read_square_matrix(matrix_file2)
    ids2 = read_sample_ids(id_file2)
    validate_matrix_ids(matrix2, ids2)
    
    common_ids = _aligned_common_ids(ids1, ids2)
    if len(common_ids) < 2:
        raise ValueError("Not enough overlapping sample IDs between the two matrices.")
    
    logger.info(f"Comparing {len(common_ids)} common samples")
    
    idx1 = {sid: i for i, sid in enumerate(ids1)}
    idx2 = {sid: i for i, sid in enumerate(ids2)}
    
    # Subset matrices to common IDs
    idxs1 = [idx1[sid] for sid in common_ids]
    idxs2 = [idx2[sid] for sid in common_ids]
    sub1 = matrix1[np.ix_(idxs1, idxs1)]
    sub2 = matrix2[np.ix_(idxs2, idxs2)]
    
    # Population data
    sample_to_pop: Dict[str, str] = {}
    if population_file:
        sample_to_pop, _ = read_population_file(population_file, has_header=False)
    
    # Optional color override file (ID1 ID2 VALUE)
    pair_value_map: Dict[Tuple[str, str], float] = {}
    if color_file:
        color_file = Path(color_file)
        if not color_file.exists():
            raise FileNotFoundError(f"Color file not found: {color_file}")
        df = pd.read_csv(color_file, sep=None, engine='python', header=None, comment='#')
        if df.shape[1] < 3:
            raise ValueError("Color file must have at least 3 columns: ID1 ID2 VALUE")
        df = df.iloc[:, :3]
        df.columns = ['ID1', 'ID2', 'VALUE']
        df['VALUE'] = pd.to_numeric(df['VALUE'], errors='coerce')
        df = df.dropna(subset=['VALUE'])
        for _, row in df.iterrows():
            key = tuple(sorted((str(row['ID1']), str(row['ID2']))))
            pair_value_map[key] = float(row['VALUE'])
        logger.info(f"Loaded {len(pair_value_map)} color override values")
    
    # Build scatter data for upper triangle
    n = len(common_ids)
    xs = []
    ys = []
    pair_labels = []
    customdata = []
    override_values = []
    
    for i in range(n):
        s1 = common_ids[i]
        p1 = sample_to_pop.get(s1, "N/A") if sample_to_pop else "N/A"
        for j in range(i + 1, n):
            s2 = common_ids[j]
            p2 = sample_to_pop.get(s2, "N/A") if sample_to_pop else "N/A"
            val1 = sub1[i, j]
            val2 = sub2[i, j]
            if np.isnan(val1) or np.isnan(val2):
                continue
            key = tuple(sorted((s1, s2)))
            override_val = pair_value_map.get(key, np.nan) if pair_value_map else np.nan
            xs.append(val1)
            ys.append(val2)
            pair_key = "|".join(sorted([p1, p2]))
            pair_labels.append(pair_key)
            customdata.append([s1, s2, p1, p2, val1, val2, pair_key, override_val])
            override_values.append(override_val)
    
    if not xs:
        raise ValueError("No valid pairwise points to compare (all values missing).")
    
    # Color map by population pair (default)
    unique_pairs = sorted(set(pair_labels))
    pair_colors = _pair_color_map(unique_pairs)
    
    use_override = bool(pair_value_map)
    trace_list = []
    
    if use_override:
        values = np.array(override_values, dtype=float)
        finite_mask = np.isfinite(values)
        if not finite_mask.any():
            logger.warning("Color override provided but no matching pairs found; falling back to pop colors.")
            use_override = False
    
    if use_override:
        values = np.array(override_values, dtype=float)
        finite_mask = np.isfinite(values)
        
        # Apply transform
        if color_transform == "abs":
            values = np.abs(values)
        elif color_transform == "log1p":
            values = np.sign(values) * np.log1p(np.abs(values))
        elif color_transform == "sqrt":
            values = np.sign(values) * np.sqrt(np.abs(values))
        elif color_transform == "square":
            values = np.sign(values) * (values ** 2)
        elif color_transform == "zscore":
            mu = np.nanmean(values)
            sigma = np.nanstd(values)
            values = (values - mu) / sigma if sigma > 0 else values
        elif color_transform != "none":
            raise ValueError(f"Unknown color_transform: {color_transform}")
        
        finite_vals = values[np.isfinite(values)]
        cmin = float(np.min(finite_vals))
        cmax = float(np.max(finite_vals))
        colorscale = color_scale or ("RdBu" if cmin < 0 and cmax > 0 else "Viridis")
        
        trace_list.append(
            go.Scattergl(
                x=np.array(xs)[finite_mask],
                y=np.array(ys)[finite_mask],
                mode='markers',
                marker=dict(
                    size=5,
                    color=values[finite_mask],
                    colorscale=colorscale,
                    cmin=cmin,
                    cmax=cmax,
                    opacity=0.85,
                    colorbar=dict(title="Value"),
                ),
                customdata=np.array(customdata, dtype=object)[finite_mask],
                hovertemplate="<b>%{customdata[0]}</b> ↔ <b>%{customdata[1]}</b><br>"
                              "Pop1: %{customdata[2]}<br>"
                              "Pop2: %{customdata[3]}<br>"
                              "Matrix1: %{customdata[4]:.4f}<br>"
                              "Matrix2: %{customdata[5]:.4f}<br>"
                              "Color: %{customdata[7]:.4f}<extra></extra>",
            )
        )
        
        if (~finite_mask).any():
            trace_list.append(
                go.Scattergl(
                    x=np.array(xs)[~finite_mask],
                    y=np.array(ys)[~finite_mask],
                    mode='markers',
                    marker=dict(size=5, color="#bbbbbb", opacity=0.5),
                    customdata=np.array(customdata, dtype=object)[~finite_mask],
                    hovertemplate="<b>%{customdata[0]}</b> ↔ <b>%{customdata[1]}</b><br>"
                                  "Pop1: %{customdata[2]}<br>"
                                  "Pop2: %{customdata[3]}<br>"
                                  "Matrix1: %{customdata[4]:.4f}<br>"
                                  "Matrix2: %{customdata[5]:.4f}<extra></extra>",
                    showlegend=False,
                )
            )
    else:
        colors = [pair_colors[p] for p in pair_labels]
        trace_list.append(
            go.Scattergl(
                x=xs,
                y=ys,
                mode='markers',
                marker=dict(size=5, color=colors, opacity=0.8),
                customdata=customdata,
                hovertemplate="<b>%{customdata[0]}</b> ↔ <b>%{customdata[1]}</b><br>"
                              "Pop1: %{customdata[2]}<br>"
                              "Pop2: %{customdata[3]}<br>"
                              "Matrix1: %{customdata[4]:.4f}<br>"
                              "Matrix2: %{customdata[5]:.4f}<extra></extra>",
            )
        )
    
    fig = go.Figure(data=trace_list)
    
    fig.update_layout(
        template='plotly_white',
        dragmode='zoom',
        xaxis_title=title1 or Path(matrix_file1).name,
        yaxis_title=title2 or Path(matrix_file2).name,
        margin=dict(t=60, r=320, l=70, b=70),
    )
    
    # Keep 1:1 aspect ratio and 1-unit grid intervals
    fig.update_xaxes(dtick=1)
    fig.update_yaxes(scaleanchor="x", scaleratio=1, dtick=1)
    
    if x_range or y_range:
        x_rng = list(x_range) if x_range else None
        y_rng = list(y_range) if y_range else None
        fig.update_layout(
            xaxis=dict(range=x_rng, autorange=False if x_rng else True, constrain='domain', dtick=1),
            yaxis=dict(range=y_rng, autorange=False if y_rng else True, scaleanchor='x', scaleratio=1, dtick=1),
        )
    
    config = {
        "displaylogo": False,
        "scrollZoom": True,
        "modeBarButtonsToAdd": ["select2d", "lasso2d"],
        "doubleClick": "reset",
    }
    
    if output:
        output = Path(output)
        fig.write_html(
            str(output),
            include_plotlyjs='cdn',
            full_html=True,
            div_id="visrel_compare",
            config=config,
        )
        
        # Build legend panel with population pair colors
        legend_items = ""
        for pair in unique_pairs:
            color = pair_colors.get(pair, "#888888")
            if use_override:
                legend_items += (
                    f'<div class="pair-item" data-pair="{pair}" style="display:flex;align-items:center;gap:6px;margin:3px 0;">'
                    f'<span style="width:12px;height:12px;border-radius:3px;background:{color};'
                    f'border:1px solid #ccc;display:inline-block;"></span>'
                    f'<span style="font-size:11px;">{pair}</span></div>'
                )
            else:
                legend_items += (
                    f'<div class="pair-item" data-pair="{pair}" style="display:flex;align-items:center;gap:6px;margin:3px 0;">'
                    f'<input type="color" value="{color}" style="width:30px;height:18px;border:none;padding:0;background:transparent;cursor:pointer;">'
                    f'<span style="width:12px;height:12px;border-radius:3px;background:{color};'
                    f'border:1px solid #ccc;display:inline-block;"></span>'
                    f'<span style="font-size:11px;">{pair}</span></div>'
                )
        
        pair_colors_json = pd.Series(pair_colors).to_json()
        unique_pairs_json = pd.Series(unique_pairs).to_json(orient='values')
        
        panel_html = dedent("""
        <div id="vrm-compare-panel" style="position:fixed;top:10px;right:10px;z-index:9999;
            background:white;padding:12px;border-radius:10px;box-shadow:0 2px 10px rgba(0,0,0,0.2);
            font-family:Arial, sans-serif;font-size:12px;max-width:320px;max-height:92vh;overflow-y:auto;">
            <div style="font-weight:bold;margin-bottom:6px;">Selection</div>
            <div style="color:#666;margin-bottom:8px;">Use box/lasso select or click to list pairs.</div>
            <div id="compare-selection" style="font-size:11px;color:#444;">No points selected.</div>
            <div style="margin-top:8px;display:flex;gap:6px;flex-wrap:wrap;">
                <button id="compare-export" style="padding:4px 8px;font-size:11px;">Export samples</button>
                <button id="compare-reset" style="padding:4px 8px;font-size:11px;">Reset zoom</button>
                <button id="compare-save" style="padding:4px 8px;font-size:11px;">Save image</button>
            </div>
            <div style="margin-top:10px;border-top:1px solid #eee;padding-top:8px;">
                <div style="font-weight:bold;margin-bottom:6px;">Point size</div>
                <input id="compare-point-size" type="range" min="2" max="12" value="5" step="1" style="width:100%;">
            </div>
            <div style="margin-top:12px;border-top:1px solid #eee;padding-top:10px;">
                <div style="font-weight:bold;margin-bottom:6px;">Pop vs Pop</div>
                __OVERRIDE_NOTE__
                <div style="max-height:220px;overflow-y:auto;padding-right:4px;">
                    __LEGEND_ITEMS__
                </div>
            </div>
        </div>
        <script>
        (function() {
            const plot = document.getElementById('visrel_compare');
            const info = document.getElementById('compare-selection');
            const exportBtn = document.getElementById('compare-export');
            const resetBtn = document.getElementById('compare-reset');
            const saveBtn = document.getElementById('compare-save');
            const sizeSlider = document.getElementById('compare-point-size');
            const pairColors = __PAIR_COLORS__;
            const uniquePairs = __UNIQUE_PAIRS__;
            const useOverride = __USE_OVERRIDE__;
            if (!plot || !info) return;
            const maxItems = 50;
            let lastPoints = [];
            function render(points, mode) {
                if (!points || !points.length) {
                    info.innerHTML = 'No points selected.';
                    return;
                }
                lastPoints = points;
                const head = mode ? '<div style="font-weight:bold;margin-bottom:4px;">' + mode + '</div>' : '';
                const items = points.slice(0, maxItems).map(p => {
                    const d = p.customdata;
                    return '<div style="margin:2px 0;">' +
                        '<b>' + d[0] + '</b> ↔ <b>' + d[1] + '</b> ' +
                        '(' + d[2] + ' / ' + d[3] + ')' +
                        '<br><span style="color:#666;">' + d[4].toFixed(4) + ' vs ' + d[5].toFixed(4) + '</span>' +
                        '</div>';
                }).join('');
                const more = points.length > maxItems
                    ? '<div style="color:#888;margin-top:4px;">... +' + (points.length - maxItems) + ' more</div>'
                    : '';
                info.innerHTML = head + items + more;
            }
            plot.on('plotly_click', ev => {
                if (ev && ev.points) render(ev.points, 'Clicked points');
            });
            plot.on('plotly_selected', ev => {
                if (ev && ev.points) render(ev.points, 'Selected points');
                else info.innerHTML = 'No points selected.';
            });
            exportBtn?.addEventListener('click', () => {
                if (!lastPoints.length) {
                    alert('No selected points to export.');
                    return;
                }
                const samples = new Map();
                lastPoints.forEach(p => {
                    const d = p.customdata;
                    samples.set(d[0], d[2]);
                    samples.set(d[1], d[3]);
                });
                const text = Array.from(samples.entries())
                    .sort((a, b) => a[0].localeCompare(b[0]))
                    .map(([s, pop]) => s + '\\t' + pop)
                    .join('\\n');
                const blob = new Blob([text], {type: 'text/plain'});
                const url = URL.createObjectURL(blob);
                const a = document.createElement('a');
                a.href = url;
                a.download = 'selected_samples.txt';
                a.click();
                URL.revokeObjectURL(url);
            });
            resetBtn?.addEventListener('click', () => {
                Plotly.relayout(plot, {'xaxis.autorange': true, 'yaxis.autorange': true});
            });
            saveBtn?.addEventListener('click', () => {
                Plotly.downloadImage(plot, {format: 'png', filename: 'compare_scatter'});
            });
            sizeSlider?.addEventListener('input', (e) => {
                const size = Number(e.target.value);
                const indices = plot.data.map((_, idx) => idx);
                Plotly.restyle(plot, {'marker.size': [size]}, indices);
            });
            
            function updateColors() {
                const trace = plot.data[0];
                if (!trace || !trace.customdata) return;
                const colors = trace.customdata.map(d => pairColors[d[6]] || '#888888');
                Plotly.restyle(plot, {'marker.color': [colors]});
            }
            
            if (!useOverride) {
                const panel = document.getElementById('vrm-compare-panel');
                panel?.querySelectorAll('.pair-item').forEach(item => {
                    const input = item.querySelector('input[type="color"]');
                    const swatch = item.querySelector('span:nth-of-type(1)');
                    input?.addEventListener('input', (e) => {
                        const val = e.target.value;
                        const key = item.getAttribute('data-pair');
                        if (key) pairColors[key] = val;
                        if (swatch) swatch.style.background = val;
                        updateColors();
                    });
                });
            }
        })();
        </script>
        """)
        panel_html = (
            panel_html
            .replace("__LEGEND_ITEMS__", legend_items)
            .replace("__PAIR_COLORS__", pair_colors_json)
            .replace("__UNIQUE_PAIRS__", unique_pairs_json)
            .replace("__USE_OVERRIDE__", "true" if use_override else "false")
            .replace(
                "__OVERRIDE_NOTE__",
                '<div style="font-size:10px;color:#666;margin-bottom:6px;">Color by VALUE enabled; Pop vs Pop colors are not applied.</div>'
                if use_override else ""
            )
        )
        
        html_text = output.read_text(encoding='utf-8')
        html_text = html_text.replace('</body>', panel_html + '</body>')
        output.write_text(html_text, encoding='utf-8')
    
    return fig
