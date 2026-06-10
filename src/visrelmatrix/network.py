"""
Network visualization and sample filtering module.

Provides interactive network visualization using Pyvis and greedy sample
filtering algorithm (PLINK2-style king-cutoff equivalent).
"""

import logging
import math
import random
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd
import networkx as nx

from .matrix import RelationshipMatrix
from .colors import generate_population_colors, get_edge_color, EDGE_COLOR_GRADIENT

logger = logging.getLogger(__name__)


def filter_samples_greedy(
    rm: RelationshipMatrix,
    threshold: float,
) -> Tuple[List[str], List[str]]:
    """
    Filter related samples using greedy algorithm (PLINK2-style).
    
    Iteratively removes the sample with the most connections above threshold
    until no pairs exceed the threshold. This maximizes the number of
    retained samples while ensuring no close relatives remain.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    threshold : float
        Pairs with values above this are considered "related".
    
    Returns
    -------
    Tuple[List[str], List[str]]
        - List of remaining sample IDs
        - List of removed sample IDs
    
    Notes
    -----
    This is equivalent to PLINK2's `--king-cutoff` algorithm.
    
    Examples
    --------
    >>> remaining, removed = filter_samples_greedy(rm, threshold=0.0884)
    >>> print(f"Kept {len(remaining)}, removed {len(removed)}")
    """
    logger.info(f"Filtering samples with greedy algorithm (threshold: {threshold})")
    
    matrix = rm.matrix
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Build graph of related samples
    related_graph = defaultdict(set)
    
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if matrix[i, j] > threshold:
                related_graph[sample_ids[i]].add(sample_ids[j])
                related_graph[sample_ids[j]].add(sample_ids[i])
    
    # Count initial pairs
    n_pairs = sum(len(neighbors) for neighbors in related_graph.values()) // 2
    logger.info(f"Found {n_pairs} pairs above threshold {threshold}")
    
    if n_pairs == 0:
        logger.info("No pairs above threshold, keeping all samples")
        return sample_ids, []
    
    # Greedy removal
    removed_samples = []
    iteration = 0
    
    while True:
        # Find samples with connections
        samples_with_connections = {
            s: len(neighbors) 
            for s, neighbors in related_graph.items() 
            if len(neighbors) > 0
        }
        
        if not samples_with_connections:
            break
        
        # Find sample with maximum connections
        max_connections = max(samples_with_connections.values())
        candidates = [s for s, c in samples_with_connections.items() if c == max_connections]
        sample_to_remove = sorted(candidates)[0]  # Alphabetically first for reproducibility
        
        # Remove from graph
        neighbors = related_graph[sample_to_remove].copy()
        for neighbor in neighbors:
            related_graph[neighbor].discard(sample_to_remove)
        del related_graph[sample_to_remove]
        
        removed_samples.append(sample_to_remove)
        iteration += 1
        
        if iteration <= 10 or iteration % 100 == 0:
            remaining_pairs = sum(len(n) for n in related_graph.values()) // 2
            logger.info(
                f"Iteration {iteration}: removed '{sample_to_remove}' "
                f"({max_connections} connections), {remaining_pairs} pairs remaining"
            )
    
    remaining_samples = [s for s in sample_ids if s not in set(removed_samples)]
    
    logger.info(
        f"Greedy filtering complete: {len(remaining_samples)} samples remaining "
        f"(removed {len(removed_samples)}) after {iteration} iterations"
    )
    
    return remaining_samples, removed_samples


def filter_samples_component(
    rm: RelationshipMatrix,
    threshold: float,
    strategy: str = 'most_connections',
) -> Tuple[List[str], List[str]]:
    """
    Filter related samples by keeping one sample per connected component.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    threshold : float
        Pairs with values above this are considered "related".
    strategy : str, default 'most_connections'
        Strategy for selecting which sample to keep:
        - 'most_connections': Keep sample with most relationships
        - 'least_connections': Keep sample with fewest relationships
        - 'first': Keep alphabetically first sample
        - 'last': Keep alphabetically last sample
    
    Returns
    -------
    Tuple[List[str], List[str]]
        - List of remaining sample IDs
        - List of removed sample IDs
    """
    logger.info(f"Filtering samples with component strategy: {strategy}")
    
    matrix = rm.matrix
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Build graph
    related_graph = defaultdict(set)
    
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if matrix[i, j] > threshold:
                related_graph[sample_ids[i]].add(sample_ids[j])
                related_graph[sample_ids[j]].add(sample_ids[i])
    
    # Find connected components via BFS
    removed_samples = set()
    all_samples_set = set(sample_ids)
    
    for sample in sample_ids:
        if sample in removed_samples:
            continue
        
        if sample not in related_graph or len(related_graph[sample]) == 0:
            continue
        
        # BFS to find component
        component = set()
        queue = {sample}
        visited = set()
        
        while queue:
            current = queue.pop()
            if current in visited:
                continue
            visited.add(current)
            component.add(current)
            
            if current in related_graph:
                queue.update(related_graph[current] - visited)
        
        if len(component) <= 1:
            continue
        
        # Select sample to keep
        sorted_component = sorted(component)
        
        if strategy == 'first':
            keep_sample = sorted_component[0]
        elif strategy == 'last':
            keep_sample = sorted_component[-1]
        elif strategy == 'most_connections':
            connection_counts = {s: len(related_graph.get(s, set())) for s in sorted_component}
            keep_sample = max(connection_counts, key=connection_counts.get)
        elif strategy == 'least_connections':
            connection_counts = {s: len(related_graph.get(s, set())) for s in sorted_component}
            keep_sample = min(connection_counts, key=connection_counts.get)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        # Remove others
        for s in component:
            if s != keep_sample:
                removed_samples.add(s)
    
    remaining_samples = [s for s in sample_ids if s not in removed_samples]
    
    logger.info(
        f"Component filtering complete: {len(remaining_samples)} samples remaining "
        f"(removed {len(removed_samples)})"
    )
    
    return remaining_samples, list(removed_samples)


def filter_samples(
    rm: RelationshipMatrix,
    threshold: float,
    strategy: str = 'greedy',
) -> Tuple[List[str], List[str]]:
    """
    Filter related samples from the matrix.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    threshold : float
        Pairs with values above this are considered "related".
    strategy : str, default 'greedy'
        Filtering strategy:
        - 'greedy': PLINK2-style iterative removal (maximizes retained samples)
        - 'most_connections': Keep one per component (most connected)
        - 'least_connections': Keep one per component (least connected)
        - 'first': Keep one per component (alphabetically first)
        - 'last': Keep one per component (alphabetically last)
    
    Returns
    -------
    Tuple[List[str], List[str]]
        - List of remaining sample IDs
        - List of removed sample IDs
    
    Examples
    --------
    >>> remaining, removed = filter_samples(rm, threshold=0.0884, strategy='greedy')
    """
    if strategy == 'greedy':
        return filter_samples_greedy(rm, threshold)
    else:
        return filter_samples_component(rm, threshold, strategy)


def build_network_graph(
    rm: RelationshipMatrix,
    threshold: float,
) -> nx.Graph:
    """
    Build a NetworkX graph from relationships above threshold.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    threshold : float
        Minimum value to create an edge.
    
    Returns
    -------
    nx.Graph
        NetworkX graph with samples as nodes and relationships as edges.
    """
    G = nx.Graph()
    
    matrix = rm.matrix
    sample_ids = rm.sample_ids
    n_samples = rm.n_samples
    
    # Add edges above threshold
    for i in range(n_samples):
        for j in range(i + 1, n_samples):
            if matrix[i, j] > threshold:
                G.add_edge(
                    sample_ids[i], 
                    sample_ids[j], 
                    weight=float(matrix[i, j]),
                )
    
    return G


def plot_network(
    rm: RelationshipMatrix,
    threshold: float,
    output: Optional[Union[str, Path]] = None,
    height: str = '900px',
    width: str = '100%',
) -> Optional["Network"]:
    """
    Create an interactive network visualization using Pyvis.
    
    Parameters
    ----------
    rm : RelationshipMatrix
        The relationship matrix.
    threshold : float
        Minimum value to show as an edge.
    output : str or Path, optional
        Output HTML file path.
    height : str, default '900px'
        Visualization height.
    width : str, default '100%'
        Visualization width.
    
    Returns
    -------
    pyvis.network.Network or None
        Pyvis Network object, or None if no edges above threshold.
    
    Examples
    --------
    >>> net = plot_network(rm, threshold=0.0884, output="network.html")
    """
    try:
        from pyvis.network import Network
    except ImportError:
        raise ImportError("pyvis is required for network visualization. Install with: pip install pyvis")
    
    logger.info(f"Creating interactive network (threshold: {threshold})")
    
    # Build NetworkX graph
    G = build_network_graph(rm, threshold)
    
    if G.number_of_edges() == 0:
        logger.warning(f"No edges above threshold {threshold}")
        return None
    
    logger.info(f"Graph has {G.number_of_nodes()} nodes and {G.number_of_edges()} edges")
    
    # Calculate node strength (sum of edge weights)
    node_strength = {}
    for node in G.nodes():
        total = sum(G[node][neighbor]['weight'] for neighbor in G.neighbors(node))
        node_strength[node] = total
    
    # Calculate percentile-based node sizes
    strength_values = list(node_strength.values())
    if len(strength_values) >= 4:
        p50 = np.percentile(strength_values, 50)
        p75 = np.percentile(strength_values, 75)
        p90 = np.percentile(strength_values, 90)
    else:
        p50, p75, p90 = 0.25, 0.5, 0.75
    
    def get_node_size(strength):
        if strength <= p50:
            return 8
        elif strength <= p75:
            return 12
        elif strength <= p90:
            return 18
        else:
            return 25
    
    # Get population colors
    pop_colors = None
    if rm.has_population:
        pop_colors = generate_population_colors(rm.populations)
    
    # Create Pyvis network
    net = Network(height=height, width=width, bgcolor='#ffffff', font_color='#000000')
    
    # Disable physics
    net.set_options("""
    {
        "physics": {"enabled": false},
        "interaction": {
            "dragNodes": true,
            "dragView": true,
            "zoomView": true,
            "hover": true
        },
        "nodes": {"font": {"size": 11}},
        "edges": {"smooth": {"enabled": true, "type": "continuous"}}
    }
    """)
    
    # Calculate layout
    node_positions = _calculate_layout(G, rm, node_strength)
    
    # Add nodes
    for node in G.nodes():
        strength = node_strength[node]
        size = get_node_size(strength)
        x, y = node_positions.get(node, (0, 0))
        
        # Node color from population
        color = '#808080'
        pop_info = "N/A"
        
        if pop_colors and rm.has_population:
            pop = rm.get_population(node)
            if pop and pop in pop_colors:
                color = pop_colors[pop]
                pop_info = pop
        
        # Hover info
        title = (
            f"<b>Sample:</b> {node}<br>"
            f"<b>Population:</b> {pop_info}<br>"
            f"<b>Connections:</b> {G.degree(node)}<br>"
            f"<b>Kinship Sum:</b> {strength:.2f}"
        )
        
        net.add_node(
            node,
            label=node if len(node) <= 15 else node[:12] + '...',
            title=title,
            color=color,
            size=size,
            x=x,
            y=y,
            physics=False,
        )
    
    # Add edges
    for u, v, data in G.edges(data=True):
        weight = data['weight']
        edge_color, category = get_edge_color(weight)
        edge_width = 1 + (weight - threshold) * 15
        
        title = f"<b>Value:</b> {weight:.4f}<br><b>{u}</b> ↔ <b>{v}</b>"
        
        net.add_edge(u, v, width=edge_width, title=title, color=edge_color)
    
    # Save and inject legend
    if output:
        output = Path(output)
        logger.info(f"Saving network to: {output}")
        net.save_graph(str(output))
        
        _inject_legend(output, rm, G, threshold, p50, p75, p90)
        logger.info("Network saved successfully!")
    
    # Print summary
    components = list(nx.connected_components(G))
    print(f"\n{'='*60}")
    print("NETWORK SUMMARY")
    print('='*60)
    print(f"Nodes: {G.number_of_nodes()}")
    print(f"Edges: {G.number_of_edges()}")
    print(f"Components: {len(components)}")
    print(f"Threshold: >{threshold}")
    print('='*60 + "\n")
    
    return net


def _calculate_layout(
    G: nx.Graph,
    rm: RelationshipMatrix,
    node_strength: Dict[str, float],
) -> Dict[str, Tuple[float, float]]:
    """Calculate population-clustered layout."""
    n_nodes = G.number_of_nodes()
    
    # Dynamic layout parameters
    if n_nodes <= 50:
        base_radius, pop_radius, jitter = 400, 150, 25
    elif n_nodes <= 200:
        base_radius, pop_radius, jitter = 800, 250, 40
    elif n_nodes <= 500:
        base_radius, pop_radius, jitter = 1200, 400, 55
    else:
        base_radius, pop_radius, jitter = 1800, 600, 70
    
    # Group by population
    pop_nodes = defaultdict(list)
    for node in G.nodes():
        pop = rm.get_population(node) if rm.has_population else 'Unknown'
        pop_nodes[pop or 'Unknown'].append(node)
    
    # Sort populations by size
    sorted_pops = sorted(pop_nodes.keys(), key=lambda p: len(pop_nodes[p]), reverse=True)
    n_pops = len(sorted_pops)
    
    # Calculate population centers
    pop_centers = {}
    for idx, pop in enumerate(sorted_pops):
        if n_pops == 1:
            pop_centers[pop] = (0, 0)
        else:
            angle = 2 * math.pi * idx / n_pops
            pop_centers[pop] = (
                base_radius * math.cos(angle),
                base_radius * math.sin(angle),
            )
    
    # Position nodes within populations
    positions = {}
    golden_angle = math.pi * (3 - math.sqrt(5))
    
    for pop in sorted_pops:
        nodes = pop_nodes[pop]
        cx, cy = pop_centers[pop]
        
        # Sort by strength
        sorted_nodes = sorted(nodes, key=lambda n: node_strength.get(n, 0), reverse=True)
        
        for idx, node in enumerate(sorted_nodes):
            if len(nodes) == 1:
                x, y = cx, cy
            else:
                r = pop_radius * math.sqrt((idx + 1) / len(nodes))
                theta = idx * golden_angle
                x = cx + r * math.cos(theta)
                y = cy + r * math.sin(theta)
            
            # Add jitter
            random.seed(hash(node) % 10000)
            x += random.randint(-jitter, jitter)
            y += random.randint(-jitter, jitter)
            
            positions[node] = (x, y)
    
    return positions


def _inject_legend(
    output: Path,
    rm: RelationshipMatrix,
    G: nx.Graph,
    threshold: float,
    p50: float,
    p75: float,
    p90: float,
) -> None:
    """Inject legend into HTML file."""
    with open(output, 'r', encoding='utf-8') as f:
        html = f.read()
    
    # Build population legend
    pop_items = ""
    if rm.has_population:
        pop_colors = generate_population_colors(rm.populations)
        for pop in rm.populations[:20]:
            color = pop_colors.get(pop, '#808080')
            pop_items += (
                f'<div style="display:flex;align-items:center;margin:2px 0;">'
                f'<span style="display:inline-block;width:12px;height:12px;'
                f'background:{color};border-radius:50%;margin-right:6px;'
                f'border:1px solid #ccc;"></span>'
                f'<span style="font-size:11px;">{pop}</span></div>'
            )
        if len(rm.populations) > 20:
            pop_items += f'<div style="font-size:10px;color:#888;">... +{len(rm.populations)-20} more</div>'
    
    n_components = len(list(nx.connected_components(G)))
    
    legend_html = f"""
    <div id="legend" style="position:fixed;top:10px;right:10px;background:white;
                padding:12px;border-radius:8px;box-shadow:0 2px 10px rgba(0,0,0,0.2);
                font-family:Arial,sans-serif;font-size:12px;max-height:90vh;overflow-y:auto;
                z-index:1000;min-width:180px;">
        <div style="margin-bottom:12px;">
            <h4 style="margin:0 0 8px 0;font-size:13px;border-bottom:1px solid #ddd;padding-bottom:4px;">
                Population ({len(rm.populations) if rm.populations else 0})
            </h4>
            {pop_items if pop_items else '<div style="color:#888;">No population data</div>'}
        </div>
        <div style="margin-bottom:12px;">
            <h4 style="margin:0 0 8px 0;font-size:13px;border-bottom:1px solid #ddd;padding-bottom:4px;">
                Node Size (Sum)
            </h4>
            <div style="font-size:11px;">
                <div>● P0-50: ≤{p50:.2f}</div>
                <div>● P50-75: {p50:.2f}-{p75:.2f}</div>
                <div>● P75-90: {p75:.2f}-{p90:.2f}</div>
                <div>● P90-100: >{p90:.2f}</div>
            </div>
        </div>
        <div style="margin-bottom:12px;">
            <h4 style="margin:0 0 8px 0;font-size:13px;border-bottom:1px solid #ddd;padding-bottom:4px;">
                Edge Color (KING)
            </h4>
            <div style="font-size:11px;">
                <div><span style="color:{EDGE_COLOR_GRADIENT[1]}">━</span> 3rd degree (&lt;0.0884)</div>
                <div><span style="color:{EDGE_COLOR_GRADIENT[2]}">━</span> 2nd degree (0.0884-0.177)</div>
                <div><span style="color:{EDGE_COLOR_GRADIENT[3]}">━</span> 1st degree (0.177-0.354)</div>
                <div><span style="color:{EDGE_COLOR_GRADIENT[4]}">━</span> MZ twin (≥0.354)</div>
            </div>
        </div>
        <div style="font-size:10px;color:#666;border-top:1px solid #ddd;padding-top:6px;">
            <div><b>Nodes:</b> {G.number_of_nodes()}</div>
            <div><b>Edges:</b> {G.number_of_edges()}</div>
            <div><b>Components:</b> {n_components}</div>
            <div><b>Threshold:</b> &gt;{threshold}</div>
        </div>
    </div>
    """
    
    html = html.replace('</body>', legend_html + '</body>')
    
    with open(output, 'w', encoding='utf-8') as f:
        f.write(html)
