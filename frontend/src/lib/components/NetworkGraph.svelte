<script lang="ts">
  import * as d3 from 'd3';

  export interface GraphNode {
    id: string;
    type: string;
    community: number;
    pagerank: number;
    degree_centrality: number;
    fraud_probability: number;
    x?: number;
    y?: number;
    fx?: number | null;
    fy?: number | null;
  }

  export interface GraphEdge {
    source: string | GraphNode;
    target: string | GraphNode;
    weight: number;
  }

  interface Props {
    nodes: GraphNode[];
    edges: GraphEdge[];
    onNodeSelect?: (node: GraphNode) => void;
  }

  let { nodes = [], edges = [], onNodeSelect }: Props = $props();
  let container: HTMLDivElement | undefined = $state();

  function nodeColor(p: number): string {
    if (p >= 0.7) return '#EF4444';
    if (p >= 0.4) return '#F97316';
    if (p >= 0.15) return '#EAB308';
    return '#8B5CF6';
  }

  $effect(() => {
    if (!container || !nodes.length) return;
    const width = container.clientWidth || 760;
    const height = 520;

    d3.select(container).selectAll('*').remove();

    const simNodes: GraphNode[] = nodes.map((n) => ({ ...n }));
    const simEdges: GraphEdge[] = edges.map((e) => ({ ...e }));

    const svg = d3
      .select(container)
      .append('svg')
      .attr('width', '100%')
      .attr('height', height)
      .attr('viewBox', `0 0 ${width} ${height}`)
      .style('background', '#12121A')
      .style('border-radius', '0.75rem');

    const root = svg.append('g');

    svg.call(
      d3.zoom<SVGSVGElement, unknown>()
        .scaleExtent([0.3, 4])
        .on('zoom', (event) => {
          root.attr('transform', event.transform);
        })
    );

    const simulation = d3
      .forceSimulation(simNodes)
      .force(
        'link',
        d3
          .forceLink<GraphNode, GraphEdge>(simEdges)
          .id((d) => d.id)
          .distance(65)
      )
      .force('charge', d3.forceManyBody().strength(-140))
      .force('center', d3.forceCenter(width / 2, height / 2));

    const link = root
      .append('g')
      .attr('stroke', 'rgba(148,163,184,0.25)')
      .selectAll('line')
      .data(simEdges)
      .join('line')
      .attr('stroke-width', (d) => Math.min(4, 1 + Math.log1p(d.weight)));

    const node = root
      .append('g')
      .selectAll('circle')
      .data(simNodes)
      .join('circle')
      .attr('r', (d) => 6 + Math.min(12, d.degree_centrality * 120))
      .attr('fill', (d) => nodeColor(d.fraud_probability))
      .attr('stroke', '#0A0A0F')
      .attr('stroke-width', 1.8)
      .style('cursor', 'pointer')
      .on('click', (_ev, d) => onNodeSelect?.(d))
      .call(
        d3
          .drag<SVGCircleElement, GraphNode>()
          .on('start', (event, d) => {
            if (!event.active) simulation.alphaTarget(0.3).restart();
            d.fx = d.x;
            d.fy = d.y;
          })
          .on('drag', (event, d) => {
            d.fx = event.x;
            d.fy = event.y;
          })
          .on('end', (event, d) => {
            if (!event.active) simulation.alphaTarget(0);
            d.fx = null;
            d.fy = null;
          }) as unknown as (selection: d3.Selection<any, GraphNode, SVGGElement, unknown>) => void
      );

    node.append('title').text(
      (d) => `${d.id} (${d.type}) | Comm #${d.community} | Risk ${(d.fraud_probability * 100).toFixed(1)}%`
    );

    simulation.on('tick', () => {
      link
        .attr('x1', (d) => (d.source as GraphNode).x ?? 0)
        .attr('y1', (d) => (d.source as GraphNode).y ?? 0)
        .attr('x2', (d) => (d.target as GraphNode).x ?? 0)
        .attr('y2', (d) => (d.target as GraphNode).y ?? 0);

      node.attr('cx', (d) => d.x ?? 0).attr('cy', (d) => d.y ?? 0);
    });

    return () => {
      simulation.stop();
    };
  });
</script>

<div bind:this={container} class="w-full h-[520px] rounded-xl overflow-hidden border border-white/10"></div>
