<script lang="ts">
  import { onMount } from 'svelte';
  import NetworkGraph, { type GraphEdge, type GraphNode } from '$lib/components/NetworkGraph.svelte';
  import { toasts } from '$lib/stores/toast';
  import { apiFetch } from '$lib/utils/api';

  let nodes = $state<GraphNode[]>([]);
  let edges = $state<GraphEdge[]>([]);
  let maxNodes = $state(110);
  let selectedNode = $state<GraphNode | null>(null);

  const communities = $derived.by(() => {
    const map = new Map<number, { count: number; maxRisk: number }>();
    for (const n of nodes) {
      const prev = map.get(n.community) || { count: 0, maxRisk: 0 };
      map.set(n.community, {
        count: prev.count + 1,
        maxRisk: Math.max(prev.maxRisk, n.fraud_probability)
      });
    }
    return [...map.entries()]
      .map(([id, info]) => ({ id, ...info }))
      .sort((a, b) => b.maxRisk - a.maxRisk)
      .slice(0, 6);
  });

  async function loadGraph(seed?: string) {
    try {
      const params = new URLSearchParams({ max_nodes: String(maxNodes) });
      if (seed) params.set('seed_node', seed);
      const data = await apiFetch<{ nodes: GraphNode[]; edges: GraphEdge[] }>(
        `/api/v1/graph/fraud-rings?${params}`
      );
      nodes = data.nodes;
      edges = data.edges;
    } catch (e) {
      toasts.push(`Graph load failed: ${(e as Error).message}`, 'error');
    }
  }

  function exportSubgraph() {
    const blob = new Blob([JSON.stringify({ nodes, edges }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'aegis_fraud_ring_subgraph.json';
    a.click();
    URL.revokeObjectURL(url);
  }

  onMount(() => loadGraph());
</script>

<div class="space-y-6">
  <div class="flex flex-wrap items-center justify-between gap-4">
    <div>
      <h1>Fraud Ring Analyzer</h1>
      <p class="text-sm text-[#94A3B8] mt-1">
        Heterogeneous entity graph (users ↔ merchants ↔ devices ↔ cards) with Louvain communities
      </p>
    </div>
    <div class="flex items-center gap-3">
      <label class="text-xs font-mono text-[#94A3B8] flex items-center gap-2">
        Nodes: {maxNodes}
        <input type="range" min="30" max="220" step="10" bind:value={maxNodes} onchange={() => loadGraph()} class="accent-[#8B5CF6]" />
      </label>
      <button
        type="button"
        onclick={exportSubgraph}
        class="aegis-btn px-3 py-2 rounded-lg bg-elevated text-xs font-medium border border-white/10"
      >
        Export Subgraph
      </button>
    </div>
  </div>

  <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
    <div class="lg:col-span-8">
      <NetworkGraph {nodes} {edges} onNodeSelect={(n) => (selectedNode = n)} />
    </div>

    <div class="lg:col-span-4 space-y-4">
      <div class="aegis-card p-5 space-y-3">
        <h3>Detected Communities</h3>
        <div class="space-y-2">
          {#each communities as c}
            <div class="p-3 rounded-lg bg-abyss border border-white/10 flex items-center justify-between text-xs">
              <span class="font-mono text-[#F8FAFC]">Ring #{c.id} · {c.count} entities</span>
              <span class="font-mono text-[#F97316]">Max Risk {(c.maxRisk * 100).toFixed(1)}%</span>
            </div>
          {/each}
        </div>
      </div>

      <div class="aegis-card p-5 space-y-3">
        <h3>Node Drill-Down</h3>
        {#if selectedNode}
          <div class="space-y-2 text-xs font-mono">
            <div class="text-sm text-[#A78BFA]">{selectedNode.id}</div>
            <div class="flex justify-between text-[#94A3B8]"><span>Type</span><span class="text-white">{selectedNode.type}</span></div>
            <div class="flex justify-between text-[#94A3B8]"><span>Community</span><span class="text-white">#{selectedNode.community}</span></div>
            <div class="flex justify-between text-[#94A3B8]"><span>PageRank</span><span class="text-white">{selectedNode.pagerank.toFixed(5)}</span></div>
            <div class="flex justify-between text-[#94A3B8]"><span>Degree Centrality</span><span class="text-white">{selectedNode.degree_centrality.toFixed(4)}</span></div>
            <div class="flex justify-between text-[#94A3B8]"><span>Fraud Probability</span><span class="text-[#EF4444]">{(selectedNode.fraud_probability * 100).toFixed(1)}%</span></div>
            <button
              type="button"
              onclick={() => selectedNode && loadGraph(selectedNode.id)}
              class="aegis-btn w-full mt-2 py-2 rounded-lg bg-violet/20 text-[#A78BFA] border border-violet/40"
            >
              Focus Ego Subgraph
            </button>
          </div>
        {:else}
          <p class="text-xs text-[#64748B]">Click any node in the graph to inspect centrality, community membership, and ego-network.</p>
        {/if}
      </div>
    </div>
  </div>
</div>
