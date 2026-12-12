<script lang="ts">
  interface Series {
    name: string;
    color: string;
    points: { x: number | string; y: number }[];
  }

  interface Props {
    title?: string;
    series: Series[];
    yLabel?: string;
    height?: number;
  }

  let { title = '', series = [], yLabel = 'PR-AUC', height = 260 }: Props = $props();

  const bounds = $derived.by(() => {
    const allY = series.flatMap((s) => s.points.map((p) => p.y));
    const minY = allY.length ? Math.min(...allY) : 0;
    const maxY = allY.length ? Math.max(...allY) : 1;
    const maxLen = Math.max(2, ...series.map((s) => s.points.length));
    return { minY: Math.max(0, minY - 0.05), maxY: Math.min(1.05, maxY + 0.05), maxLen };
  });

  function buildPath(points: { x: number | string; y: number }[], w: number, h: number): string {
    if (!points.length) return '';
    const spanY = Math.max(bounds.maxY - bounds.minY, 1e-4);
    return points
      .map((p, idx) => {
        const px = 36 + (idx / Math.max(points.length - 1, 1)) * (w - 52);
        const py = h - 24 - ((p.y - bounds.minY) / spanY) * (h - 44);
        return `${idx === 0 ? 'M' : 'L'}${px.toFixed(1)},${py.toFixed(1)}`;
      })
      .join(' ');
  }
</script>

<div class="aegis-card p-5 space-y-3">
  <div class="flex flex-wrap items-center justify-between gap-2">
    {#if title}
      <h3>{title}</h3>
    {/if}
    <div class="flex flex-wrap items-center gap-4 text-xs font-mono">
      {#each series as s}
        <span class="inline-flex items-center gap-1.5 text-[#94A3B8]">
          <span class="w-2.5 h-2.5 rounded-full" style="background:{s.color}"></span>
          {s.name}
        </span>
      {/each}
    </div>
  </div>

  <svg viewBox="0 0 680 {height}" class="w-full h-auto overflow-visible">
    {#each [0.25, 0.5, 0.75, 1.0] as tick}
      {@const yPos = height - 24 - ((tick - bounds.minY) / Math.max(bounds.maxY - bounds.minY, 1e-4)) * (height - 44)}
      {#if yPos >= 12 && yPos <= height - 20}
        <line x1="36" y1={yPos} x2="664" y2={yPos} stroke="rgba(148,163,184,0.1)" stroke-dasharray="4 4" />
        <text x="4" y={yPos + 4} fill="#64748B" font-size="10" class="font-mono">{tick.toFixed(2)}</text>
      {/if}
    {/each}
    <text x="4" y="14" fill="#94A3B8" font-size="10" class="font-mono">{yLabel}</text>

    {#each series as s}
      <path d={buildPath(s.points, 680, height)} fill="none" stroke={s.color} stroke-width="2.4" stroke-linecap="round" />
    {/each}
  </svg>
</div>
